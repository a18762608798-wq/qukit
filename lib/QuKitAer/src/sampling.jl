# Site matrices share the same padded leading dimension on both devices.
function _pack(m::RightCanonicalMPS, ::Type{F}) where F
    d = max_bond_dim(m)
    tensors = zeros(Complex{F},d,2,d,length(m.tensors))
    for (k,a) in enumerate(m.tensors)
        tensors[axes(a,1),:,axes(a,3),k] .= a
    end
    tensors
end

# One trajectory per worker. Each row of scratch stores v, w0 and w1.
# A local rotation U3(-theta,0,-phi) acts on the physical index.
@inline function _trajectory!(buf, worker, a, theta, phi, uniforms, row, t)
    F = eltype(theta)
    d = size(a,1)
    word = zero(UInt64)
    @inbounds begin
        for i in 1:d
            buf[worker,i,1] = F(i==1)
        end
        for k in axes(theta,2)
            sn,cs = sincos(theta[row,k]/2)
            sy,cy = sincos(phi[row,k])
            phase = complex(cy,-sy)
            p0,p1 = zero(F),zero(F)
            for j in 1:d
                v0,v1 = zero(Complex{F}),zero(Complex{F})
                for i in 1:d
                    v0 += buf[worker,i,1]*a[i,1,j,k]
                    v1 += buf[worker,i,1]*a[i,2,j,k]
                end
                v1 *= phase
                w0,w1 = cs*v0 + sn*v1, cs*v1 - sn*v0
                buf[worker,j,2],buf[worker,j,3] = w0,w1
                p0 += abs2(w0)
                p1 += abs2(w1)
            end
            bit = p1 > 0 && uniforms[t,k]*(p0+p1) >= p0
            word = (word << 1) | UInt64(bit)
            scale = inv(sqrt(ifelse(bit,p1,p0)))
            for i in 1:d
                buf[worker,i,1] = buf[worker,i,2+bit]*scale
            end
        end
    end
    word
end

function _cpu_sample!(out, a, theta, phi, uniforms, offset)
    workers = min(length(out), Threads.nthreads())
    buf = Array{eltype(a)}(undef,workers,size(a,1),3)
    Threads.@threads for w in 1:workers
        for t in w:workers:length(out)
            row = mod1(offset+t,size(theta,1))
            out[t] = _trajectory!(buf,w,a,theta,phi,uniforms,row,t)
        end
    end
end

"""
    sample_rotated(backend, mps, theta, phi; shots=1, rng=Random.default_rng())

Sample B local bases, specified by B×n angle matrices. Return a B×shots
matrix of UInt64 words in big-endian order (column q addresses qubit q,
bit `n - 1` is qubit 1 and bit 0 is qubit n).
"""
function sample_rotated(b::AerBackend{F,D}, m::RightCanonicalMPS,
                        theta::AbstractMatrix{<:Real}, phi::AbstractMatrix{<:Real};
                        shots::Integer=1, rng=Random.default_rng()) where {F,D}
    n = length(m.tensors)
    1 <= n <= 64 || throw(ArgumentError("packed measurement requires 1:64 qubits"))
    size(theta)==size(phi) && size(theta,2)==n || throw(DimensionMismatch("expected B × n angles"))
    shots>0 && size(theta,1)>0 || throw(ArgumentError("shots and basis count must be positive"))
    a = _pack(m,F)
    th,ph = convert(Matrix{F},theta),convert(Matrix{F},phi)
    all(isfinite,th) && all(isfinite,ph) || throw(ArgumentError("non-finite angle"))
    out = Matrix{UInt64}(undef,size(th,1),shots)
    # Bound workspace independently of the total shot count.
    batch = max(1,min(131072, (64<<20) ÷ (3size(a,1)*sizeof(Complex{F}))))
    ext = _resolve_device(D, length(out) >= _GPU_SAMPLE_MIN_TRAJECTORIES)
    gpu = isnothing(ext) ? nothing : ext.prepare(a,th,ph)
    for start in 1:batch:length(out)
        stop = min(start+batch-1,length(out))
        uniforms = rand(rng,F,stop-start+1,n)
        chunk = view(out,start:stop)
        if isnothing(ext)
            _cpu_sample!(chunk,a,th,ph,uniforms,start-1)
        else
            ext.sample_chunk!(chunk,gpu,uniforms,start-1)
        end
    end
    out
end

function sample(b::AerBackend, c::Circuit; shots::Integer, rng=Random.default_rng())
    shots > 0 || throw(ArgumentError("shots must be positive"))
    1 <= c.nqubits <= 64 || throw(ArgumentError("packed measurement requires 1:64 qubits"))
    prep = Circuit(c.nqubits)
    mapping = Tuple{Int,Int}[]
    for op in c.ops
        if op.gate isa Measure
            q = only(op.qubits)
            1 <= q <= c.nqubits && 1 <= op.clbit <= c.nclbits ||
                throw(ArgumentError("invalid measurement operands"))
            push!(mapping,(q,op.clbit))
        else
            isempty(mapping) || throw(ArgumentError("only terminal measurements supported"))
            push!(prep.ops,op)
        end
    end
    nbits = isempty(mapping) ? c.nqubits : c.nclbits
    nbits <= 64 || throw(ArgumentError("at most 64 output bits"))
    state = evolve(b,prep)
    if b.method === :stabilizer
        qubits = isempty(mapping) ? (1:c.nqubits) : unique(first.(mapping))
        words = _stabilizer().sample_tableau(state,qubits,shots,rng)
    elseif state isa RightCanonicalMPS
        zeroset = zeros(1,c.nqubits)
        words = vec(sample_rotated(b,state,zeroset,zeroset;shots,rng))
    else
        probabilities = state isa AbstractMatrix ? max.(0.0,real.(diag(state))) : abs2.(ComplexF64.(state))
        cdf = cumsum(Float64.(probabilities))
        words = [UInt64(searchsortedlast(cdf,rand(rng)*last(cdf))) for _ in 1:shots]
    end
    if isempty(mapping) && !isnothing(b.noise)
        mapping = [(q,q) for q in 1:c.nqubits]
    end
    if !isempty(mapping)
        readout = isnothing(b.noise) ? fill(nothing,length(mapping)) :
                  [get(b.noise.local_readout,q,b.noise.readout) for (q,_) in mapping]
        for i in eachindex(words)
            value = zero(UInt64)
            for ((q,bit),error) in zip(mapping,readout)
                shift = nbits - bit
                mask = UInt64(1) << shift
                outcome = (words[i] >> (c.nqubits - q)) & 1
                if !isnothing(error) && rand(rng) < error.flip[outcome+1]
                    outcome ⊻= 1
                end
                value = (value & ~mask) | (outcome << shift)
            end
            words[i] = value
        end
    end
    SampleResult(nbits,words)
end
