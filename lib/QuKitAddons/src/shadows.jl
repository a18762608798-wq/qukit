export ShadowBatch, sample_shadow, shadow_estimate, shadow_statistics

"""One independent measurement axis per row, possibly repeated shots per axis."""
struct ShadowBatch{F<:AbstractFloat}
    directions::Array{F,3} # basis, XYZ component, qubit
    words::Matrix{UInt64}
    function ShadowBatch(d::Array{F,3},w::Matrix{UInt64}) where F<:AbstractFloat
        size(d,1)==size(w,1)>0 && size(w,2)>0 && size(d,2)==3 ||
            throw(DimensionMismatch("expected B × 3 × n directions and B × shots outcomes"))
        1 <= size(d,3) <= 64 || throw(ArgumentError("packed readout width"))
        all(x -> iszero(x >> size(d,3)),w) || throw(ArgumentError("outcome width"))
        new{F}(d,w)
    end
end

function _shadow_sample(b,c,::Nothing,th,ph,shots,rng)
    out = Matrix{UInt64}(undef,size(th,1),shots)
    for j in axes(out,1)
        r = Circuit(c.nqubits)
        for q in 1:c.nqubits
            add!(r,U3(-th[j,q],0,-ph[j,q]),q)
        end
        out[j,:] = sample(b,_measured(c,r);shots,rng).bits
    end
    out
end

function _directions(rng,F,n,B,ensemble)
    d = zeros(F,B,3,n)
    th,ph = zeros(F,B,n),zeros(F,B,n)
    for q in 1:n, i in 1:B
        if ensemble===:pauli
            j = rand(rng,1:3)
            d[i,j,q] = 1
            th[i,q] = j==3 ? 0 : F(pi/2)
            ph[i,q] = j==2 ? F(pi/2) : 0
        else
            z = 2rand(rng,F)-one(F)
            th[i,q] = acos(z)
            ph[i,q] = F(2pi)*rand(rng,F)
            s,c = sincos(ph[i,q])
            r = sqrt(max(zero(F),1-z*z))
            d[i,1,q],d[i,2,q],d[i,3,q] = r*c,r*s,z
        end
    end
    th,ph,d
end

function sample_shadow(b,c::Circuit,ensemble::Symbol; bases::Int,shots::Int=1,
                       rng=Random.default_rng(),precision=Float64)
    any(op -> op.gate isa Measure,c.ops) && throw(ArgumentError("expected state preparation"))
    1 <= c.nqubits <= 64 || throw(ArgumentError("packed readout width"))
    ensemble in (:pauli,:haar) || throw(ArgumentError("choose :pauli or :haar"))
    bases>0 && shots>0 || throw(ArgumentError("positive counts required"))
    precision in (Float32,Float64) || throw(ArgumentError("expected Float32 or Float64"))
    th,ph,d = _directions(rng,precision,c.nqubits,bases,ensemble)
    ShadowBatch(d,_shadow_sample(b,c,_prepared(b,c),th,ph,shots,rng))
end

function _shadow_codes(h,batch,G)
    n = size(batch.directions,3)
    n==h.nqubits==length(G) || throw(DimensionMismatch("observable or calibration width"))
    all(g -> isfinite(g) && 0 <= g <= 1 && g != 0.5,G) ||
        throw(ArgumentError("invalid local readout calibration"))
    codes = zeros(Int32,maximum(weight,h.terms;init=0),length(h))
    factors = ones(length(h))
    masks = UInt64[]
    for (j,p) in enumerate(h.terms)
        push!(masks, bitreverse(only(p.xmask) | only(p.zmask)) >>> (64 - n))
        for (i,q) in enumerate(support(p))
            codes[i,j] = 3(q-1) + findfirst(==(p[q]),"XYZ")
            factors[j] *= 3/(2G[q]-1)
        end
    end
    codes,masks,factors
end

# Average repeated shots first. The statistical unit is a random basis.
@inline function _shadow_value(d,w,codes,mask,i,j)
    f = one(eltype(d))
    @inbounds for k in axes(codes,1)
        a = codes[k,j]
        iszero(a) && break
        f *= d[i,a]
        iszero(f) && return f
    end
    odds = 0
    @inbounds for s in axes(w,2)
        odds += isodd(count_ones(w[i,s]&mask))
    end
    f * (size(w,2)-2odds)/size(w,2)
end

# Positive-gain thresholds for shadow_estimate device=:auto (steady-state CPU vs
# GPU including host<->device copies; Julia 1.12, -t 4, RTX PRO 4000 Blackwell):
# crossover ~50k (n_samples * n_terms); >=200k with >=256 bases and >=16 terms
# wins 2.2x-23.5x across n=12..24 and shots=1..16.
const _GPU_SHADOW_MIN_WORK = 200_000
const _GPU_SHADOW_MIN_SAMPLES = 256
const _GPU_SHADOW_MIN_TERMS = 16

function _resolve_device(device::Symbol, n_samples::Int, n_terms::Int)
    device === :cpu && return nothing
    if device === :gpu
        ext = Base.get_extension(@__MODULE__, :MeasurementCUDAExt)
        isnothing(ext) && throw(ArgumentError("load CUDA with 'using CUDA' before requesting :gpu"))
        ext.check_device()
        return ext
    end
    device === :auto || throw(ArgumentError("device must be :auto, :cpu, or :gpu, got :$device"))
    (n_samples >= _GPU_SHADOW_MIN_SAMPLES &&
     n_terms >= _GPU_SHADOW_MIN_TERMS &&
     Int64(n_samples) * Int64(n_terms) >= _GPU_SHADOW_MIN_WORK) || return nothing
    ext = Base.get_extension(@__MODULE__, :MeasurementCUDAExt)
    !isnothing(ext) && ext.is_functional() ? ext : nothing
end

function _shadow_terms(batch,h,G,device)
    device in (:auto,:cpu,:gpu) || throw(ArgumentError("device must be :auto, :cpu, or :gpu, got :$device"))
    codes,masks,factors = _shadow_codes(h,batch,G)
    ext = _resolve_device(device, size(batch.words,1), length(h))
    if !isnothing(ext)
        return ext.reduce_terms(batch,codes,masks) .* factors
    end
    d = reshape(batch.directions,size(batch.words,1),:)
    terms = zeros(length(h))
    Threads.@threads for j in eachindex(terms)
        s = 0.0
        for i in axes(d,1)
            s += _shadow_value(d,batch.words,codes,masks[j],i,j)
        end
        terms[j] = s * factors[j]/size(d,1)
    end
    terms
end

"""
    shadow_estimate(batch::ShadowBatch, h::PauliSum; G=ones(h.nqubits),
                    device::Symbol=:auto, details=false)

Estimate Pauli term expectations and total value `⟨h⟩` from a `ShadowBatch`.

`device` accepts:
- `:auto` (default): uses GPU when `CUDA` is loaded and functional and the batch
  meets the positive-gain threshold (`n_samples >= 256`, `n_terms >= 16`, and
  `n_samples * n_terms >= 200_000`); otherwise falls back to `:cpu`
- `:cpu`: always runs on CPU
- `:gpu`: requires `using CUDA` and functional GPU (`MeasurementCUDAExt`)
"""
function shadow_estimate(batch::ShadowBatch,h::PauliSum; G=ones(h.nqubits),device::Symbol=:auto,details=false)
    terms = _shadow_terms(batch,h,G,device)
    value = sum(terms .* h.coeffs)
    details ? (;terms,value) : value
end

"""Sample variance across independent bases, retaining all within-shot covariances."""
function shadow_statistics(batch::ShadowBatch,h::PauliSum; G=ones(h.nqubits))
    B = size(batch.words,1)
    B>1 || throw(ArgumentError("variance requires at least two bases"))
    codes,masks,factors = _shadow_codes(h,batch,G)
    d = reshape(batch.directions,B,:)
    values = zeros(promote_type(eltype(h.coeffs),Float64),B)
    for j in eachindex(h.terms), i in 1:B
        values[i] += h.coeffs[j]*factors[j]*_shadow_value(d,batch.words,codes,masks[j],i,j)
    end
    value = sum(values)/B
    variance = sum(abs2,values .- value)/(B-1)
    (;value,variance,stderr=sqrt(variance/B))
end
