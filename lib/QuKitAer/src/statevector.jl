@inline _reverse_bits(mask::UInt64, n::Int) = n == 0 ? zero(UInt64) : (bitreverse(mask) >>> (64 - n))

# Insert a zero bit at the bitmask position, reserving a gate operand.
@inline _insert(i, mask) = (i & (mask-1)) | ((i & -mask) << 1)

@inline function _apply_block!(v, u, masks::Tuple{Int}, i)
    m = masks[1]
    j = _insert(i,m) + 1
    @inbounds begin
        a,b = v[j],v[j+m]
        v[j] = u[1,1]*a + u[1,2]*b
        v[j+m] = u[2,1]*a + u[2,2]*b
    end
    nothing
end

@inline function _apply_block!(v, u, masks::Tuple{Int,Int}, i)
    a,b = masks
    j = _insert(_insert(i,min(a,b)),max(a,b)) + 1
    @inbounds begin
        y = u * SVector(v[j],v[j+b],v[j+a],v[j+a+b])
        v[j],v[j+b],v[j+a],v[j+a+b] = y[1],y[2],y[3],y[4]
    end
    nothing
end

function _gate_args(op::Instruction{N}, ::Type{F}, nqubits::Int) where {N,F}
    N in (1,2) || throw(ArgumentError("only one- and two-qubit gates are supported"))
    d = 1 << N
    u = SMatrix{d,d,Complex{F}}(gate_matrix(op.gate,F))
    u, map(q -> 1 << (nqubits - q), op.qubits)
end

function _apply!(v, u, masks)
    blocks = length(v) >> length(masks)
    if blocks >= 65536 && Threads.nthreads() > 1
        Threads.@threads for i in 0:blocks-1
            _apply_block!(v,u,masks,i)
        end
    else
        for i in 0:blocks-1
            _apply_block!(v,u,masks,i)
        end
    end
    v
end

function _statevector(c, ::Type{F}) where F
    v = zeros(Complex{F},1 << c.nqubits)
    v[1] = 1
    for op in c.ops
        _apply!(v, _gate_args(op,F,c.nqubits)...)
    end
    v
end

function expectation(v::AbstractVector{Complex{F}},p::PauliString) where F
    ispow2(length(v)) && trailing_zeros(length(v)) == p.nqubits ||
        throw(DimensionMismatch("observable width"))
    p.nqubits == 0 && return abs2(only(v))
    x = Int(_reverse_bits(only(p.xmask), p.nqubits))
    z = Int(_reverse_bits(only(p.zmask), p.nqubits))
    factor = Complex{F}(im)^count_ones(x & z)
    total = zero(Complex{F})
    @inbounds for i in 0:length(v)-1
        term = conj(v[(i ⊻ x)+1])*v[i+1]
        total += isodd(count_ones(i & z)) ? -term : term
    end
    real(factor*total)
end
