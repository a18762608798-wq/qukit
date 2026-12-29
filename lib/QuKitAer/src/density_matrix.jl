# Julia's column-major order puts the row bits before the column bits in vec(ρ).
function _conjugate!(rho, u, row_masks, column_masks)
    flat = vec(rho)
    _apply!(flat,u,row_masks)
    _apply!(flat,conj(u),column_masks)
    rho
end

function _apply_channel!(rho::Matrix{Complex{F}}, acc, scratch,
                         error::QuantumError{N}, rows, cols) where {F,N}
    d = 1 << N
    fill!(acc,0)
    for k in error.kraus
        iszero(k) && continue
        copyto!(scratch,rho)
        _conjugate!(scratch,SMatrix{d,d,Complex{F}}(k),rows,cols)
        acc .+= scratch
    end
    copyto!(rho,acc)
end

function _density_matrix(c, ::Type{F}, noise) where F
    n = c.nqubits
    n <= (8sizeof(Int)-2) ÷ 2 || throw(ArgumentError("density matrix size overflows Int"))
    noisy_gates = !isnothing(noise) && _has_gate_errors(noise)
    buffers = noisy_gates ? 3 : 1
    (1 << (2n)) <= Sys.total_memory() ÷ (buffers*sizeof(Complex{F})) ||
        throw(ArgumentError("a dense $n-qubit density matrix exceeds host memory"))

    d = 1 << n
    rho = zeros(Complex{F},d,d)
    rho[1,1] = 1
    if noisy_gates
        acc, scratch = similar(rho), similar(rho)
    end
    for op in c.ops
        u, rows = _gate_args(op,F,n)
        cols = map(mask -> mask << n, rows)
        _conjugate!(rho,u,rows,cols)
        if noisy_gates
            errors = _gate_errors(noise,op)
            if !isnothing(errors)
                for error in errors
                    _apply_channel!(rho,acc,scratch,error,rows,cols)
                end
            end
        end
    end
    rho
end

function expectation(rho::AbstractMatrix{Complex{F}}, p::PauliString) where F
    d = size(rho,1)
    size(rho,2) == d && ispow2(d) && trailing_zeros(d) == p.nqubits ||
        throw(DimensionMismatch("observable width"))
    p.nqubits == 0 && return real(only(rho))
    x = Int(_reverse_bits(only(p.xmask), p.nqubits))
    z = Int(_reverse_bits(only(p.zmask), p.nqubits))
    factor = Complex{F}(im)^count_ones(x & z)
    total = zero(Complex{F})
    @inbounds for i in 0:d-1
        term = rho[i+1,(i ⊻ x)+1]
        total += isodd(count_ones(i & z)) ? -term : term
    end
    real(factor*total)
end
