module QuKitAerCUDAExt

using CUDA
using LinearAlgebra: dot, mul!
using QuKitCore: RX, RY, RZ, RXX, RYY, RZZ, U3, Parameter, gate_matrix
using QuKitAer: SMatrix, _gate_args, _apply_block!, _trajectory!, _fuse_ops, _insert,
                _instantiate_gate, _gate_param_index, _pauli_gen_kind, _u3_deriv_matrices,
                _prepare_pauli_sum_data, _check_hermitian_matrix, _collect_occurrences,
                _PAU_GEN_X, _PAU_GEN_Y, _PAU_GEN_Z, _PAU_GEN_XX, _PAU_GEN_YY

is_functional() = CUDA.functional()
check_device() = CUDA.functional() || throw(ArgumentError("CUDA device unavailable"))

function _gate_kernel!(v,u,masks,len)
    i = Int(blockIdx().x-1)*blockDim().x + threadIdx().x-1
    i < len && _apply_block!(v,u,masks,i)
    return
end

function statevector(c,::Type{F}) where F
    nq = c.nqubits
    v = CUDA.zeros(Complex{F},1 << nq)
    fill!(view(v,1:1),one(Complex{F}))
    if nq >= 2 && length(c.ops) >= 4
        for blk in _fuse_ops(c.ops, F, 2)
            if length(blk.qubits) == 1
                u = SMatrix{2,2,Complex{F}}(blk.matrix)
                masks = (1 << (nq - blk.qubits[1]),)
            else
                u = SMatrix{4,4,Complex{F}}(blk.matrix)
                masks = (1 << (nq - blk.qubits[1]), 1 << (nq - blk.qubits[2]))
            end
            n = length(v) >> length(masks)
            @cuda threads=256 blocks=cld(n,256) _gate_kernel!(v,u,masks,n)
        end
    else
        for op in c.ops
            u,masks = _gate_args(op,F,nq)
            n = length(v) >> length(masks)
            @cuda threads=256 blocks=cld(n,256) _gate_kernel!(v,u,masks,n)
        end
    end
    Array(v)
end

prepare(a,th,ph) = (CuArray(a),CuArray(th),CuArray(ph))

function _sample_kernel!(out,buf,a,th,ph,uniforms,offset)
    t = Int(blockIdx().x-1)*blockDim().x + threadIdx().x
    if t <= length(out)
        row = mod1(t+offset,size(th,1))
        @inbounds out[t] = _trajectory!(buf,t,a,th,ph,uniforms,row,t)
    end
    return
end

function sample_chunk!(dest,device_data,uniforms,offset)
    a,th,ph = device_data
    n = length(dest)
    buf = CuArray{eltype(a)}(undef,n,size(a,1),3)
    out = CuArray{UInt64}(undef,n)
    u = CuArray(uniforms)
    @cuda threads=128 blocks=cld(n,128) _sample_kernel!(out,buf,a,th,ph,u,offset)
    copyto!(dest,Array(out))
end

# ---------------------------------------------------------------------------
# GPU Adjoint Differentiation & Parameter-Shift Gradient Engine
# ---------------------------------------------------------------------------

function _pauli_sum_kernel!(out, psi, xs, zs, phases, n::Int, nterms::Int)
    j = Int(blockIdx().x - 1) * Int(blockDim().x) + Int(threadIdx().x) - 1
    if j < n
        ju = UInt64(j)
        acc = zero(eltype(out))
        @inbounds for t in 1:nterms
            src = ju ⊻ xs[t]
            amp = psi[Int(src) + 1]
            p = phases[t] * amp
            acc += isodd(count_ones(src & zs[t])) ? -p : p
        end
        @inbounds out[j + 1] = acc
    end
    return
end

function _gen_1q_kernel!(partial::CuDeviceVector{F}, lam, psi,
                         m::Int, len::Int, kind::Int32) where {F}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    bid = Int(blockIdx().x)
    stride = bdim * Int(gridDim().x)
    acc = zero(F)
    idx = (bid - 1) * bdim + tid - 1
    while idx < len
        j = _insert(idx, m) + 1
        @inbounds begin
            la, lb = lam[j], lam[j + m]
            pa, pb = psi[j], psi[j + m]
        end
        if kind == _PAU_GEN_X
            acc += imag(conj(la) * pb + conj(lb) * pa)
        elseif kind == _PAU_GEN_Y
            acc += real(conj(lb) * pa - conj(la) * pb)
        else
            acc += imag(conj(la) * pa - conj(lb) * pb)
        end
        idx += stride
    end
    sm = CuStaticSharedArray(F, 256)
    @inbounds sm[tid] = acc
    sync_threads()
    s = bdim >> 1
    while s > 0
        if tid <= s
            @inbounds sm[tid] += sm[tid + s]
        end
        sync_threads()
        s >>= 1
    end
    if tid == 1
        @inbounds partial[bid] = sm[1]
    end
    return
end

function _gen_2q_kernel!(partial::CuDeviceVector{F}, lam, psi,
                         a::Int, b::Int, lo::Int, hi::Int, len::Int, kind::Int32) where {F}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    bid = Int(blockIdx().x)
    stride = bdim * Int(gridDim().x)
    acc = zero(F)
    idx = (bid - 1) * bdim + tid - 1
    while idx < len
        j = _insert(_insert(idx, lo), hi) + 1
        @inbounds begin
            l00, l01, l10, l11 = lam[j], lam[j + b], lam[j + a], lam[j + a + b]
            p00, p01, p10, p11 = psi[j], psi[j + b], psi[j + a], psi[j + a + b]
        end
        if kind == _PAU_GEN_XX
            acc += imag(conj(l00) * p11 + conj(l01) * p10 + conj(l10) * p01 + conj(l11) * p00)
        elseif kind == _PAU_GEN_YY
            acc += imag(-conj(l00) * p11 + conj(l01) * p10 + conj(l10) * p01 - conj(l11) * p00)
        else
            acc += imag(conj(l00) * p00 - conj(l01) * p01 - conj(l10) * p10 + conj(l11) * p11)
        end
        idx += stride
    end
    sm = CuStaticSharedArray(F, 256)
    @inbounds sm[tid] = acc
    sync_threads()
    s = bdim >> 1
    while s > 0
        if tid <= s
            @inbounds sm[tid] += sm[tid + s]
        end
        sync_threads()
        s >>= 1
    end
    if tid == 1
        @inbounds partial[bid] = sm[1]
    end
    return
end

function _u3_deriv_kernel!(partial::CuDeviceVector{F}, lam, psi,
                           dU::SMatrix{2,2,Complex{F}}, m::Int, len::Int) where {F}
    tid = Int(threadIdx().x)
    bdim = Int(blockDim().x)
    bid = Int(blockIdx().x)
    stride = bdim * Int(gridDim().x)
    d11, d12, d21, d22 = dU[1, 1], dU[1, 2], dU[2, 1], dU[2, 2]
    acc = zero(F)
    idx = (bid - 1) * bdim + tid - 1
    while idx < len
        j = _insert(idx, m) + 1
        @inbounds begin
            la, lb = lam[j], lam[j + m]
            pa, pb = psi[j], psi[j + m]
        end
        val = conj(la) * (d11 * pa + d12 * pb) + conj(lb) * (d21 * pa + d22 * pb)
        acc += F(2) * real(val)
        idx += stride
    end
    sm = CuStaticSharedArray(F, 256)
    @inbounds sm[tid] = acc
    sync_threads()
    s = bdim >> 1
    while s > 0
        if tid <= s
            @inbounds sm[tid] += sm[tid + s]
        end
        sync_threads()
        s >>= 1
    end
    if tid == 1
        @inbounds partial[bid] = sm[1]
    end
    return
end

function _gpu_init_state(nq::Int, ::Type{F}, init_state) where {F}
    d = 1 << nq
    if init_state === nothing
        v = CUDA.zeros(Complex{F}, d)
        fill!(view(v, 1:1), one(Complex{F}))
        return v
    end
    length(init_state) == d || throw(DimensionMismatch("init_state length $(length(init_state)) does not match $d"))
    return CuVector{Complex{F}}(Vector{Complex{F}}(init_state))
end

function _gpu_prepare_obs(obs, nq::Int, ::Type{F}) where {F}
    if obs isa AbstractMatrix
        H = _check_hermitian_matrix(obs, nq, F)
        return CuMatrix{Complex{F}}(H)
    end
    xs, zs, phases = _prepare_pauli_sum_data(obs, nq, F)
    return (CuVector{UInt64}(xs), CuVector{UInt64}(zs), CuVector{Complex{F}}(phases), length(xs))
end

function _gpu_apply_obs!(lam, psi, obs_gpu)
    if obs_gpu isa Tuple
        xs, zs, phases, nterms = obs_gpu
        if nterms == 0
            fill!(lam, zero(eltype(lam)))
        else
            n = length(psi)
            @cuda threads=256 blocks=cld(n, 256) _pauli_sum_kernel!(lam, psi, xs, zs, phases, n, nterms)
        end
    else
        mul!(lam, obs_gpu, psi)
    end
    return lam
end

function _gpu_apply_gate!(v, u, masks)
    len = length(v) >> length(masks)
    @cuda threads=256 blocks=cld(len, 256) _gate_kernel!(v, u, masks, len)
    return v
end

function _gpu_reduce_1q(partial::CuVector{F}, lam, psi, m::Int, kind::Int32)::Float64 where {F}
    len = length(psi) >> 1
    nblocks = min(cld(len, 256), length(partial))
    @cuda threads=256 blocks=nblocks _gen_1q_kernel!(partial, lam, psi, m, len, kind)
    return Float64(sum(view(partial, 1:nblocks)))
end

function _gpu_reduce_2q(partial::CuVector{F}, lam, psi, a::Int, b::Int, kind::Int32)::Float64 where {F}
    len = length(psi) >> 2
    nblocks = min(cld(len, 256), length(partial))
    lo, hi = min(a, b), max(a, b)
    @cuda threads=256 blocks=nblocks _gen_2q_kernel!(partial, lam, psi, a, b, lo, hi, len, kind)
    return Float64(sum(view(partial, 1:nblocks)))
end

function _gpu_reduce_u3(partial::CuVector{F}, lam, psi, dU, m::Int)::Float64 where {F}
    len = length(psi) >> 1
    nblocks = min(cld(len, 256), length(partial))
    @cuda threads=256 blocks=nblocks _u3_deriv_kernel!(partial, lam, psi, dU, m, len)
    return Float64(sum(view(partial, 1:nblocks)))
end

function adjoint_gradient(c, obs, params::Vector{Float64}, ::Type{F}, init_state) where {F}
    nq = c.nqubits
    obs_gpu = _gpu_prepare_obs(obs, nq, F)
    psi = _gpu_init_state(nq, F, init_state)

    for op in c.ops
        g = _instantiate_gate(op.gate, params)
        d = 1 << length(op.qubits)
        u = SMatrix{d,d,Complex{F}}(gate_matrix(g, F))
        masks = map(q -> 1 << (nq - q), op.qubits)
        _gpu_apply_gate!(psi, u, masks)
    end

    lam = similar(psi)
    _gpu_apply_obs!(lam, psi, obs_gpu)
    energy = Float64(real(dot(psi, lam)))

    grad = zeros(Float64, length(params))
    max_blocks = max(1, min(cld(max(1, length(psi) >> 1), 256), 256))
    partial = CUDA.zeros(F, max_blocks)

    for k in length(c.ops):-1:1
        op = c.ops[k]
        raw_g = op.gate
        g = _instantiate_gate(raw_g, params)
        d = 1 << length(op.qubits)
        u = SMatrix{d,d,Complex{F}}(gate_matrix(g, F))
        udag = u'
        masks = map(q -> 1 << (nq - q), op.qubits)

        if raw_g isa Union{RX,RY,RZ,RXX,RYY,RZZ}
            pidx = _gate_param_index(raw_g)
            if pidx != 0
                kind = _pauli_gen_kind(raw_g)
                if length(masks) == 1
                    grad[pidx] += _gpu_reduce_1q(partial, lam, psi, masks[1], kind)
                else
                    grad[pidx] += _gpu_reduce_2q(partial, lam, psi, masks[1], masks[2], kind)
                end
            end
            _gpu_apply_gate!(psi, udag, masks)
            _gpu_apply_gate!(lam, udag, masks)
        elseif raw_g isa U3 && (raw_g.theta isa Parameter || raw_g.phi isa Parameter || raw_g.lambda isa Parameter)
            _gpu_apply_gate!(psi, udag, masks)
            d_th, d_ph, d_la = _u3_deriv_matrices(g.theta, g.phi, g.lambda, F)
            if raw_g.theta isa Parameter
                grad[raw_g.theta.index] += _gpu_reduce_u3(partial, lam, psi, d_th, masks[1])
            end
            if raw_g.phi isa Parameter
                grad[raw_g.phi.index] += _gpu_reduce_u3(partial, lam, psi, d_ph, masks[1])
            end
            if raw_g.lambda isa Parameter
                grad[raw_g.lambda.index] += _gpu_reduce_u3(partial, lam, psi, d_la, masks[1])
            end
            _gpu_apply_gate!(lam, udag, masks)
        else
            _gpu_apply_gate!(psi, udag, masks)
            _gpu_apply_gate!(lam, udag, masks)
        end
    end

    return (energy, grad)
end

function _gpu_pshift_eval!(psi, lam, base_state, c, occ_angles::Vector{Float64}, obs_gpu, ::Type{F}) where {F}
    copyto!(psi, base_state)
    nq = c.nqubits
    pos = 1
    for op in c.ops
        raw_g = op.gate
        g = if raw_g isa RX
            a = raw_g.theta isa Parameter ? (v = occ_angles[pos]; pos += 1; v) : raw_g.theta
            RX(a)
        elseif raw_g isa RY
            a = raw_g.theta isa Parameter ? (v = occ_angles[pos]; pos += 1; v) : raw_g.theta
            RY(a)
        elseif raw_g isa RZ
            a = raw_g.theta isa Parameter ? (v = occ_angles[pos]; pos += 1; v) : raw_g.theta
            RZ(a)
        elseif raw_g isa RXX
            a = raw_g.theta isa Parameter ? (v = occ_angles[pos]; pos += 1; v) : raw_g.theta
            RXX(a)
        elseif raw_g isa RYY
            a = raw_g.theta isa Parameter ? (v = occ_angles[pos]; pos += 1; v) : raw_g.theta
            RYY(a)
        elseif raw_g isa RZZ
            a = raw_g.theta isa Parameter ? (v = occ_angles[pos]; pos += 1; v) : raw_g.theta
            RZZ(a)
        elseif raw_g isa U3
            th = raw_g.theta isa Parameter ? (v = occ_angles[pos]; pos += 1; v) : raw_g.theta
            ph = raw_g.phi isa Parameter ? (v = occ_angles[pos]; pos += 1; v) : raw_g.phi
            la = raw_g.lambda isa Parameter ? (v = occ_angles[pos]; pos += 1; v) : raw_g.lambda
            U3(th, ph, la)
        else
            raw_g
        end
        d = 1 << length(op.qubits)
        u = SMatrix{d,d,Complex{F}}(gate_matrix(g, F))
        masks = map(q -> 1 << (nq - q), op.qubits)
        _gpu_apply_gate!(psi, u, masks)
    end
    _gpu_apply_obs!(lam, psi, obs_gpu)
    return Float64(real(dot(psi, lam)))
end

function parameter_shift_gradient(c, obs, params::Vector{Float64}, ::Type{F}, init_state) where {F}
    nq = c.nqubits
    obs_gpu = _gpu_prepare_obs(obs, nq, F)
    base_state = _gpu_init_state(nq, F, init_state)
    psi = similar(base_state)
    lam = similar(base_state)
    occ_angles, occ_slot = _collect_occurrences(c, params)
    energy = _gpu_pshift_eval!(psi, lam, base_state, c, occ_angles, obs_gpu, F)

    grad = zeros(Float64, length(params))
    shift = Float64(pi) / 2.0
    for j in eachindex(occ_slot)
        orig = occ_angles[j]
        occ_angles[j] = orig + shift
        ep = _gpu_pshift_eval!(psi, lam, base_state, c, occ_angles, obs_gpu, F)
        occ_angles[j] = orig - shift
        em = _gpu_pshift_eval!(psi, lam, base_state, c, occ_angles, obs_gpu, F)
        occ_angles[j] = orig
        grad[occ_slot[j]] += 0.5 * (ep - em)
    end
    return (energy, grad)
end

end
