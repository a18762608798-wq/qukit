# Adjoint differentiation, parameter-shift gradients, and pure-Julia two-pass L-BFGS.

const _PAU_GEN_X = Int32(1)
const _PAU_GEN_Y = Int32(2)
const _PAU_GEN_Z = Int32(3)
const _PAU_GEN_XX = Int32(4)
const _PAU_GEN_YY = Int32(5)
const _PAU_GEN_ZZ = Int32(6)

@inline _gate_param_index(g::Union{RX,RY,RZ,RXX,RYY,RZZ}) = g.theta isa Parameter ? g.theta.index : 0

@inline function _pauli_gen_kind(g::AbstractGate)::Int32
    g isa RX && return _PAU_GEN_X
    g isa RY && return _PAU_GEN_Y
    g isa RZ && return _PAU_GEN_Z
    g isa RXX && return _PAU_GEN_XX
    g isa RYY && return _PAU_GEN_YY
    g isa RZZ && return _PAU_GEN_ZZ
    return Int32(0)
end

function _instantiate_gate(g::AbstractGate, params::Vector{Float64})
    if g isa RX
        return g.theta isa Parameter ? RX(params[g.theta.index]) : g
    elseif g isa RY
        return g.theta isa Parameter ? RY(params[g.theta.index]) : g
    elseif g isa RZ
        return g.theta isa Parameter ? RZ(params[g.theta.index]) : g
    elseif g isa RXX
        return g.theta isa Parameter ? RXX(params[g.theta.index]) : g
    elseif g isa RYY
        return g.theta isa Parameter ? RYY(params[g.theta.index]) : g
    elseif g isa RZZ
        return g.theta isa Parameter ? RZZ(params[g.theta.index]) : g
    elseif g isa U3
        th = g.theta isa Parameter ? params[g.theta.index] : g.theta
        ph = g.phi isa Parameter ? params[g.phi.index] : g.phi
        la = g.lambda isa Parameter ? params[g.lambda.index] : g.lambda
        return U3(th, ph, la)
    end
    return g
end

function _u3_deriv_matrices(theta::Real, phi::Real, lambda::Real, ::Type{F}) where {F<:AbstractFloat}
    s, c = sincos(F(theta) / 2)
    a, b = cis(F(phi)), cis(F(lambda))
    M = SMatrix{2,2,Complex{F}}
    d_th = M(-s, c * a, -c * b, -s * a * b) / F(2)
    d_ph = M(0, im * s * a, 0, im * c * a * b)
    d_la = M(0, 0, -im * s * b, im * c * a * b)
    return (d_th, d_ph, d_la)
end

function _validate_grad_circuit(c::Circuit, nparams::Int)
    for op in c.ops
        op.gate isa Measure && throw(ArgumentError("gradients require a circuit without measurements"))
        all(q -> 1 <= q <= c.nqubits, op.qubits) && allunique(op.qubits) ||
            throw(ArgumentError("invalid gate operands"))
        g = op.gate
        if g isa Union{RX,RY,RZ,RXX,RYY,RZZ}
            if g.theta isa Parameter
                1 <= g.theta.index <= nparams ||
                    throw(BoundsError(1:nparams, g.theta.index))
            end
        elseif g isa U3
            for field in (g.theta, g.phi, g.lambda)
                if field isa Parameter
                    1 <= field.index <= nparams ||
                        throw(BoundsError(1:nparams, field.index))
                end
            end
        end
    end
    return nothing
end

function _prepare_pauli_sum_data(obs::PauliSum, nq::Int, ::Type{F}) where {F<:AbstractFloat}
    obs.nqubits == nq || throw(DimensionMismatch("observable width"))
    m = length(obs.terms)
    xs = Vector{UInt64}(undef, m)
    zs = Vector{UInt64}(undef, m)
    phases = Vector{Complex{F}}(undef, m)
    @inbounds for i in 1:m
        c = obs.coeffs[i]
        abs(imag(c)) <= 1e-12 || throw(ArgumentError("observable PauliSum must be Hermitian (real coefficients)"))
        p = obs.terms[i]
        x = _reverse_bits(only(p.xmask), nq)
        z = _reverse_bits(only(p.zmask), nq)
        xs[i] = x
        zs[i] = z
        phases[i] = Complex{F}(F(real(c))) * (Complex{F}(im)^count_ones(x & z))
    end
    return (xs, zs, phases)
end

function _prepare_pauli_sum_data(obs::PauliString, nq::Int, ::Type{F}) where {F<:AbstractFloat}
    obs.nqubits == nq || throw(DimensionMismatch("observable width"))
    x = _reverse_bits(only(obs.xmask), nq)
    z = _reverse_bits(only(obs.zmask), nq)
    phase = Complex{F}(im)^count_ones(x & z)
    return (UInt64[x], UInt64[z], Complex{F}[phase])
end

function _check_hermitian_matrix(H::AbstractMatrix, nq::Int, ::Type{F}) where {F<:AbstractFloat}
    d = 1 << nq
    size(H) == (d, d) || throw(DimensionMismatch("observable matrix size $(size(H)) does not match ($d, $d)"))
    tol = F === Float32 ? 1e-5 : 1e-10
    rtol = F === Float32 ? 1e-4 : 1e-8
    isapprox(H, H'; atol=tol, rtol=rtol) || throw(ArgumentError("observable matrix must be Hermitian"))
    return Matrix{Complex{F}}(H)
end

function _apply_pauli_data!(out::Vector{Complex{F}}, psi::Vector{Complex{F}},
                            xs::Vector{UInt64}, zs::Vector{UInt64},
                            phases::Vector{Complex{F}}) where {F<:AbstractFloat}
    n = length(psi)
    nterms = length(xs)
    if nterms == 0
        fill!(out, zero(Complex{F}))
        return out
    end
    if n >= 1024 && Threads.nthreads() > 1
        Threads.@threads :static for j in 0:(n - 1)
            ju = UInt64(j)
            acc = zero(Complex{F})
            @inbounds for t in 1:nterms
                src = ju ⊻ xs[t]
                amp = psi[Int(src) + 1]
                p = phases[t] * amp
                acc += isodd(count_ones(src & zs[t])) ? -p : p
            end
            @inbounds out[j + 1] = acc
        end
    else
        @inbounds for j in 0:(n - 1)
            ju = UInt64(j)
            acc = zero(Complex{F})
            for t in 1:nterms
                src = ju ⊻ xs[t]
                amp = psi[Int(src) + 1]
                p = phases[t] * amp
                acc += isodd(count_ones(src & zs[t])) ? -p : p
            end
            out[j + 1] = acc
        end
    end
    return out
end

function _init_cpu_state(nq::Int, ::Type{F}, init_state) where {F<:AbstractFloat}
    d = 1 << nq
    if init_state === nothing
        v = zeros(Complex{F}, d)
        v[1] = one(Complex{F})
        return v
    end
    length(init_state) == d || throw(DimensionMismatch("init_state length $(length(init_state)) does not match $d"))
    return Vector{Complex{F}}(init_state)
end

@inline function _gen_1q_pair(la, lb, pa, pb, kind::Int32)
    if kind == _PAU_GEN_X
        return imag(conj(la) * pb + conj(lb) * pa)
    elseif kind == _PAU_GEN_Y
        return real(conj(lb) * pa - conj(la) * pb)
    else # _PAU_GEN_Z
        return imag(conj(la) * pa - conj(lb) * pb)
    end
end

@inline function _gen_2q_quad(l00, l01, l10, l11, p00, p01, p10, p11, kind::Int32)
    if kind == _PAU_GEN_XX
        return imag(conj(l00) * p11 + conj(l01) * p10 + conj(l10) * p01 + conj(l11) * p00)
    elseif kind == _PAU_GEN_YY
        return imag(-conj(l00) * p11 + conj(l01) * p10 + conj(l10) * p01 - conj(l11) * p00)
    else # _PAU_GEN_ZZ
        return imag(conj(l00) * p00 - conj(l01) * p01 - conj(l10) * p10 + conj(l11) * p11)
    end
end

function _gen_expect_1q(lam::Vector{Complex{F}}, psi::Vector{Complex{F}},
                        m::Int, kind::Int32)::Float64 where {F<:AbstractFloat}
    blocks = length(psi) >> 1
    if blocks >= 32768 && Threads.nthreads() > 1
        nt = Threads.maxthreadid()
        parts = zeros(Float64, nt)
        Threads.@threads :static for i in 0:(blocks - 1)
            j = _insert(i, m) + 1
            @inbounds parts[Threads.threadid()] += Float64(
                _gen_1q_pair(lam[j], lam[j + m], psi[j], psi[j + m], kind),
            )
        end
        return sum(parts)
    else
        acc = 0.0
        @inbounds for i in 0:(blocks - 1)
            j = _insert(i, m) + 1
            acc += Float64(_gen_1q_pair(lam[j], lam[j + m], psi[j], psi[j + m], kind))
        end
        return acc
    end
end

function _gen_expect_2q(lam::Vector{Complex{F}}, psi::Vector{Complex{F}},
                        a::Int, b::Int, kind::Int32)::Float64 where {F<:AbstractFloat}
    blocks = length(psi) >> 2
    lo, hi = min(a, b), max(a, b)
    if blocks >= 32768 && Threads.nthreads() > 1
        nt = Threads.maxthreadid()
        parts = zeros(Float64, nt)
        Threads.@threads :static for i in 0:(blocks - 1)
            j = _insert(_insert(i, lo), hi) + 1
            @inbounds parts[Threads.threadid()] += Float64(_gen_2q_quad(
                lam[j], lam[j + b], lam[j + a], lam[j + a + b],
                psi[j], psi[j + b], psi[j + a], psi[j + a + b],
                kind,
            ))
        end
        return sum(parts)
    else
        acc = 0.0
        @inbounds for i in 0:(blocks - 1)
            j = _insert(_insert(i, lo), hi) + 1
            acc += Float64(_gen_2q_quad(
                lam[j], lam[j + b], lam[j + a], lam[j + a + b],
                psi[j], psi[j + b], psi[j + a], psi[j + a + b],
                kind,
            ))
        end
        return acc
    end
end

function _deriv_1q_expect(lam::Vector{Complex{F}}, psi::Vector{Complex{F}},
                          dU::SMatrix{2,2,Complex{F}}, m::Int)::Float64 where {F<:AbstractFloat}
    blocks = length(psi) >> 1
    d11, d12, d21, d22 = dU[1, 1], dU[1, 2], dU[2, 1], dU[2, 2]
    acc = 0.0
    @inbounds for i in 0:(blocks - 1)
        j = _insert(i, m) + 1
        la, lb = lam[j], lam[j + m]
        pa, pb = psi[j], psi[j + m]
        val = conj(la) * (d11 * pa + d12 * pb) + conj(lb) * (d21 * pa + d22 * pb)
        acc += 2.0 * Float64(real(val))
    end
    return acc
end

function _forward_cpu!(psi::Vector{Complex{F}}, c::Circuit, params::Vector{Float64}) where {F<:AbstractFloat}
    nq = c.nqubits
    for op in c.ops
        g = _instantiate_gate(op.gate, params)
        d = 1 << length(op.qubits)
        u = SMatrix{d,d,Complex{F}}(gate_matrix(g, F))
        masks = map(q -> 1 << (nq - q), op.qubits)
        _apply!(psi, u, masks)
    end
    return psi
end

function _apply_obs_cpu!(lam::Vector{Complex{F}}, psi::Vector{Complex{F}}, obs_prep) where {F<:AbstractFloat}
    if obs_prep isa Tuple
        xs, zs, phases = obs_prep
        _apply_pauli_data!(lam, psi, xs, zs, phases)
    else
        mul!(lam, obs_prep, psi)
    end
    return lam
end

function _adjoint_cpu(c::Circuit, obs, params::Vector{Float64}, ::Type{F}, init_state) where {F<:AbstractFloat}
    nq = c.nqubits
    obs_prep = obs isa AbstractMatrix ? _check_hermitian_matrix(obs, nq, F) : _prepare_pauli_sum_data(obs, nq, F)
    psi = _init_cpu_state(nq, F, init_state)
    _forward_cpu!(psi, c, params)

    lam = similar(psi)
    _apply_obs_cpu!(lam, psi, obs_prep)
    energy = Float64(real(dot(psi, lam)))

    grad = zeros(Float64, length(params))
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
                    grad[pidx] += _gen_expect_1q(lam, psi, masks[1], kind)
                else
                    grad[pidx] += _gen_expect_2q(lam, psi, masks[1], masks[2], kind)
                end
            end
            _apply!(psi, udag, masks)
            _apply!(lam, udag, masks)
        elseif raw_g isa U3 && (raw_g.theta isa Parameter || raw_g.phi isa Parameter || raw_g.lambda isa Parameter)
            _apply!(psi, udag, masks)
            d_th, d_ph, d_la = _u3_deriv_matrices(g.theta, g.phi, g.lambda, F)
            if raw_g.theta isa Parameter
                grad[raw_g.theta.index] += _deriv_1q_expect(lam, psi, d_th, masks[1])
            end
            if raw_g.phi isa Parameter
                grad[raw_g.phi.index] += _deriv_1q_expect(lam, psi, d_ph, masks[1])
            end
            if raw_g.lambda isa Parameter
                grad[raw_g.lambda.index] += _deriv_1q_expect(lam, psi, d_la, masks[1])
            end
            _apply!(lam, udag, masks)
        else
            _apply!(psi, udag, masks)
            _apply!(lam, udag, masks)
        end
    end

    return (energy, grad)
end

# Parameter-shift rule over individual gate occurrences (handles shared parameters cleanly).
function _pshift_eval_cpu!(psi::Vector{Complex{F}}, lam::Vector{Complex{F}},
                           base_state::Vector{Complex{F}}, c::Circuit,
                           occ_angles::Vector{Float64}, occ_slot::Vector{Int},
                           obs_prep) where {F<:AbstractFloat}
    copyto!(psi, base_state)
    nq = c.nqubits
    pos = 1
    for op in c.ops
        raw_g = op.gate
        g = if raw_g isa RX
            a = raw_g.theta isa Parameter ? occ_angles[pos] : raw_g.theta
            raw_g.theta isa Parameter && (pos += 1)
            RX(a)
        elseif raw_g isa RY
            a = raw_g.theta isa Parameter ? occ_angles[pos] : raw_g.theta
            raw_g.theta isa Parameter && (pos += 1)
            RY(a)
        elseif raw_g isa RZ
            a = raw_g.theta isa Parameter ? occ_angles[pos] : raw_g.theta
            raw_g.theta isa Parameter && (pos += 1)
            RZ(a)
        elseif raw_g isa RXX
            a = raw_g.theta isa Parameter ? occ_angles[pos] : raw_g.theta
            raw_g.theta isa Parameter && (pos += 1)
            RXX(a)
        elseif raw_g isa RYY
            a = raw_g.theta isa Parameter ? occ_angles[pos] : raw_g.theta
            raw_g.theta isa Parameter && (pos += 1)
            RYY(a)
        elseif raw_g isa RZZ
            a = raw_g.theta isa Parameter ? occ_angles[pos] : raw_g.theta
            raw_g.theta isa Parameter && (pos += 1)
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
        _apply!(psi, u, masks)
    end
    _apply_obs_cpu!(lam, psi, obs_prep)
    return Float64(real(dot(psi, lam)))
end

function _collect_occurrences(c::Circuit, params::Vector{Float64})
    occ_angles = Float64[]
    occ_slot = Int[]
    for op in c.ops
        g = op.gate
        if g isa Union{RX,RY,RZ,RXX,RYY,RZZ}
            if g.theta isa Parameter
                push!(occ_angles, params[g.theta.index])
                push!(occ_slot, g.theta.index)
            end
        elseif g isa U3
            for field in (g.theta, g.phi, g.lambda)
                if field isa Parameter
                    push!(occ_angles, params[field.index])
                    push!(occ_slot, field.index)
                end
            end
        end
    end
    return (occ_angles, occ_slot)
end

function _parameter_shift_cpu(c::Circuit, obs, params::Vector{Float64}, ::Type{F}, init_state) where {F<:AbstractFloat}
    nq = c.nqubits
    obs_prep = obs isa AbstractMatrix ? _check_hermitian_matrix(obs, nq, F) : _prepare_pauli_sum_data(obs, nq, F)
    base_state = _init_cpu_state(nq, F, init_state)
    psi = similar(base_state)
    lam = similar(base_state)
    occ_angles, occ_slot = _collect_occurrences(c, params)
    energy = _pshift_eval_cpu!(psi, lam, base_state, c, occ_angles, occ_slot, obs_prep)

    grad = zeros(Float64, length(params))
    shift = Float64(pi) / 2.0
    for j in eachindex(occ_slot)
        orig = occ_angles[j]
        occ_angles[j] = orig + shift
        ep = _pshift_eval_cpu!(psi, lam, base_state, c, occ_angles, occ_slot, obs_prep)
        occ_angles[j] = orig - shift
        em = _pshift_eval_cpu!(psi, lam, base_state, c, occ_angles, occ_slot, obs_prep)
        occ_angles[j] = orig
        grad[occ_slot[j]] += 0.5 * (ep - em)
    end
    return (energy, grad)
end

"""
    expectation_and_gradient(c::Circuit, obs, params;
                             method::Symbol=:adjoint,
                             device::Symbol=:auto,
                             precision::Type{<:AbstractFloat}=Float64,
                             init_state=nothing) -> (energy::Float64, grad::Vector{Float64})

Compute the expectation value `⟨ψ(params)|obs|ψ(params)⟩` and its exact gradient
with respect to `params` (1-based `Parameter(k)` slots matching `bind_parameters`).

Supported observables: `PauliString`, `PauliSum` (matrix-free on CPU and GPU), and
Hermitian dense `AbstractMatrix`.

Supported parameterized gates: `RX`, `RY`, `RZ`, `RXX`, `RYY`, `RZZ`, and `U3`,
including repeated/shared parameter slots.

Methods:
- `:adjoint` (default): O(depth) reverse-mode statevector adjoint differentiation
- `:parameter_shift`: exact `(E(θ + π/2) - E(θ - π/2)) / 2` over gate occurrences

Devices:
- `:auto` (default): uses GPU when `CUDA` is loaded and functional and the circuit
  meets the positive-gain threshold (`nqubits >= 14` for `:adjoint`, `nqubits >= 12`
  for `:parameter_shift`, and non-empty `c.ops`); otherwise falls back to `:cpu`
- `:cpu`: always runs on CPU
- `:gpu`: requires `using CUDA` and functional GPU; keeps `|ψ⟩` and `|λ⟩` resident on GPU
"""
function expectation_and_gradient(
    c::Circuit,
    obs::Union{PauliString,PauliSum,AbstractMatrix{<:Number}},
    params::AbstractVector{<:Real};
    method::Symbol=:adjoint,
    device::Symbol=:auto,
    precision::Type{<:AbstractFloat}=Float64,
    init_state::Union{Nothing,AbstractVector{<:Number}}=nothing,
)::Tuple{Float64,Vector{Float64}}
    method in (:adjoint, :parameter_shift) ||
        throw(ArgumentError("method must be :adjoint or :parameter_shift, got :$method"))
    device in (:auto, :cpu, :gpu) ||
        throw(ArgumentError("device must be :auto, :cpu, or :gpu, got :$device"))
    precision in (Float32, Float64) ||
        throw(ArgumentError("precision must be Float32 or Float64"))
    pvec = Float64.(params)
    all(isfinite, pvec) || throw(ArgumentError("params must be finite real numbers"))
    _validate_grad_circuit(c, length(pvec))
    _check_dense_size(c.nqubits, precision)

    min_qubits = method === :adjoint ? _GPU_ADJOINT_MIN_QUBITS : _GPU_PSHIFT_MIN_QUBITS
    ext = _resolve_device(device, c.nqubits >= min_qubits && !isempty(c.ops))
    if !isnothing(ext)
        return method === :adjoint ?
            ext.adjoint_gradient(c, obs, pvec, precision, init_state) :
            ext.parameter_shift_gradient(c, obs, pvec, precision, init_state)
    end
    return method === :adjoint ?
        _adjoint_cpu(c, obs, pvec, precision, init_state) :
        _parameter_shift_cpu(c, obs, pvec, precision, init_state)
end

function _lbfgs_direction(g::Vector{Float64},
                          s_hist::Vector{Vector{Float64}},
                          y_hist::Vector{Vector{Float64}},
                          rho_hist::Vector{Float64})::Vector{Float64}
    k = length(s_hist)
    k == 0 && return -g
    q = copy(g)
    alpha = Vector{Float64}(undef, k)
    for i in k:-1:1
        a = rho_hist[i] * dot(s_hist[i], q)
        alpha[i] = a
        @. q = q - a * y_hist[i]
    end
    yy = dot(y_hist[k], y_hist[k])
    gamma = yy > 0.0 ? (dot(s_hist[k], y_hist[k]) / yy) : 1.0
    r = gamma .* q
    for i in 1:k
        beta = rho_hist[i] * dot(y_hist[i], r)
        @. r = r + s_hist[i] * (alpha[i] - beta)
    end
    return -r
end

function _lbfgs_pass(f_and_g, x0::Vector{Float64};
                     max_iters::Int, g_tol::Float64, f_tol::Float64,
                     x_tol::Float64, m::Int)
    x = copy(x0)
    f, g = f_and_g(x)
    gn = norm(g)
    best_x, best_f, best_gn = copy(x), f, gn
    gn <= g_tol && return (x=best_x, f=best_f, gn=best_gn, converged=true, iters=0)

    s_hist = Vector{Float64}[]
    y_hist = Vector{Float64}[]
    rho_hist = Float64[]
    c1 = 1e-4
    iters = 0
    converged = false

    for it in 1:max_iters
        iters = it
        p = _lbfgs_direction(g, s_hist, y_hist, rho_hist)
        dg = dot(p, g)
        if !isfinite(dg) || dg >= 0.0
            empty!(s_hist); empty!(y_hist); empty!(rho_hist)
            p = -g
            dg = dot(p, g)
        end

        alpha = 1.0
        accepted = false
        x_new = similar(x)
        f_new = f
        g_new = g
        for _ in 1:30
            @. x_new = x + alpha * p
            f_trial, g_trial = f_and_g(x_new)
            if isfinite(f_trial) && f_trial <= f + c1 * alpha * dg
                f_new = f_trial
                g_new = g_trial
                accepted = true
                break
            end
            alpha *= 0.5
        end

        if !accepted
            break
        end

        s = x_new .- x
        y = g_new .- g
        df = abs(f - f_new)
        x = x_new
        f = f_new
        g = g_new
        gn = norm(g)
        if f < best_f
            best_x, best_f, best_gn = copy(x), f, gn
        end

        if gn <= g_tol || (df <= f_tol && norm(s) <= x_tol)
            converged = true
            break
        end

        sy = dot(s, y)
        if sy > 1e-12 * norm(s) * norm(y)
            if length(s_hist) == m
                popfirst!(s_hist); popfirst!(y_hist); popfirst!(rho_hist)
            end
            push!(s_hist, s)
            push!(y_hist, y)
            push!(rho_hist, 1.0 / sy)
        end
    end

    return (x=best_x, f=best_f, gn=best_gn, converged=converged, iters=iters)
end

"""
    optimize_vqe(c::Circuit, obs, theta0;
                 method::Symbol=:adjoint,
                 device::Symbol=:auto,
                 precision::Type{<:AbstractFloat}=Float64,
                 init_state=nothing,
                 max_iters::Int=200,
                 g_tol::Real=1e-7,
                 f_tol::Real=1e-10,
                 x_tol::Real=1e-10,
                 m::Int=10) -> NamedTuple

Pure-Julia two-pass L-BFGS VQE optimizer using `expectation_and_gradient`.

If the first pass stops unconverged, resets the L-BFGS curvature history and runs
one fresh-memory second pass from the best parameters found. Re-evaluates energy
and gradient at the returned `theta` so `(theta, energy, grad_norm)` are strictly
consistent. `device` accepts `:auto` (default), `:cpu`, or `:gpu` and is forwarded
to `expectation_and_gradient`.
"""
function optimize_vqe(
    c::Circuit,
    obs::Union{PauliString,PauliSum,AbstractMatrix{<:Number}},
    theta0::AbstractVector{<:Real};
    method::Symbol=:adjoint,
    device::Symbol=:auto,
    precision::Type{<:AbstractFloat}=Float64,
    init_state::Union{Nothing,AbstractVector{<:Number}}=nothing,
    max_iters::Int=200,
    g_tol::Real=1e-7,
    f_tol::Real=1e-10,
    x_tol::Real=1e-10,
    m::Int=10,
)
    max_iters >= 1 || throw(ArgumentError("max_iters must be positive"))
    m >= 1 || throw(ArgumentError("m must be positive"))
    f_and_g = th -> expectation_and_gradient(
        c, obs, th; method=method, device=device, precision=precision, init_state=init_state,
    )
    r1 = _lbfgs_pass(f_and_g, Float64.(theta0);
                     max_iters=max_iters, g_tol=Float64(g_tol),
                     f_tol=Float64(f_tol), x_tol=Float64(x_tol), m=m)
    best = r1
    total_iters = r1.iters
    passes = 1
    if !r1.converged
        r2 = _lbfgs_pass(f_and_g, r1.x;
                         max_iters=max_iters, g_tol=Float64(g_tol),
                         f_tol=Float64(f_tol), x_tol=Float64(x_tol), m=m)
        total_iters += r2.iters
        passes = 2
        if r2.f <= r1.f
            best = r2
        end
    end
    energy_f, grad_f = f_and_g(best.x)
    gn_f = norm(grad_f)
    return (
        theta=best.x,
        energy=energy_f,
        grad_norm=gn_f,
        converged=best.converged || gn_f <= Float64(g_tol),
        iters=total_iters,
        passes=passes,
    )
end
