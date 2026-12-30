export transpile

const _TRANSPILE_KNOWN_BASIS = Set{Symbol}([
    :id, :x, :y, :z, :h, :s, :sdg, :t, :tdg, :sx,
    :rx, :ry, :rz, :u3, :cx, :cy, :cz, :swap, :rxx, :ryy, :rzz,
])

function _wrap_angle(x::Float64)::Float64
    y = mod(x + Float64(pi), 2.0 * Float64(pi)) - Float64(pi)
    if y == -Float64(pi)
        return Float64(pi)
    end
    return y == 0.0 ? 0.0 : y
end

function _is_zero_angle(a, atol::Float64)::Bool
    a isa Real || return false
    return abs(_wrap_angle(Float64(a))) <= atol
end

function _gate_symbol(g::AbstractGate)::Union{Symbol, Nothing}
    g isa Id && return :id
    g isa X && return :x
    g isa Y && return :y
    g isa Z && return :z
    g isa H && return :h
    g isa S && return :s
    g isa Sdg && return :sdg
    g isa T && return :t
    g isa Tdg && return :tdg
    g isa SX && return :sx
    g isa RX && return :rx
    g isa RY && return :ry
    g isa RZ && return :rz
    g isa U3 && return :u3
    g isa CX && return :cx
    g isa CY && return :cy
    g isa CZ && return :cz
    g isa SWAP && return :swap
    g isa RXX && return :rxx
    g isa RYY && return :ryy
    g isa RZZ && return :rzz
    return nothing
end

function _validate_basis(basis)::Set{Symbol}
    bset = Set{Symbol}()
    for item in basis
        item isa Symbol || throw(ArgumentError("basis gate must be a Symbol, got $(typeof(item))"))
        item in _TRANSPILE_KNOWN_BASIS || throw(ArgumentError("unsupported basis gate :$item"))
        push!(bset, item)
    end
    n_rot = count(s -> s in bset, (:rx, :ry, :rz))
    if !(:u3 in bset) && n_rot < 2
        throw(ArgumentError("basis must include :u3 or at least two of (:rx, :ry, :rz) for single-qubit decomposition"))
    end
    return bset
end

"""
    _zyz_decompose(U, atol) -> (lambda, theta, phi)

Decompose a 2x2 unitary matrix `U` into circuit-order angles `(lambda, theta, phi)`
such that `RZ(phi) * RY(theta) * RZ(lambda) ≈ exp(-im * alpha) * U`.
"""
function _zyz_decompose(U::SMatrix{2, 2, ComplexF64, 4}, atol::Float64)::NTuple{3, Float64}
    d = U[1, 1] * U[2, 2] - U[1, 2] * U[2, 1]
    alpha = angle(d) / 2.0
    V = U * cis(-alpha)

    c = hypot(abs(V[1, 1]), abs(V[2, 2]))
    s = hypot(abs(V[2, 1]), abs(V[1, 2]))
    theta = 2.0 * atan(s, c)

    if theta <= atol
        lambda = _wrap_angle(2.0 * angle(V[2, 2]))
        return (abs(lambda) <= atol ? 0.0 : lambda, 0.0, 0.0)
    elseif abs(Float64(pi) - theta) <= atol
        lambda = _wrap_angle(angle((-V[1, 2]) * conj(V[2, 1])))
        return (abs(lambda) <= atol ? 0.0 : lambda, Float64(pi), 0.0)
    else
        a = angle(V[2, 2]) # (phi + lambda) / 2
        b = angle(V[2, 1]) # (phi - lambda) / 2
        phi = _wrap_angle(a + b)
        lambda = _wrap_angle(a - b)
        return (
            abs(lambda) <= atol ? 0.0 : lambda,
            abs(theta) <= atol ? 0.0 : theta,
            abs(phi) <= atol ? 0.0 : phi,
        )
    end
end

function _is_pure_rx(U::SMatrix{2, 2, ComplexF64, 4}, atol::Float64)::Union{Float64, Nothing}
    d = U[1, 1] * U[2, 2] - U[1, 2] * U[2, 1]
    V = U * cis(-angle(d) / 2.0)
    # Match V ≈ ± [cos(t/2)  -i sin(t/2); -i sin(t/2)  cos(t/2)]
    if abs(V[1, 1] - V[2, 2]) <= atol &&
       abs(imag(V[1, 1])) <= atol &&
       abs(V[1, 2] - V[2, 1]) <= atol &&
       abs(real(V[1, 2])) <= atol
        theta = _wrap_angle(2.0 * atan(-imag(V[2, 1]), real(V[1, 1])))
        return abs(theta) <= atol ? 0.0 : theta
    end
    return nothing
end

function _emit_rot_basis!(out::Vector{Instruction}, g::AbstractGate{1}, q::Int, basis::Set{Symbol}, atol::Float64)
    if g isa RX
        _is_zero_angle(g.theta, atol) && return
        if :rx in basis
            push!(out, Instruction(g, (q,), 0))
        elseif :ry in basis && :rz in basis
            # RZ(-pi/2) * RY(theta) * RZ(pi/2) == RX(theta)
            push!(out, Instruction(RZ(Float64(pi) / 2.0), (q,), 0))
            push!(out, Instruction(RY(g.theta), (q,), 0))
            push!(out, Instruction(RZ(-Float64(pi) / 2.0), (q,), 0))
        elseif :u3 in basis
            push!(out, Instruction(U3(g.theta, -Float64(pi) / 2.0, Float64(pi) / 2.0), (q,), 0))
        else
            throw(ArgumentError("cannot decompose RX into basis $basis"))
        end
    elseif g isa RY
        _is_zero_angle(g.theta, atol) && return
        if :ry in basis
            push!(out, Instruction(g, (q,), 0))
        elseif :rx in basis && :rz in basis
            # RZ(pi/2) * RX(theta) * RZ(-pi/2) == RY(theta)
            push!(out, Instruction(RZ(-Float64(pi) / 2.0), (q,), 0))
            push!(out, Instruction(RX(g.theta), (q,), 0))
            push!(out, Instruction(RZ(Float64(pi) / 2.0), (q,), 0))
        elseif :u3 in basis
            push!(out, Instruction(U3(g.theta, 0.0, 0.0), (q,), 0))
        else
            throw(ArgumentError("cannot decompose RY into basis $basis"))
        end
    elseif g isa RZ
        _is_zero_angle(g.theta, atol) && return
        if :rz in basis
            push!(out, Instruction(g, (q,), 0))
        elseif :rx in basis && :ry in basis
            # RX(pi/2) * RY(theta) * RX(-pi/2) == RZ(theta)
            push!(out, Instruction(RX(-Float64(pi) / 2.0), (q,), 0))
            push!(out, Instruction(RY(g.theta), (q,), 0))
            push!(out, Instruction(RX(Float64(pi) / 2.0), (q,), 0))
        elseif :u3 in basis
            push!(out, Instruction(U3(0.0, 0.0, g.theta), (q,), 0))
        else
            throw(ArgumentError("cannot decompose RZ into basis $basis"))
        end
    else
        throw(ArgumentError("unexpected rotation gate $(typeof(g))"))
    end
end

function _emit_unitary_1q!(out::Vector{Instruction}, U::SMatrix{2, 2, ComplexF64, 4}, q::Int, basis::Set{Symbol}, atol::Float64)
    if :rx in basis
        rx_theta = _is_pure_rx(U, atol)
        if rx_theta !== nothing
            rx_theta == 0.0 && return
            push!(out, Instruction(RX(rx_theta), (q,), 0))
            return
        end
    end
    lambda, theta, phi = _zyz_decompose(U, atol)
    if :u3 in basis && !(:ry in basis && :rz in basis)
        if lambda == 0.0 && theta == 0.0 && phi == 0.0
            return
        end
        push!(out, Instruction(U3(theta, phi, lambda), (q,), 0))
        return
    end
    lambda != 0.0 && _emit_rot_basis!(out, RZ(lambda), q, basis, atol)
    theta != 0.0 && _emit_rot_basis!(out, RY(theta), q, basis, atol)
    phi != 0.0 && _emit_rot_basis!(out, RZ(phi), q, basis, atol)
end

function _emit_1q_basis!(out::Vector{Instruction}, g::AbstractGate{1}, q::Int, basis::Set{Symbol}, atol::Float64)
    g isa Id && return
    sym = _gate_symbol(g)
    if sym !== nothing && sym in basis
        if g isa Union{RX, RY, RZ} && _is_zero_angle(g.theta, atol)
            return
        end
        push!(out, Instruction(g, (q,), 0))
        return
    end

    hp = Float64(pi) / 2.0
    qp = Float64(pi) / 4.0

    if g isa X
        _emit_rot_basis!(out, RX(Float64(pi)), q, basis, atol)
    elseif g isa Y
        _emit_rot_basis!(out, RY(Float64(pi)), q, basis, atol)
    elseif g isa Z
        _emit_rot_basis!(out, RZ(Float64(pi)), q, basis, atol)
    elseif g isa S
        _emit_rot_basis!(out, RZ(hp), q, basis, atol)
    elseif g isa Sdg
        _emit_rot_basis!(out, RZ(-hp), q, basis, atol)
    elseif g isa T
        _emit_rot_basis!(out, RZ(qp), q, basis, atol)
    elseif g isa Tdg
        _emit_rot_basis!(out, RZ(-qp), q, basis, atol)
    elseif g isa SX
        _emit_rot_basis!(out, RX(hp), q, basis, atol)
    elseif g isa H
        # RY(pi/2) * RZ(pi) == -i * H
        _emit_rot_basis!(out, RZ(Float64(pi)), q, basis, atol)
        _emit_rot_basis!(out, RY(hp), q, basis, atol)
    elseif g isa Union{RX, RY, RZ}
        _emit_rot_basis!(out, g, q, basis, atol)
    elseif g isa U3
        # RZ(phi) * RY(theta) * RZ(lambda) == exp(-i*(phi+lambda)/2) * U3(theta, phi, lambda)
        if g.theta isa Real && g.phi isa Real && g.lambda isa Real
            U = SMatrix{2, 2, ComplexF64, 4}(gate_matrix(g, Float64))
            _emit_unitary_1q!(out, U, q, basis, atol)
        else
            _emit_rot_basis!(out, RZ(g.lambda), q, basis, atol)
            _emit_rot_basis!(out, RY(g.theta), q, basis, atol)
            _emit_rot_basis!(out, RZ(g.phi), q, basis, atol)
        end
    elseif g isa UnitaryGate{1}
        U = SMatrix{2, 2, ComplexF64, 4}(g.matrix)
        _emit_unitary_1q!(out, U, q, basis, atol)
    else
        throw(ArgumentError("unsupported 1-qubit gate in transpile: $(typeof(g))"))
    end
end

function _emit_2q_basis!(out::Vector{Instruction}, g::AbstractGate{2}, qs::NTuple{2, Int}, basis::Set{Symbol}, atol::Float64)
    a, b = qs
    sym = _gate_symbol(g)
    if sym !== nothing && sym in basis
        if g isa Union{RXX, RYY, RZZ} && _is_zero_angle(g.theta, atol)
            return
        end
        push!(out, Instruction(g, (a, b), 0))
        return
    end

    hp = Float64(pi) / 2.0

    if g isa CZ
        if :cx in basis
            # RY(-pi/2) * X * RY(pi/2) == Z
            _emit_rot_basis!(out, RY(hp), b, basis, atol)
            push!(out, Instruction(CX(), (a, b), 0))
            _emit_rot_basis!(out, RY(-hp), b, basis, atol)
        else
            throw(ArgumentError("cannot decompose CZ into basis $basis (requires :cz or :cx)"))
        end
    elseif g isa CX
        if :cz in basis
            # RY(pi/2) * Z * RY(-pi/2) == X
            _emit_rot_basis!(out, RY(-hp), b, basis, atol)
            push!(out, Instruction(CZ(), (a, b), 0))
            _emit_rot_basis!(out, RY(hp), b, basis, atol)
        else
            throw(ArgumentError("cannot decompose CX into basis $basis (requires :cx or :cz)"))
        end
    elseif g isa CY
        if :cz in basis
            # RX(-pi/2) * Z * RX(pi/2) == Y
            _emit_rot_basis!(out, RX(hp), b, basis, atol)
            push!(out, Instruction(CZ(), (a, b), 0))
            _emit_rot_basis!(out, RX(-hp), b, basis, atol)
        elseif :cx in basis
            # S * X * Sdg == Y
            _emit_rot_basis!(out, RZ(-hp), b, basis, atol)
            push!(out, Instruction(CX(), (a, b), 0))
            _emit_rot_basis!(out, RZ(hp), b, basis, atol)
        else
            throw(ArgumentError("cannot decompose CY into basis $basis (requires :cy, :cz, or :cx)"))
        end
    elseif g isa SWAP
        _emit_2q_basis!(out, CX(), (a, b), basis, atol)
        _emit_2q_basis!(out, CX(), (b, a), basis, atol)
        _emit_2q_basis!(out, CX(), (a, b), basis, atol)
    elseif g isa RXX
        _is_zero_angle(g.theta, atol) && return
        if :cx in basis || :cz in basis || :rzz in basis
            # Exact identity: RY(pi/2)^{⊗2} * RZZ(theta) * RY(-pi/2)^{⊗2} == RXX(theta)
            _emit_rot_basis!(out, RY(-hp), a, basis, atol)
            _emit_rot_basis!(out, RY(-hp), b, basis, atol)
            _emit_2q_basis!(out, RZZ(g.theta), (a, b), basis, atol)
            _emit_rot_basis!(out, RY(hp), a, basis, atol)
            _emit_rot_basis!(out, RY(hp), b, basis, atol)
        else
            throw(ArgumentError("cannot decompose RXX into basis $basis (requires :rxx, :rzz, :cz, or :cx)"))
        end
    elseif g isa RYY
        _is_zero_angle(g.theta, atol) && return
        if :cx in basis || :cz in basis || :rzz in basis
            # Exact identity: RX(-pi/2)^{⊗2} * RZZ(theta) * RX(pi/2)^{⊗2} == RYY(theta)
            _emit_rot_basis!(out, RX(hp), a, basis, atol)
            _emit_rot_basis!(out, RX(hp), b, basis, atol)
            _emit_2q_basis!(out, RZZ(g.theta), (a, b), basis, atol)
            _emit_rot_basis!(out, RX(-hp), a, basis, atol)
            _emit_rot_basis!(out, RX(-hp), b, basis, atol)
        else
            throw(ArgumentError("cannot decompose RYY into basis $basis (requires :ryy, :rzz, :cz, or :cx)"))
        end
    elseif g isa RZZ
        _is_zero_angle(g.theta, atol) && return
        if :cx in basis
            push!(out, Instruction(CX(), (a, b), 0))
            _emit_rot_basis!(out, RZ(g.theta), b, basis, atol)
            push!(out, Instruction(CX(), (a, b), 0))
        elseif :cz in basis
            if g.theta isa Real
                # Exact 5-gate identity:
                # RY(pi/2)(b) * CZ(a,b) * RX(-theta)(b) * CZ(a,b) * RY(-pi/2)(b) == RZZ(theta)(a,b)
                _emit_rot_basis!(out, RY(-hp), b, basis, atol)
                push!(out, Instruction(CZ(), (a, b), 0))
                _emit_rot_basis!(out, RX(-Float64(g.theta)), b, basis, atol)
                push!(out, Instruction(CZ(), (a, b), 0))
                _emit_rot_basis!(out, RY(hp), b, basis, atol)
            else
                _emit_2q_basis!(out, CX(), (a, b), basis, atol)
                _emit_rot_basis!(out, RZ(g.theta), b, basis, atol)
                _emit_2q_basis!(out, CX(), (a, b), basis, atol)
            end
        else
            throw(ArgumentError("cannot decompose RZZ into basis $basis (requires :rzz, :cz, or :cx)"))
        end
    elseif g isa UnitaryGate
        throw(ArgumentError("unsupported 2-qubit UnitaryGate in transpile"))
    else
        throw(ArgumentError("unsupported 2-qubit gate in transpile: $(typeof(g))"))
    end
end

function _decompose_ops(ops::Vector{Instruction}, basis::Set{Symbol}, atol::Float64)::Vector{Instruction}
    out = Instruction[]
    for op in ops
        g = op.gate
        if g isa AbstractGate{1}
            _emit_1q_basis!(out, g, op.qubits[1], basis, atol)
        elseif g isa AbstractGate{2}
            _emit_2q_basis!(out, g, op.qubits, basis, atol)
        else
            throw(ArgumentError("unsupported gate arity in transpile: $(typeof(g))"))
        end
    end
    return out
end

function _try_combine_1q(g1::AbstractGate{1}, g2::AbstractGate{1}, atol::Float64)::Tuple{Symbol, Union{Nothing, AbstractGate{1}}}
    # Returns (:none, nothing), (:cancel, nothing), or (:replace, new_gate)
    if (g1 isa X && g2 isa X) || (g1 isa Y && g2 isa Y) ||
       (g1 isa Z && g2 isa Z) || (g1 isa H && g2 isa H) ||
       (g1 isa S && g2 isa Sdg) || (g1 isa Sdg && g2 isa S) ||
       (g1 isa T && g2 isa Tdg) || (g1 isa Tdg && g2 isa T)
        return (:cancel, nothing)
    end
    if g1 isa RX && g2 isa RX && g1.theta isa Real && g2.theta isa Real
        t = _wrap_angle(Float64(g1.theta) + Float64(g2.theta))
        return abs(t) <= atol ? (:cancel, nothing) : (:replace, RX(t))
    elseif g1 isa RY && g2 isa RY && g1.theta isa Real && g2.theta isa Real
        t = _wrap_angle(Float64(g1.theta) + Float64(g2.theta))
        return abs(t) <= atol ? (:cancel, nothing) : (:replace, RY(t))
    elseif g1 isa RZ && g2 isa RZ && g1.theta isa Real && g2.theta isa Real
        t = _wrap_angle(Float64(g1.theta) + Float64(g2.theta))
        return abs(t) <= atol ? (:cancel, nothing) : (:replace, RZ(t))
    end
    return (:none, nothing)
end

function _try_combine_2q(
    g1::AbstractGate{2},
    qs1::NTuple{2, Int},
    g2::AbstractGate{2},
    qs2::NTuple{2, Int},
    atol::Float64,
)::Tuple{Symbol, Union{Nothing, AbstractGate{2}}}
    same_order = (qs1 == qs2)
    same_set = same_order || (qs1[1] == qs2[2] && qs1[2] == qs2[1])

    if same_order && ((g1 isa CX && g2 isa CX) || (g1 isa CY && g2 isa CY))
        return (:cancel, nothing)
    end
    if same_set && ((g1 isa CZ && g2 isa CZ) || (g1 isa SWAP && g2 isa SWAP))
        return (:cancel, nothing)
    end
    if same_set && g1 isa RXX && g2 isa RXX && g1.theta isa Real && g2.theta isa Real
        t = _wrap_angle(Float64(g1.theta) + Float64(g2.theta))
        return abs(t) <= atol ? (:cancel, nothing) : (:replace, RXX(t))
    end
    if same_set && g1 isa RYY && g2 isa RYY && g1.theta isa Real && g2.theta isa Real
        t = _wrap_angle(Float64(g1.theta) + Float64(g2.theta))
        return abs(t) <= atol ? (:cancel, nothing) : (:replace, RYY(t))
    end
    if same_set && g1 isa RZZ && g2 isa RZZ && g1.theta isa Real && g2.theta isa Real
        t = _wrap_angle(Float64(g1.theta) + Float64(g2.theta))
        return abs(t) <= atol ? (:cancel, nothing) : (:replace, RZZ(t))
    end
    return (:none, nothing)
end

function _cancel_adjacent(ops::Vector{Instruction}, nqubits::Int, atol::Float64)::Vector{Instruction}
    kept = Instruction[]
    alive = Bool[]
    stacks = [Int[] for _ in 1:nqubits]

    for op in ops
        g = op.gate
        if g isa Id
            continue
        elseif g isa Union{RX, RY, RZ} && _is_zero_angle(g.theta, atol)
            continue
        elseif g isa Union{RXX, RYY, RZZ} && _is_zero_angle(g.theta, atol)
            continue
        end

        if g isa AbstractGate{1}
            q = op.qubits[1]
            st = stacks[q]
            if !isempty(st)
                top = last(st)
                prev = kept[top]
                if prev.gate isa AbstractGate{1}
                    action, new_g = _try_combine_1q(prev.gate, g, atol)
                    if action == :cancel
                        alive[top] = false
                        pop!(st)
                        continue
                    elseif action == :replace
                        kept[top] = Instruction(new_g, (q,), 0)
                        continue
                    end
                end
            end
            push!(kept, op)
            push!(alive, true)
            push!(st, length(kept))
        elseif g isa AbstractGate{2}
            q1, q2 = op.qubits
            st1 = stacks[q1]
            st2 = stacks[q2]
            if !isempty(st1) && !isempty(st2) && last(st1) == last(st2)
                top = last(st1)
                prev = kept[top]
                if prev.gate isa AbstractGate{2}
                    action, new_g = _try_combine_2q(prev.gate, prev.qubits, g, op.qubits, atol)
                    if action == :cancel
                        alive[top] = false
                        pop!(st1)
                        pop!(st2)
                        continue
                    elseif action == :replace
                        kept[top] = Instruction(new_g, prev.qubits, 0)
                        continue
                    end
                end
            end
            push!(kept, op)
            push!(alive, true)
            idx = length(kept)
            push!(st1, idx)
            push!(st2, idx)
        else
            push!(kept, op)
            push!(alive, true)
            for q in op.qubits
                push!(stacks[q], length(kept))
            end
        end
    end

    return [kept[i] for i in eachindex(kept) if alive[i]]
end

function _is_numeric_1q(g::AbstractGate)::Bool
    g isa AbstractGate{1} || return false
    g isa Measure && return false
    if g isa Union{RX, RY, RZ}
        return g.theta isa Real
    elseif g isa U3
        return g.theta isa Real && g.phi isa Real && g.lambda isa Real
    end
    return true
end

function _fuse_single_qubit(
    ops::Vector{Instruction},
    nqubits::Int,
    basis::Set{Symbol},
    atol::Float64,
)::Vector{Instruction}
    out = Instruction[]
    pending = Vector{Union{Nothing, SMatrix{2, 2, ComplexF64, 4}}}(nothing, nqubits)

    function flush_qubit(q::Int)
        U = pending[q]
        if U !== nothing
            _emit_unitary_1q!(out, U, q, basis, atol)
            pending[q] = nothing
        end
    end

    for op in ops
        g = op.gate
        if _is_numeric_1q(g)
            q = op.qubits[1]
            M = SMatrix{2, 2, ComplexF64, 4}(gate_matrix(g, Float64))
            pending[q] = pending[q] === nothing ? M : M * pending[q]
        else
            for q in op.qubits
                flush_qubit(q)
            end
            push!(out, op)
        end
    end

    for q in 1:nqubits
        flush_qubit(q)
    end
    return out
end

"""
    transpile(c::Circuit; basis=[:rx, :ry, :rz, :cz], fuse=true, cancel=true, atol=1e-12) -> Circuit

Lightweight transpilation of `c` into the requested gate `basis`, equivalent up to
global phase while preserving terminal measurement mappings.

Options:
- `basis`: target gate symbols (default `[:rx, :ry, :rz, :cz]`).
- `fuse`: fuse consecutive numeric single-qubit gates before decomposing.
- `cancel`: cancel adjacent inverse/self-inverse gates and merge same-axis rotations.
- `atol`: numerical tolerance for zero angles and identity detection.
"""
function transpile(
    c::Circuit;
    basis = [:rx, :ry, :rz, :cz],
    fuse::Bool = true,
    cancel::Bool = true,
    atol::Real = 1e-12,
)::Circuit
    atol_f = Float64(atol)
    (isfinite(atol_f) && atol_f >= 0.0) || throw(ArgumentError("atol must be finite and non-negative, got $atol"))
    basis_set = _validate_basis(basis)

    unitary_ops = Instruction[]
    measure_ops = Instruction[]
    seen_measure = false
    for op in c.ops
        if op.gate isa Measure
            seen_measure = true
            push!(measure_ops, op)
        else
            seen_measure && throw(ArgumentError("only terminal measurements supported"))
            push!(unitary_ops, op)
        end
    end

    if cancel
        unitary_ops = _cancel_adjacent(unitary_ops, c.nqubits, atol_f)
    end

    unitary_ops = _decompose_ops(unitary_ops, basis_set, atol_f)

    if fuse || cancel
        for _ in 1:16
            prev_len = length(unitary_ops)
            if fuse
                unitary_ops = _fuse_single_qubit(unitary_ops, c.nqubits, basis_set, atol_f)
            end
            if cancel
                unitary_ops = _cancel_adjacent(unitary_ops, c.nqubits, atol_f)
            end
            length(unitary_ops) >= prev_len && break
        end
    end

    # Ensure no non-basis gates remain (e.g. if fuse/cancel ran).
    unitary_ops = _decompose_ops(unitary_ops, basis_set, atol_f)

    out = Circuit(c.nqubits; nclbits = c.nclbits)
    for op in unitary_ops
        push!(out.ops, op)
    end
    for op in measure_ops
        push!(out.ops, op)
    end
    return out
end
