export from_qasm3, to_qasm3

const _QASM3_RESERVED = Set{String}([
    "OPENQASM", "include", "qubit", "bit", "measure", "reset", "barrier",
    "gate", "def", "defcal", "defcalgrammar", "cal", "extern",
    "const", "let", "input", "output", "if", "else", "for", "while",
    "switch", "case", "default", "break", "continue", "return", "in",
    "ctrl", "negctrl", "inv", "pow", "gphase", "delay", "stretch",
    "duration", "int", "uint", "float", "angle", "bool", "complex",
    "array", "void", "box", "pragma", "qreg", "creg", "opaque",
    "end", "true", "false", "readonly", "mutable",
    "pi", "euler", "tau", "sin", "cos", "tan", "exp", "ln", "sqrt",
    "U", "CX",
])

const _QASM3_UNSUPPORTED_STMTS = Set{String}([
    "gate", "def", "defcal", "defcalgrammar", "cal", "extern",
    "barrier", "reset", "delay", "box", "pragma",
    "if", "else", "for", "while", "switch", "case", "default",
    "break", "continue", "return", "end",
    "ctrl", "negctrl", "inv", "pow", "gphase",
    "const", "let", "input", "output",
    "int", "uint", "float", "angle", "bool", "complex", "array",
    "duration", "stretch", "readonly", "mutable",
    "qreg", "creg", "opaque",
])

function _qasm3_error(line::Int, msg::AbstractString)
    throw(ArgumentError("OpenQASM 3 parse error at line $line: $msg"))
end

function _qasm3_rethrow_msg(err::ArgumentError, fallback_line::Int)
    msg = err.msg
    prefix = "OpenQASM 2 parse error at line "
    if startswith(msg, prefix)
        rest = msg[(length(prefix) + 1):end]
        colon = findfirst(':', rest)
        if colon !== nothing
            parsed_line = tryparse(Int, rest[1:(colon - 1)])
            if parsed_line !== nothing
                _qasm3_error(parsed_line, strip(rest[(colon + 1):end]))
            end
        end
    end
    _qasm3_error(fallback_line, msg)
end

function _qasm3_call(f, line::Int)
    try
        return f()
    catch err
        if err isa ArgumentError
            _qasm3_rethrow_msg(err, line)
        end
        rethrow()
    end
end

"""
Tokenize OpenQASM 3 by splitting on standalone `=` tokens and reusing
`_qasm2_tokenize` for all other tokens, comments, numbers, and strings.
"""
function _qasm3_tokenize(text::AbstractString)::Vector{_QASM2Token}
    tokens = _QASM2Token[]
    chars = collect(text)
    n = length(chars)
    i = 1
    line = 1
    chunk_start = 1
    chunk_line = 1

    function flush_chunk(stop_idx::Int)
        if stop_idx >= chunk_start
            chunk = String(chars[chunk_start:stop_idx])
            subtoks = try
                _qasm2_tokenize(chunk)
            catch err
                if err isa ArgumentError
                    msg = err.msg
                    prefix = "OpenQASM 2 parse error at line "
                    if startswith(msg, prefix)
                        rest = msg[(length(prefix) + 1):end]
                        colon = findfirst(':', rest)
                        if colon !== nothing
                            rel_line = tryparse(Int, rest[1:(colon - 1)])
                            if rel_line !== nothing
                                _qasm3_error(chunk_line + rel_line - 1, strip(rest[(colon + 1):end]))
                            end
                        end
                    end
                    _qasm3_error(chunk_line, msg)
                end
                rethrow()
            end
            for t in subtoks
                if t.kind != :eof
                    push!(tokens, _QASM2Token(t.kind, t.text, chunk_line + t.line - 1))
                end
            end
        end
    end

    while i <= n
        c = chars[i]
        if c == '/' && i < n && chars[i + 1] == '/'
            i += 2
            while i <= n && chars[i] != '\n' && chars[i] != '\r'
                i += 1
            end
        elseif c == '/' && i < n && chars[i + 1] == '*'
            _qasm3_error(line, "block comments (/* ... */) are not supported in OpenQASM 3")
        elseif c == '"'
            start_line = line
            i += 1
            closed = false
            while i <= n
                ch = chars[i]
                if ch == '"'
                    closed = true
                    i += 1
                    break
                elseif ch == '\n' || ch == '\r'
                    _qasm3_error(start_line, "unterminated string literal")
                else
                    i += 1
                end
            end
            closed || _qasm3_error(start_line, "unterminated string literal")
        elseif c == '='
            if i < n && chars[i + 1] == '='
                i += 2
            else
                flush_chunk(i - 1)
                push!(tokens, _QASM2Token(:eq, "=", line))
                i += 1
                chunk_start = i
                chunk_line = line
            end
        elseif c == '\n'
            line += 1
            i += 1
        elseif c == '\r'
            if i < n && chars[i + 1] == '\n'
                i += 2
            else
                i += 1
            end
            line += 1
        else
            i += 1
        end
    end
    flush_chunk(n)
    push!(tokens, _QASM2Token(:eof, "", line))
    return tokens
end

function _qasm3_validate_reg_name(name::String, line::Int)
    if name in _QASM3_RESERVED
        _qasm3_error(line, "reserved keyword $(repr(name)) cannot be used as a register name")
    end
    first_c = first(name)
    if !(isascii(first_c) && (isletter(first_c) || first_c == '_'))
        _qasm3_error(line, "invalid register name $(repr(name))")
    end
end

function _qasm3_expect(p::_QASM2Parser, kind::Symbol, desc::AbstractString)
    tok = _qasm2_peek(p)
    if tok.kind != kind
        got = tok.kind == :eof ? "end of input" : repr(tok.text)
        _qasm3_error(tok.line, "expected $desc, got $got")
    end
    return _qasm2_advance(p)
end

function _qasm3_resolve_arg(
    arg,
    regs::Dict{String, Tuple{Int, Int}},
    scalars::Set{String},
    kind_label::AbstractString,
)::Vector{Int}
    entry = get(regs, arg.name, nothing)
    if entry === nothing
        _qasm3_error(arg.line, "undefined $kind_label register $(repr(arg.name))")
    end
    offset, _ = entry
    if arg.name in scalars
        arg.idx !== nothing && _qasm3_error(arg.line, "scalar $kind_label register $(repr(arg.name)) cannot be indexed")
        return [offset + 1]
    end
    return _qasm3_call(() -> _qasm2_resolve_arg(arg, regs, kind_label), arg.line)
end

function _qasm3_build_gate(name::String, has_params::Bool, params::Vector{Float64}, line::Int)
    if name == "p"
        if !has_params || length(params) != 1
            got = has_params ? length(params) : 0
            _qasm3_error(line, "gate 'p' expects 1 parameter(s), got $got")
        end
        return (U3(0.0, 0.0, params[1]), 1)
    end
    return _qasm3_call(() -> _qasm2_build_gate(name, has_params, params, line), line)
end

function _qasm3_record_measure!(
    pending_measures::Vector{Tuple{Int, Int}},
    op_order::Vector{Tuple{Symbol, Int}},
    carg,
    qarg,
    qregs::Dict{String, Tuple{Int, Int}},
    qscalars::Set{String},
    cregs::Dict{String, Tuple{Int, Int}},
    cscalars::Set{String},
    line::Int,
)
    c_is_single = (carg.idx !== nothing) || (carg.name in cscalars)
    q_is_single = (qarg.idx !== nothing) || (qarg.name in qscalars)
    cidxs = _qasm3_resolve_arg(carg, cregs, cscalars, "classical")
    qidxs = _qasm3_resolve_arg(qarg, qregs, qscalars, "quantum")
    if c_is_single != q_is_single && length(cidxs) != length(qidxs)
        _qasm3_error(line, "measure target and source dimensions do not match ($(length(cidxs)) vs $(length(qidxs)))")
    end
    if length(qidxs) != length(cidxs)
        _qasm3_error(line, "measure register sizes do not match ($(length(qidxs)) vs $(length(cidxs)))")
    end
    for (qi, ci) in zip(qidxs, cidxs)
        push!(pending_measures, (qi, ci))
        push!(op_order, (:measure, length(pending_measures)))
    end
end

"""
    from_qasm3(text::AbstractString) -> Circuit

Parse a restricted, safe subset of OpenQASM 3.0 into a `Circuit` by reusing
the OpenQASM 2 expression evaluator and gate builder (no `eval`).

Supports:
- `OPENQASM 3.0;` or `OPENQASM 3;` header and optional `include "stdgates.inc";`
- `qubit q;`, `qubit[N] q;`, `bit c;`, `bit[N] c;` declarations
- Line comments (`// ...`)
- Assignment measurements (`c[j] = measure q[i];`, `c = measure q;`,
  `bit c = measure q;`, `bit[N] c = measure q;`)
- Safe numeric parameter expressions (`+`, `-`, `*`, `/`, `^`, parentheses, `pi`,
  `sin`, `cos`, `tan`, `exp`, `ln`, `sqrt`) evaluated without `eval`
- Standard gates: `id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`,
  `rx`, `ry`, `rz`, `p`, `u3`, `u`, `U`, `u2`, `u1`, `cx`, `CX`, `cy`, `cz`,
  `swap`, `rxx`, `ryy`, `rzz`

Throws `ArgumentError` on unsupported OpenQASM 3 constructs (e.g., `gate`, `def`,
`defcal`, `if`, `for`, `while`, `switch`, `barrier`, `reset`, `delay`, `ctrl`,
`inv`, `pow`, `gphase`, `const`, `let`, `input`, `output`, `qreg`, `creg`,
`->` arrow measurements, block comments, classical assignments), malformed
syntax, out-of-bounds indices, or unsafe/non-finite expressions.
"""
function from_qasm3(text::AbstractString)::Circuit
    tokens = _qasm3_tokenize(text)
    p = _QASM2Parser(tokens, 1)

    hdr = _qasm2_peek(p)
    if hdr.kind != :ident || hdr.text != "OPENQASM"
        _qasm3_error(hdr.line, "expected 'OPENQASM 3.0;' header")
    end
    _qasm2_advance(p)
    ver = _qasm2_peek(p)
    if !((ver.kind == :real && ver.text == "3.0") || (ver.kind == :int && ver.text == "3"))
        got = ver.kind == :eof ? "end of input" : repr(ver.text)
        _qasm3_error(ver.line, "only OPENQASM 3 / 3.0 is supported, got $got")
    end
    _qasm2_advance(p)
    _qasm3_expect(p, :semi, "';'")

    qregs = Dict{String, Tuple{Int, Int}}()
    cregs = Dict{String, Tuple{Int, Int}}()
    qscalars = Set{String}()
    cscalars = Set{String}()
    next_qoffset = 0
    next_coffset = 0
    seen_include = false
    seen_ops = false

    pending_gates = Tuple{Any, Tuple}[]
    pending_measures = Tuple{Int, Int}[]
    op_order = Tuple{Symbol, Int}[]
    op_lines = Int[]

    while _qasm2_peek(p).kind != :eof
        tok = _qasm2_peek(p)
        if tok.kind != :ident
            _qasm3_error(tok.line, "expected statement, got $(repr(tok.text))")
        end
        kw = tok.text

        if kw == "OPENQASM"
            _qasm3_error(tok.line, "duplicate OPENQASM header")
        elseif kw == "include"
            _qasm2_advance(p)
            seen_include && _qasm3_error(tok.line, "duplicate include directive")
            seen_ops && _qasm3_error(tok.line, "include directive must appear before operations")
            inc = _qasm3_expect(p, :string, "include filename string")
            if inc.text != "stdgates.inc"
                _qasm3_error(inc.line, "unsupported include $(repr(inc.text)): only \"stdgates.inc\" is allowed in OpenQASM 3")
            end
            _qasm3_expect(p, :semi, "';'")
            seen_include = true
        elseif kw == "qubit" || kw == "bit"
            _qasm2_advance(p)
            is_scalar = true
            sz = 1
            if _qasm2_peek(p).kind == :lbracket
                is_scalar = false
                _qasm2_advance(p)
                sz = _qasm3_call(() -> _qasm2_parse_nnint(p, "register size"), tok.line)
                sz > 0 || _qasm3_error(tok.line, "register size must be positive")
                _qasm3_expect(p, :rbracket, "']'")
            end
            name_tok = _qasm3_expect(p, :ident, "register name")
            _qasm3_validate_reg_name(name_tok.text, name_tok.line)
            if haskey(qregs, name_tok.text) || haskey(cregs, name_tok.text)
                _qasm3_error(name_tok.line, "duplicate register name $(repr(name_tok.text))")
            end
            if kw == "qubit"
                _qasm3_expect(p, :semi, "';'")
                if next_qoffset > typemax(Int) - sz
                    _qasm3_error(name_tok.line, "total qubit count overflows Int")
                end
                qregs[name_tok.text] = (next_qoffset, sz)
                is_scalar && push!(qscalars, name_tok.text)
                next_qoffset += sz
            else
                if next_coffset > typemax(Int) - sz
                    _qasm3_error(name_tok.line, "total classical bit count overflows Int")
                end
                cregs[name_tok.text] = (next_coffset, sz)
                is_scalar && push!(cscalars, name_tok.text)
                next_coffset += sz

                if _qasm2_peek(p).kind == :eq
                    _qasm2_advance(p)
                    seen_ops = true
                    mtok = _qasm2_peek(p)
                    if mtok.kind != :ident || mtok.text != "measure"
                        _qasm3_error(mtok.line, "only 'measure' is supported on the right-hand side of bit declaration assignment")
                    end
                    _qasm2_advance(p)
                    qarg = _qasm3_call(() -> _qasm2_parse_reg_arg(p), mtok.line)
                    _qasm3_expect(p, :semi, "';'")
                    carg = (name = name_tok.text, idx = nothing, line = name_tok.line)
                    prev_len = length(op_order)
                    _qasm3_record_measure!(pending_measures, op_order, carg, qarg, qregs, qscalars, cregs, cscalars, tok.line)
                    for _ in (prev_len + 1):length(op_order)
                        push!(op_lines, tok.line)
                    end
                else
                    _qasm3_expect(p, :semi, "';'")
                end
            end
        elseif kw == "measure"
            _qasm3_error(tok.line, "standalone or arrow 'measure' is not supported in OpenQASM 3; use 'c = measure q;'")
        elseif kw in _QASM3_UNSUPPORTED_STMTS
            _qasm3_error(tok.line, "unsupported OpenQASM 3 statement $(repr(kw))")
        elseif haskey(cregs, kw)
            # Classical bit assignment measurement: c[j] = measure q[i]; or c = measure q;
            seen_ops = true
            carg = _qasm3_call(() -> _qasm2_parse_reg_arg(p), tok.line)
            eq_tok = _qasm2_peek(p)
            if eq_tok.kind != :eq
                _qasm3_error(eq_tok.line, "classical register $(repr(kw)) can only be used as target of '= measure ...;'")
            end
            _qasm2_advance(p)
            mtok = _qasm2_peek(p)
            if mtok.kind != :ident || mtok.text != "measure"
                _qasm3_error(mtok.line, "only 'measure' is supported on the right-hand side of classical assignment")
            end
            _qasm2_advance(p)
            qarg = _qasm3_call(() -> _qasm2_parse_reg_arg(p), mtok.line)
            _qasm3_expect(p, :semi, "';'")
            prev_len = length(op_order)
            _qasm3_record_measure!(pending_measures, op_order, carg, qarg, qregs, qscalars, cregs, cscalars, tok.line)
            for _ in (prev_len + 1):length(op_order)
                push!(op_lines, tok.line)
            end
        else
            _qasm2_advance(p)
            if _qasm2_peek(p).kind == :eq || _qasm2_peek(p).kind == :lbracket
                _qasm3_error(tok.line, "undefined classical register $(repr(kw)) in assignment")
            end
            seen_ops = true
            has_params = _qasm2_peek(p).kind == :lparen
            params = has_params ? _qasm3_call(() -> _qasm2_parse_params(p), tok.line) : Float64[]
            gate, arity = _qasm3_build_gate(kw, has_params, params, tok.line)

            args = NamedTuple{(:name, :idx, :line), Tuple{String, Union{Nothing, Int}, Int}}[
                _qasm3_call(() -> _qasm2_parse_reg_arg(p), tok.line),
            ]
            while _qasm2_peek(p).kind == :comma
                _qasm2_advance(p)
                push!(args, _qasm3_call(() -> _qasm2_parse_reg_arg(p), tok.line))
            end
            _qasm3_expect(p, :semi, "';'")

            if length(args) != arity
                _qasm3_error(tok.line, "gate '$kw' expects $arity qubit argument(s), got $(length(args))")
            end

            if arity == 1
                qidxs = _qasm3_resolve_arg(args[1], qregs, qscalars, "quantum")
                for qi in qidxs
                    push!(pending_gates, (gate, (qi,)))
                    push!(op_order, (:gate, length(pending_gates)))
                    push!(op_lines, tok.line)
                end
            else
                a1_single = (args[1].idx !== nothing) || (args[1].name in qscalars)
                a2_single = (args[2].idx !== nothing) || (args[2].name in qscalars)
                q1s = _qasm3_resolve_arg(args[1], qregs, qscalars, "quantum")
                q2s = _qasm3_resolve_arg(args[2], qregs, qscalars, "quantum")
                if a1_single != a2_single && length(q1s) != length(q2s)
                    _qasm3_error(tok.line, "two-qubit gate '$kw' operand dimensions do not match ($(length(q1s)) vs $(length(q2s)))")
                end
                if length(q1s) != length(q2s)
                    _qasm3_error(tok.line, "two-qubit gate '$kw' register sizes do not match ($(length(q1s)) vs $(length(q2s)))")
                end
                for (q1, q2) in zip(q1s, q2s)
                    q1 == q2 && _qasm3_error(tok.line, "two-qubit gate '$kw' operands must be distinct qubits")
                    push!(pending_gates, (gate, (q1, q2)))
                    push!(op_order, (:gate, length(pending_gates)))
                    push!(op_lines, tok.line)
                end
            end
        end
    end

    c = Circuit(next_qoffset; nclbits = next_coffset)
    for (k, (kind, idx)) in enumerate(op_order)
        if kind == :gate
            gate, qs = pending_gates[idx]
            try
                add!(c, gate, qs...)
            catch err
                if err isa ArgumentError
                    _qasm3_error(op_lines[k], err.msg)
                end
                rethrow()
            end
        else
            qi, ci = pending_measures[idx]
            measure!(c, qi, ci)
        end
    end
    return c
end

"""
    to_qasm3(circuit) -> String

Serialize a `Circuit` into OpenQASM 3.0 using `stdgates.inc` declarations
(`qubit[n]`, `bit[n]`) and bit-assignment measurements (`c[j] = measure q[i];`).

Non-core `stdgates.inc` gates:
- `U3(theta, phi, lambda)` is emitted as `U(theta, phi, lambda)`
- `RXX(theta)` is decomposed as `h a; h b; cx a, b; rz(theta) b; cx a, b; h a; h b;` (exact equality)
- `RYY(theta)` is decomposed as `rx(pi/2) a; rx(pi/2) b; cx a, b; rz(theta) b; cx a, b; rx(-pi/2) a; rx(-pi/2) b;` (exact equality)
- `RZZ(theta)` is decomposed as `cx a, b; rz(theta) b; cx a, b;` (exact equality)

Throws `ArgumentError` on unsupported gates, invalid indices, or non-finite parameters.
"""
function to_qasm3(circuit)::String
    nq = circuit.nqubits
    nc = circuit.nclbits
    nq >= 0 || throw(ArgumentError("circuit.nqubits must be non-negative, got $nq"))
    nc >= 0 || throw(ArgumentError("circuit.nclbits must be non-negative, got $nc"))

    lines = String["OPENQASM 3.0;", "include \"stdgates.inc\";"]
    if nq > 0
        push!(lines, "qubit[$nq] q;")
    end
    if nc > 0
        push!(lines, "bit[$nc] c;")
    end

    for op in circuit.ops
        g = op.gate
        qs = op.qubits
        cb = op.clbit

        if g isa Measure
            q0 = _qasm2_check_qubits_1(qs, nq, "measure")
            (1 <= cb <= nc) || throw(ArgumentError("classical bit index $cb out of bounds for circuit with $nc clbits"))
            push!(lines, "c[$(cb - 1)] = measure q[$q0];")
            continue
        end

        cb == 0 || throw(ArgumentError("non-measurement gate $(typeof(g)) must have clbit == 0, got $cb"))

        if g isa Id
            q0 = _qasm2_check_qubits_1(qs, nq, "id")
            push!(lines, "id q[$q0];")
        elseif g isa X
            q0 = _qasm2_check_qubits_1(qs, nq, "x")
            push!(lines, "x q[$q0];")
        elseif g isa Y
            q0 = _qasm2_check_qubits_1(qs, nq, "y")
            push!(lines, "y q[$q0];")
        elseif g isa Z
            q0 = _qasm2_check_qubits_1(qs, nq, "z")
            push!(lines, "z q[$q0];")
        elseif g isa H
            q0 = _qasm2_check_qubits_1(qs, nq, "h")
            push!(lines, "h q[$q0];")
        elseif g isa S
            q0 = _qasm2_check_qubits_1(qs, nq, "s")
            push!(lines, "s q[$q0];")
        elseif g isa Sdg
            q0 = _qasm2_check_qubits_1(qs, nq, "sdg")
            push!(lines, "sdg q[$q0];")
        elseif g isa T
            q0 = _qasm2_check_qubits_1(qs, nq, "t")
            push!(lines, "t q[$q0];")
        elseif g isa Tdg
            q0 = _qasm2_check_qubits_1(qs, nq, "tdg")
            push!(lines, "tdg q[$q0];")
        elseif g isa SX
            q0 = _qasm2_check_qubits_1(qs, nq, "sx")
            push!(lines, "sx q[$q0];")
        elseif g isa RX
            q0 = _qasm2_check_qubits_1(qs, nq, "rx")
            push!(lines, "rx($(_qasm2_fmt_angle(g.theta))) q[$q0];")
        elseif g isa RY
            q0 = _qasm2_check_qubits_1(qs, nq, "ry")
            push!(lines, "ry($(_qasm2_fmt_angle(g.theta))) q[$q0];")
        elseif g isa RZ
            q0 = _qasm2_check_qubits_1(qs, nq, "rz")
            push!(lines, "rz($(_qasm2_fmt_angle(g.theta))) q[$q0];")
        elseif g isa U3
            q0 = _qasm2_check_qubits_1(qs, nq, "U")
            theta = _qasm2_fmt_angle(g.theta)
            phi = _qasm2_fmt_angle(g.phi)
            lambda = _qasm2_fmt_angle(g.lambda)
            push!(lines, "U($theta, $phi, $lambda) q[$q0];")
        elseif g isa CX
            q0, q1 = _qasm2_check_qubits_2(qs, nq, "cx")
            push!(lines, "cx q[$q0], q[$q1];")
        elseif g isa CY
            q0, q1 = _qasm2_check_qubits_2(qs, nq, "cy")
            push!(lines, "cy q[$q0], q[$q1];")
        elseif g isa CZ
            q0, q1 = _qasm2_check_qubits_2(qs, nq, "cz")
            push!(lines, "cz q[$q0], q[$q1];")
        elseif g isa SWAP
            q0, q1 = _qasm2_check_qubits_2(qs, nq, "swap")
            push!(lines, "swap q[$q0], q[$q1];")
        elseif g isa RXX
            q0, q1 = _qasm2_check_qubits_2(qs, nq, "rxx")
            theta = _qasm2_fmt_angle(g.theta)
            push!(lines, "h q[$q0];", "h q[$q1];")
            push!(lines, "cx q[$q0], q[$q1];")
            push!(lines, "rz($theta) q[$q1];")
            push!(lines, "cx q[$q0], q[$q1];")
            push!(lines, "h q[$q0];", "h q[$q1];")
        elseif g isa RYY
            q0, q1 = _qasm2_check_qubits_2(qs, nq, "ryy")
            theta = _qasm2_fmt_angle(g.theta)
            hp = _qasm2_fmt_angle(Float64(pi) / 2.0)
            mhp = _qasm2_fmt_angle(-Float64(pi) / 2.0)
            push!(lines, "rx($hp) q[$q0];", "rx($hp) q[$q1];")
            push!(lines, "cx q[$q0], q[$q1];")
            push!(lines, "rz($theta) q[$q1];")
            push!(lines, "cx q[$q0], q[$q1];")
            push!(lines, "rx($mhp) q[$q0];", "rx($mhp) q[$q1];")
        elseif g isa RZZ
            q0, q1 = _qasm2_check_qubits_2(qs, nq, "rzz")
            theta = _qasm2_fmt_angle(g.theta)
            push!(lines, "cx q[$q0], q[$q1];")
            push!(lines, "rz($theta) q[$q1];")
            push!(lines, "cx q[$q0], q[$q1];")
        else
            throw(ArgumentError("unsupported gate for OpenQASM 3 export: $(typeof(g))"))
        end
    end

    return join(lines, "\n") * "\n"
end
