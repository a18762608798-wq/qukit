export from_qasm2, to_qasm2

const _QASM2_MAX_EXPR_DEPTH = 64

const _QASM2_RESERVED = Set{String}([
    "OPENQASM", "include", "qreg", "creg", "gate", "opaque",
    "barrier", "reset", "measure", "if",
    "pi", "sin", "cos", "tan", "exp", "ln", "sqrt",
    "U", "CX",
])

const _QASM2_UNSUPPORTED_STMTS = Set{String}([
    "gate", "opaque", "barrier", "reset", "if",
])

struct _QASM2Token
    kind::Symbol
    text::String
    line::Int
end

mutable struct _QASM2Parser
    tokens::Vector{_QASM2Token}
    pos::Int
end

function _qasm2_error(line::Int, msg::AbstractString)
    throw(ArgumentError("OpenQASM 2 parse error at line $line: $msg"))
end

function _qasm2_is_ident_start(c::Char)
    return isascii(c) && (isletter(c) || c == '_')
end

function _qasm2_is_ident_char(c::Char)
    return isascii(c) && (isletter(c) || isdigit(c) || c == '_')
end

function _qasm2_tokenize(text::AbstractString)::Vector{_QASM2Token}
    tokens = _QASM2Token[]
    chars = collect(text)
    n = length(chars)
    i = 1
    line = 1

    while i <= n
        c = chars[i]

        if c == ' ' || c == '\t' || c == '\f' || c == '\v'
            i += 1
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
        elseif c == '/' && i < n && chars[i + 1] == '/'
            i += 2
            while i <= n && chars[i] != '\n' && chars[i] != '\r'
                i += 1
            end
        elseif c == '/' && i < n && chars[i + 1] == '*'
            _qasm2_error(line, "block comments (/* ... */) are not supported in OpenQASM 2")
        elseif c == '-' && i < n && chars[i + 1] == '>'
            push!(tokens, _QASM2Token(:arrow, "->", line))
            i += 2
        elseif c == '=' && i < n && chars[i + 1] == '='
            push!(tokens, _QASM2Token(:eqeq, "==", line))
            i += 2
        elseif c == '"'
            start_line = line
            i += 1
            buf = IOBuffer()
            closed = false
            while i <= n
                ch = chars[i]
                if ch == '"'
                    closed = true
                    i += 1
                    break
                elseif ch == '\n' || ch == '\r'
                    _qasm2_error(start_line, "unterminated string literal")
                else
                    write(buf, ch)
                    i += 1
                end
            end
            closed || _qasm2_error(start_line, "unterminated string literal")
            push!(tokens, _QASM2Token(:string, String(take!(buf)), start_line))
        elseif _qasm2_is_ident_start(c)
            start = i
            i += 1
            while i <= n && _qasm2_is_ident_char(chars[i])
                i += 1
            end
            push!(tokens, _QASM2Token(:ident, String(chars[start:(i - 1)]), line))
        elseif (isascii(c) && isdigit(c)) || (c == '.' && i < n && isascii(chars[i + 1]) && isdigit(chars[i + 1]))
            start = i
            has_dot = false
            has_exp = false
            while i <= n && isascii(chars[i]) && isdigit(chars[i])
                i += 1
            end
            if i <= n && chars[i] == '.'
                has_dot = true
                i += 1
                while i <= n && isascii(chars[i]) && isdigit(chars[i])
                    i += 1
                end
            end
            if i <= n && (chars[i] == 'e' || chars[i] == 'E')
                has_exp = true
                i += 1
                if i <= n && (chars[i] == '+' || chars[i] == '-')
                    i += 1
                end
                exp_start = i
                while i <= n && isascii(chars[i]) && isdigit(chars[i])
                    i += 1
                end
                if i == exp_start
                    _qasm2_error(line, "malformed numeric exponent")
                end
            end
            if i <= n && (chars[i] == '.' || _qasm2_is_ident_start(chars[i]))
                _qasm2_error(line, "malformed numeric literal")
            end
            kind = (has_dot || has_exp) ? :real : :int
            push!(tokens, _QASM2Token(kind, String(chars[start:(i - 1)]), line))
        elseif c == ';'
            push!(tokens, _QASM2Token(:semi, ";", line))
            i += 1
        elseif c == ','
            push!(tokens, _QASM2Token(:comma, ",", line))
            i += 1
        elseif c == '('
            push!(tokens, _QASM2Token(:lparen, "(", line))
            i += 1
        elseif c == ')'
            push!(tokens, _QASM2Token(:rparen, ")", line))
            i += 1
        elseif c == '['
            push!(tokens, _QASM2Token(:lbracket, "[", line))
            i += 1
        elseif c == ']'
            push!(tokens, _QASM2Token(:rbracket, "]", line))
            i += 1
        elseif c == '+'
            push!(tokens, _QASM2Token(:plus, "+", line))
            i += 1
        elseif c == '-'
            push!(tokens, _QASM2Token(:minus, "-", line))
            i += 1
        elseif c == '*'
            push!(tokens, _QASM2Token(:star, "*", line))
            i += 1
        elseif c == '/'
            push!(tokens, _QASM2Token(:slash, "/", line))
            i += 1
        elseif c == '^'
            push!(tokens, _QASM2Token(:caret, "^", line))
            i += 1
        else
            _qasm2_error(line, "unexpected character $(repr(c))")
        end
    end

    last_line = line
    push!(tokens, _QASM2Token(:eof, "", last_line))
    return tokens
end

_qasm2_peek(p::_QASM2Parser) = p.tokens[p.pos]

function _qasm2_advance(p::_QASM2Parser)
    tok = p.tokens[p.pos]
    if tok.kind != :eof
        p.pos += 1
    end
    return tok
end

function _qasm2_expect(p::_QASM2Parser, kind::Symbol, desc::AbstractString)
    tok = _qasm2_peek(p)
    if tok.kind != kind
        got = tok.kind == :eof ? "end of input" : repr(tok.text)
        _qasm2_error(tok.line, "expected $desc, got $got")
    end
    return _qasm2_advance(p)
end

function _qasm2_check_finite(val::Float64, line::Int, ctx::AbstractString)
    isfinite(val) || _qasm2_error(line, "non-finite value in expression ($ctx)")
    return val
end

function _qasm2_parse_expr(p::_QASM2Parser, depth::Int)::Float64
    if depth > _QASM2_MAX_EXPR_DEPTH
        _qasm2_error(_qasm2_peek(p).line, "expression nesting exceeds maximum depth $_QASM2_MAX_EXPR_DEPTH")
    end
    val = _qasm2_parse_term(p, depth)
    while true
        tok = _qasm2_peek(p)
        if tok.kind == :plus
            _qasm2_advance(p)
            rhs = _qasm2_parse_term(p, depth)
            val = _qasm2_check_finite(val + rhs, tok.line, "addition")
        elseif tok.kind == :minus
            _qasm2_advance(p)
            rhs = _qasm2_parse_term(p, depth)
            val = _qasm2_check_finite(val - rhs, tok.line, "subtraction")
        else
            break
        end
    end
    return val
end

function _qasm2_parse_term(p::_QASM2Parser, depth::Int)::Float64
    val = _qasm2_parse_unary(p, depth)
    while true
        tok = _qasm2_peek(p)
        if tok.kind == :star
            _qasm2_advance(p)
            rhs = _qasm2_parse_unary(p, depth)
            val = _qasm2_check_finite(val * rhs, tok.line, "multiplication")
        elseif tok.kind == :slash
            _qasm2_advance(p)
            rhs = _qasm2_parse_unary(p, depth)
            rhs == 0.0 && _qasm2_error(tok.line, "division by zero")
            val = _qasm2_check_finite(val / rhs, tok.line, "division")
        else
            break
        end
    end
    return val
end

function _qasm2_parse_unary(p::_QASM2Parser, depth::Int)::Float64
    if depth > _QASM2_MAX_EXPR_DEPTH
        _qasm2_error(_qasm2_peek(p).line, "expression nesting exceeds maximum depth $_QASM2_MAX_EXPR_DEPTH")
    end
    tok = _qasm2_peek(p)
    if tok.kind == :minus
        _qasm2_advance(p)
        return _qasm2_check_finite(-_qasm2_parse_unary(p, depth + 1), tok.line, "negation")
    elseif tok.kind == :plus
        _qasm2_advance(p)
        return _qasm2_parse_unary(p, depth + 1)
    else
        return _qasm2_parse_power(p, depth)
    end
end

function _qasm2_parse_power(p::_QASM2Parser, depth::Int)::Float64
    base = _qasm2_parse_primary(p, depth)
    tok = _qasm2_peek(p)
    if tok.kind == :caret
        _qasm2_advance(p)
        exponent = _qasm2_parse_unary(p, depth + 1)
        if base == 0.0 && exponent < 0.0
            _qasm2_error(tok.line, "zero raised to a negative power")
        end
        if base < 0.0 && !isinteger(exponent)
            _qasm2_error(tok.line, "negative base raised to a non-integer power")
        end
        val = try
            base ^ exponent
        catch err
            _qasm2_error(tok.line, "invalid power expression: $(err)")
        end
        return _qasm2_check_finite(Float64(val), tok.line, "exponentiation")
    end
    return base
end

function _qasm2_parse_primary(p::_QASM2Parser, depth::Int)::Float64
    if depth > _QASM2_MAX_EXPR_DEPTH
        _qasm2_error(_qasm2_peek(p).line, "expression nesting exceeds maximum depth $_QASM2_MAX_EXPR_DEPTH")
    end
    tok = _qasm2_peek(p)
    if tok.kind == :int || tok.kind == :real
        _qasm2_advance(p)
        val = tryparse(Float64, tok.text)
        val === nothing && _qasm2_error(tok.line, "invalid numeric literal $(repr(tok.text))")
        return _qasm2_check_finite(val, tok.line, tok.text)
    elseif tok.kind == :lparen
        _qasm2_advance(p)
        val = _qasm2_parse_expr(p, depth + 1)
        _qasm2_expect(p, :rparen, "')'")
        return val
    elseif tok.kind == :ident
        _qasm2_advance(p)
        name = tok.text
        if name == "pi"
            if _qasm2_peek(p).kind == :lparen
                _qasm2_error(tok.line, "'pi' is a constant, not a function")
            end
            return Float64(pi)
        end
        if _qasm2_peek(p).kind != :lparen
            _qasm2_error(tok.line, "unsupported identifier $(repr(name)) in parameter expression")
        end
        _qasm2_advance(p) # consume '('
        if _qasm2_peek(p).kind == :rparen
            _qasm2_error(tok.line, "function '$name' requires exactly 1 argument")
        end
        arg = _qasm2_parse_expr(p, depth + 1)
        if _qasm2_peek(p).kind == :comma
            _qasm2_error(_qasm2_peek(p).line, "function '$name' requires exactly 1 argument")
        end
        _qasm2_expect(p, :rparen, "')'")
        val = if name == "sin"
            sin(arg)
        elseif name == "cos"
            cos(arg)
        elseif name == "tan"
            tan(arg)
        elseif name == "exp"
            exp(arg)
        elseif name == "ln"
            arg > 0.0 || _qasm2_error(tok.line, "ln argument must be positive")
            log(arg)
        elseif name == "sqrt"
            arg >= 0.0 || _qasm2_error(tok.line, "sqrt argument must be non-negative")
            sqrt(arg)
        else
            _qasm2_error(tok.line, "unsupported function $(repr(name)) in parameter expression")
        end
        return _qasm2_check_finite(val, tok.line, name)
    else
        got = tok.kind == :eof ? "end of input" : repr(tok.text)
        _qasm2_error(tok.line, "expected parameter expression, got $got")
    end
end

function _qasm2_parse_params(p::_QASM2Parser)::Vector{Float64}
    params = Float64[]
    _qasm2_expect(p, :lparen, "'('")
    if _qasm2_peek(p).kind == :rparen
        _qasm2_error(_qasm2_peek(p).line, "empty parameter list is not allowed")
    end
    push!(params, _qasm2_parse_expr(p, 0))
    while _qasm2_peek(p).kind == :comma
        _qasm2_advance(p)
        push!(params, _qasm2_parse_expr(p, 0))
    end
    _qasm2_expect(p, :rparen, "')'")
    return params
end

function _qasm2_parse_nnint(p::_QASM2Parser, desc::AbstractString)::Int
    tok = _qasm2_expect(p, :int, desc)
    val = tryparse(Int, tok.text)
    (val === nothing || val < 0) && _qasm2_error(tok.line, "invalid integer $desc: $(repr(tok.text))")
    return val
end

function _qasm2_validate_reg_name(name::String, line::Int)
    if name in _QASM2_RESERVED
        _qasm2_error(line, "reserved keyword $(repr(name)) cannot be used as a register name")
    end
    first_c = first(name)
    if !(isascii(first_c) && islowercase(first_c))
        _qasm2_error(line, "invalid register name $(repr(name)): OpenQASM 2 identifiers must start with a lowercase letter")
    end
end

function _qasm2_parse_reg_arg(p::_QASM2Parser)
    tok = _qasm2_expect(p, :ident, "register name")
    name = tok.text
    idx = nothing
    if _qasm2_peek(p).kind == :lbracket
        _qasm2_advance(p)
        idx = _qasm2_parse_nnint(p, "register index")
        _qasm2_expect(p, :rbracket, "']'")
    end
    return (name = name, idx = idx, line = tok.line)
end

function _qasm2_resolve_arg(
    arg,
    regs::Dict{String, Tuple{Int, Int}},
    kind_label::AbstractString,
)::Vector{Int}
    entry = get(regs, arg.name, nothing)
    if entry === nothing
        _qasm2_error(arg.line, "undefined $kind_label register $(repr(arg.name))")
    end
    offset, size = entry
    if arg.idx === nothing
        return collect((offset + 1):(offset + size))
    end
    if arg.idx < 0 || arg.idx >= size
        _qasm2_error(arg.line, "$kind_label register index $(arg.name)[$(arg.idx)] out of bounds (size $size)")
    end
    return [offset + arg.idx + 1]
end

function _qasm2_build_gate(name::String, has_params::Bool, params::Vector{Float64}, line::Int)
    function require_nparams(expected::Int)
        if expected == 0
            has_params && _qasm2_error(line, "gate '$name' does not accept parameters")
        else
            if !has_params || length(params) != expected
                got = has_params ? length(params) : 0
                _qasm2_error(line, "gate '$name' expects $expected parameter(s), got $got")
            end
        end
    end

    if name == "id"
        require_nparams(0)
        return (Id(), 1)
    elseif name == "x"
        require_nparams(0)
        return (X(), 1)
    elseif name == "y"
        require_nparams(0)
        return (Y(), 1)
    elseif name == "z"
        require_nparams(0)
        return (Z(), 1)
    elseif name == "h"
        require_nparams(0)
        return (H(), 1)
    elseif name == "s"
        require_nparams(0)
        return (S(), 1)
    elseif name == "sdg"
        require_nparams(0)
        return (Sdg(), 1)
    elseif name == "t"
        require_nparams(0)
        return (T(), 1)
    elseif name == "tdg"
        require_nparams(0)
        return (Tdg(), 1)
    elseif name == "sx"
        require_nparams(0)
        return (SX(), 1)
    elseif name == "rx"
        require_nparams(1)
        return (RX(params[1]), 1)
    elseif name == "ry"
        require_nparams(1)
        return (RY(params[1]), 1)
    elseif name == "rz"
        require_nparams(1)
        return (RZ(params[1]), 1)
    elseif name == "u3" || name == "u" || name == "U"
        require_nparams(3)
        return (U3(params[1], params[2], params[3]), 1)
    elseif name == "u2"
        require_nparams(2)
        return (U3(Float64(pi) / 2, params[1], params[2]), 1)
    elseif name == "u1"
        require_nparams(1)
        return (U3(0.0, 0.0, params[1]), 1)
    elseif name == "cx" || name == "CX"
        require_nparams(0)
        return (CX(), 2)
    elseif name == "cy"
        require_nparams(0)
        return (CY(), 2)
    elseif name == "cz"
        require_nparams(0)
        return (CZ(), 2)
    elseif name == "swap"
        require_nparams(0)
        return (SWAP(), 2)
    elseif name == "rxx"
        require_nparams(1)
        return (RXX(params[1]), 2)
    elseif name == "ryy"
        require_nparams(1)
        return (RYY(params[1]), 2)
    elseif name == "rzz"
        require_nparams(1)
        return (RZZ(params[1]), 2)
    else
        _qasm2_error(line, "unsupported gate $(repr(name))")
    end
end

"""
    from_qasm2(text::AbstractString) -> Circuit

Parse a safe subset of OpenQASM 2.0 into a `Circuit`.

Supports:
- `OPENQASM 2.0;` header and optional `include "qelib1.inc";`
- `qreg` and `creg` declarations (single or multiple registers)
- Line comments (`// ...`)
- Measurements (`measure q[i] -> c[j];` and whole-register `measure q -> c;`)
- Safe numeric parameter expressions (`+`, `-`, `*`, `/`, `^`, parentheses, `pi`,
  `sin`, `cos`, `tan`, `exp`, `ln`, `sqrt`) evaluated without `eval`
- Standard gates: `id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`,
  `rx`, `ry`, `rz`, `u3` (and `u`, `U`, `u2`, `u1`), `cx` (and `CX`), `cy`,
  `cz`, `swap`, `rxx`, `ryy`, `rzz`

Throws `ArgumentError` on unsupported statements, gates, includes, malformed
syntax, out-of-bounds indices, or unsafe/non-finite expressions.
"""
function from_qasm2(text::AbstractString)
    tokens = _qasm2_tokenize(text)
    p = _QASM2Parser(tokens, 1)

    hdr = _qasm2_peek(p)
    if hdr.kind != :ident || hdr.text != "OPENQASM"
        _qasm2_error(hdr.line, "expected 'OPENQASM 2.0;' header")
    end
    _qasm2_advance(p)
    ver = _qasm2_peek(p)
    if ver.kind != :real || ver.text != "2.0"
        got = ver.kind == :eof ? "end of input" : repr(ver.text)
        _qasm2_error(ver.line, "only OPENQASM 2.0 is supported, got $got")
    end
    _qasm2_advance(p)
    _qasm2_expect(p, :semi, "';'")

    qregs = Dict{String, Tuple{Int, Int}}()
    cregs = Dict{String, Tuple{Int, Int}}()
    next_qoffset = 0
    next_coffset = 0
    seen_include = false
    seen_ops = false

    # Store intermediate operations so multiple/interleaved register declarations
    # still determine the final Circuit size cleanly.
    pending_gates = Tuple{Any, Tuple}[]
    pending_measures = Tuple{Int, Int}[]
    op_order = Tuple{Symbol, Int}[]

    while _qasm2_peek(p).kind != :eof
        tok = _qasm2_peek(p)
        if tok.kind != :ident
            _qasm2_error(tok.line, "expected statement, got $(repr(tok.text))")
        end
        kw = tok.text

        if kw == "OPENQASM"
            _qasm2_error(tok.line, "duplicate OPENQASM header")
        elseif kw == "include"
            _qasm2_advance(p)
            seen_include && _qasm2_error(tok.line, "duplicate include directive")
            seen_ops && _qasm2_error(tok.line, "include directive must appear before operations")
            inc = _qasm2_expect(p, :string, "include filename string")
            if inc.text != "qelib1.inc"
                _qasm2_error(inc.line, "unsupported include $(repr(inc.text)): only \"qelib1.inc\" is allowed")
            end
            _qasm2_expect(p, :semi, "';'")
            seen_include = true
        elseif kw == "qreg" || kw == "creg"
            _qasm2_advance(p)
            name_tok = _qasm2_expect(p, :ident, "register name")
            _qasm2_validate_reg_name(name_tok.text, name_tok.line)
            if haskey(qregs, name_tok.text) || haskey(cregs, name_tok.text)
                _qasm2_error(name_tok.line, "duplicate register name $(repr(name_tok.text))")
            end
            _qasm2_expect(p, :lbracket, "'['")
            sz = _qasm2_parse_nnint(p, "register size")
            sz > 0 || _qasm2_error(name_tok.line, "register size must be positive")
            _qasm2_expect(p, :rbracket, "']'")
            _qasm2_expect(p, :semi, "';'")
            if kw == "qreg"
                if next_qoffset > typemax(Int) - sz
                    _qasm2_error(name_tok.line, "total qubit count overflows Int")
                end
                qregs[name_tok.text] = (next_qoffset, sz)
                next_qoffset += sz
            else
                if next_coffset > typemax(Int) - sz
                    _qasm2_error(name_tok.line, "total classical bit count overflows Int")
                end
                cregs[name_tok.text] = (next_coffset, sz)
                next_coffset += sz
            end
        elseif kw == "measure"
            _qasm2_advance(p)
            seen_ops = true
            qarg = _qasm2_parse_reg_arg(p)
            _qasm2_expect(p, :arrow, "'->'")
            carg = _qasm2_parse_reg_arg(p)
            _qasm2_expect(p, :semi, "';'")

            if (qarg.idx === nothing) != (carg.idx === nothing)
                _qasm2_error(tok.line, "measure must either index both registers or neither")
            end
            qidxs = _qasm2_resolve_arg(qarg, qregs, "quantum")
            cidxs = _qasm2_resolve_arg(carg, cregs, "classical")
            if length(qidxs) != length(cidxs)
                _qasm2_error(tok.line, "measure register sizes do not match ($(length(qidxs)) vs $(length(cidxs)))")
            end
            for (qi, ci) in zip(qidxs, cidxs)
                push!(pending_measures, (qi, ci))
                push!(op_order, (:measure, length(pending_measures)))
            end
        elseif kw in _QASM2_UNSUPPORTED_STMTS
            _qasm2_error(tok.line, "unsupported OpenQASM 2 statement $(repr(kw))")
        else
            _qasm2_advance(p)
            seen_ops = true
            has_params = _qasm2_peek(p).kind == :lparen
            params = has_params ? _qasm2_parse_params(p) : Float64[]
            gate, arity = _qasm2_build_gate(kw, has_params, params, tok.line)

            args = [_qasm2_parse_reg_arg(p)]
            while _qasm2_peek(p).kind == :comma
                _qasm2_advance(p)
                push!(args, _qasm2_parse_reg_arg(p))
            end
            _qasm2_expect(p, :semi, "';'")

            if length(args) != arity
                _qasm2_error(tok.line, "gate '$kw' expects $arity qubit argument(s), got $(length(args))")
            end

            if arity == 1
                qidxs = _qasm2_resolve_arg(args[1], qregs, "quantum")
                for qi in qidxs
                    push!(pending_gates, (gate, (qi,)))
                    push!(op_order, (:gate, length(pending_gates)))
                end
            else
                if (args[1].idx === nothing) != (args[2].idx === nothing)
                    _qasm2_error(tok.line, "two-qubit gate '$kw' must either index both arguments or neither")
                end
                q1s = _qasm2_resolve_arg(args[1], qregs, "quantum")
                q2s = _qasm2_resolve_arg(args[2], qregs, "quantum")
                if length(q1s) != length(q2s)
                    _qasm2_error(tok.line, "two-qubit gate '$kw' register sizes do not match ($(length(q1s)) vs $(length(q2s)))")
                end
                for (q1, q2) in zip(q1s, q2s)
                    q1 == q2 && _qasm2_error(tok.line, "two-qubit gate '$kw' operands must be distinct qubits")
                    push!(pending_gates, (gate, (q1, q2)))
                    push!(op_order, (:gate, length(pending_gates)))
                end
            end
        end
    end

    c = Circuit(next_qoffset; nclbits = next_coffset)
    for (kind, idx) in op_order
        if kind == :gate
            gate, qs = pending_gates[idx]
            add!(c, gate, qs...)
        else
            qi, ci = pending_measures[idx]
            measure!(c, qi, ci)
        end
    end
    return c
end

function _qasm2_fmt_angle(val)::String
    x = try
        Float64(val)
    catch
        throw(ArgumentError("OpenQASM 2 angle parameter must be a real number, got $(typeof(val))"))
    end
    isfinite(x) || throw(ArgumentError("OpenQASM 2 angle parameter must be finite, got $val"))
    return string(x == 0.0 ? 0.0 : x)
end

function _qasm2_check_qubit(q::Integer, nqubits::Integer)
    (1 <= q <= nqubits) || throw(ArgumentError("qubit index $q out of bounds for circuit with $nqubits qubits"))
    return Int(q) - 1
end

function _qasm2_check_qubits_1(qs::Tuple, nqubits::Integer, name::AbstractString)
    length(qs) == 1 || throw(ArgumentError("gate '$name' expects 1 qubit, got $(length(qs))"))
    return _qasm2_check_qubit(qs[1], nqubits)
end

function _qasm2_check_qubits_2(qs::Tuple, nqubits::Integer, name::AbstractString)
    length(qs) == 2 || throw(ArgumentError("gate '$name' expects 2 qubits, got $(length(qs))"))
    q1 = _qasm2_check_qubit(qs[1], nqubits)
    q2 = _qasm2_check_qubit(qs[2], nqubits)
    q1 != q2 || throw(ArgumentError("two-qubit gate '$name' operands must be distinct qubits"))
    return (q1, q2)
end

"""
    to_qasm2(circuit) -> String

Serialize a `Circuit` into OpenQASM 2.0 compatible with `qelib1.inc` and Qiskit's
`qiskit.qasm2.loads`.

Non-core gates are decomposed into standard `qelib1.inc` primitives:
- `SWAP()` is emitted as three controlled X gates
- `SX()` is emitted as `sdg; h; sdg;` (equal to `SX` up to global phase `e^(i*pi/4)`)
- `RXX(theta)` is emitted as `h a; h b; cx a, b; rz(theta) b; cx a, b; h a; h b;` (exact equality)
- `RYY(theta)` is emitted as `rx(pi/2) a; rx(pi/2) b; cx a, b; rz(theta) b; cx a, b; rx(-pi/2) a; rx(-pi/2) b;` (exact equality)
- `RZZ(theta)` is emitted as `cx a, b; rz(theta) b; cx a, b;` (exact equality)

Throws `ArgumentError` on unsupported gates, invalid qubit/classical-bit indices,
or non-finite parameters.
"""
function to_qasm2(circuit)::String
    nq = circuit.nqubits
    nc = circuit.nclbits
    nq >= 0 || throw(ArgumentError("circuit.nqubits must be non-negative, got $nq"))
    nc >= 0 || throw(ArgumentError("circuit.nclbits must be non-negative, got $nc"))

    lines = String["OPENQASM 2.0;", "include \"qelib1.inc\";"]
    if nq > 0
        push!(lines, "qreg q[$nq];")
    end
    if nc > 0
        push!(lines, "creg c[$nc];")
    end

    for op in circuit.ops
        g = op.gate
        qs = op.qubits
        cb = op.clbit

        if g isa Measure
            q0 = _qasm2_check_qubits_1(qs, nq, "measure")
            (1 <= cb <= nc) || throw(ArgumentError("classical bit index $cb out of bounds for circuit with $nc clbits"))
            push!(lines, "measure q[$q0] -> c[$(cb - 1)];")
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
            # Core qelib1.inc decomposition: sdg; h; sdg = Rx(pi/2) = e^(-i*pi/4) * SX
            q0 = _qasm2_check_qubits_1(qs, nq, "sx")
            push!(lines, "sdg q[$q0];")
            push!(lines, "h q[$q0];")
            push!(lines, "sdg q[$q0];")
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
            q0 = _qasm2_check_qubits_1(qs, nq, "u3")
            theta = _qasm2_fmt_angle(g.theta)
            phi = _qasm2_fmt_angle(g.phi)
            lambda = _qasm2_fmt_angle(g.lambda)
            push!(lines, "u3($theta, $phi, $lambda) q[$q0];")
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
            push!(lines, "cx q[$q0], q[$q1];", "cx q[$q1], q[$q0];", "cx q[$q0], q[$q1];")
        elseif g isa RXX
            # Exact core qelib1.inc decomposition: h a; h b; cx a,b; rz(theta) b; cx a,b; h a; h b
            q0, q1 = _qasm2_check_qubits_2(qs, nq, "rxx")
            theta = _qasm2_fmt_angle(g.theta)
            push!(lines, "h q[$q0];", "h q[$q1];")
            push!(lines, "cx q[$q0], q[$q1];")
            push!(lines, "rz($theta) q[$q1];")
            push!(lines, "cx q[$q0], q[$q1];")
            push!(lines, "h q[$q0];", "h q[$q1];")
        elseif g isa RYY
            # Exact core qelib1.inc decomposition: rx(pi/2) a,b; cx a,b; rz(theta) b; cx a,b; rx(-pi/2) a,b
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
            # Exact core qelib1.inc decomposition: cx a,b; rz(theta) b; cx a,b
            q0, q1 = _qasm2_check_qubits_2(qs, nq, "rzz")
            theta = _qasm2_fmt_angle(g.theta)
            push!(lines, "cx q[$q0], q[$q1];")
            push!(lines, "rz($theta) q[$q1];")
            push!(lines, "cx q[$q0], q[$q1];")
        else
            throw(ArgumentError("unsupported gate for OpenQASM 2 export: $(typeof(g))"))
        end
    end

    return join(lines, "\n") * "\n"
end
