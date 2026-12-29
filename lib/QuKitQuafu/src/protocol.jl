const DEFAULT_BASE_URL = "https://quafu-sqc.baqis.ac.cn"

const RETRYABLE_SUBMIT_KEYWORDS = (
    "limit", "frequent", "busy", "timeout", "retry", "overload", "queue",
    "429", "502", "503", "504", "empty", "verify",
)

const DETERMINISTIC_ERROR_KEYWORDS = (
    "mismatch",
    "syntax",
    "parse error",
    "invalid qasm",
    "invalid circuit",
    "invalid qubit",
    "invalid parameter",
    "unsupported gate",
    "unsupported instruction",
    "unknown gate",
    "out of range",
    "qubit index",
    "exceeds",
    "duplicate",
)

const TERMINAL_TASK_STATUSES = Set(["Finished", "Failed", "Cancelled", "Canceled"])

const TRANSIENT_HTTP_STATUSES = Set([408, 425, 429, 500, 502, 503, 504])

const DEFAULT_EMPTY_STATUS_CHECK_EVERY = 3

const QUAFU_TIME_FORMAT = dateformat"yyyy-mm-dd-HH-MM-SS"

"""
    QuafuOptions(; ...)

Transport, retry, polling, rate-limit, and compiler options for `QuafuBackend`.
"""
Base.@kwdef struct QuafuOptions
    compiler::Union{String,Nothing} = "qiskit"
    compile::Bool = true
    correct::Bool = false
    open_dd::Union{String,Nothing} = nothing
    target_qubits::Vector{Int} = Int[]
    clientip::Union{String,Nothing} = nothing
    connect_timeout::Float64 = 15.0
    read_timeout::Float64 = 60.0
    submit_concurrency::Int = 10
    poll_concurrency::Int = 20
    submit_retries::Int = 0
    poll_retries::Int = 8
    verify_retries::Int = 3
    max_resubmits::Int = 0
    poll_interval::Float64 = 10.0
    poll_timeout::Union{Float64,Nothing} = 24 * 3600.0
    sweep_interval::Float64 = 15.0
    query_limit::Int = 500
    empty_status_check_every::Int = DEFAULT_EMPTY_STATUS_CHECK_EVERY
    backoff_base::Float64 = 2.0
    backoff_cap::Float64 = 120.0
    poll_backoff_base::Float64 = 1.0
    poll_backoff_cap::Float64 = 30.0
    resubmit_backoff_base::Float64 = 15.0
    resubmit_backoff_cap::Float64 = 180.0
    backoff_jitter::Float64 = 1.0
    poll_jitter::Float64 = 0.2
    request_interval::Float64 = 0.0
    function QuafuOptions(compiler, compile, correct, open_dd, target_qubits, clientip,
                          connect_timeout, read_timeout, submit_concurrency, poll_concurrency,
                          submit_retries, poll_retries, verify_retries, max_resubmits,
                          poll_interval, poll_timeout, sweep_interval, query_limit,
                          empty_status_check_every, backoff_base, backoff_cap,
                          poll_backoff_base, poll_backoff_cap, resubmit_backoff_base,
                          resubmit_backoff_cap, backoff_jitter, poll_jitter, request_interval)
        opts = new(compiler, compile, correct, open_dd, target_qubits, clientip,
                   connect_timeout, read_timeout, submit_concurrency, poll_concurrency,
                   submit_retries, poll_retries, verify_retries, max_resubmits,
                   poll_interval, poll_timeout, sweep_interval, query_limit,
                   empty_status_check_every, backoff_base, backoff_cap,
                   poll_backoff_base, poll_backoff_cap, resubmit_backoff_base,
                   resubmit_backoff_cap, backoff_jitter, poll_jitter, request_interval)
        _validate_options(opts)
    end
end

function _validate_options(opts::QuafuOptions)
    opts.connect_timeout > 0 && isfinite(opts.connect_timeout) ||
        throw(ArgumentError("connect_timeout must be positive and finite"))
    opts.read_timeout > 0 && isfinite(opts.read_timeout) ||
        throw(ArgumentError("read_timeout must be positive and finite"))
    opts.submit_concurrency >= 1 || throw(ArgumentError("submit_concurrency must be >= 1"))
    opts.poll_concurrency >= 1 || throw(ArgumentError("poll_concurrency must be >= 1"))
    opts.submit_retries >= 0 || throw(ArgumentError("submit_retries must be >= 0"))
    opts.poll_retries >= 0 || throw(ArgumentError("poll_retries must be >= 0"))
    opts.verify_retries >= 0 || throw(ArgumentError("verify_retries must be >= 0"))
    opts.max_resubmits >= 0 || throw(ArgumentError("max_resubmits must be >= 0"))
    opts.poll_interval >= 0 && isfinite(opts.poll_interval) ||
        throw(ArgumentError("poll_interval must be non-negative and finite"))
    opts.poll_timeout === nothing || (opts.poll_timeout > 0 && isfinite(opts.poll_timeout)) ||
        throw(ArgumentError("poll_timeout must be positive and finite, or nothing"))
    opts.sweep_interval >= 0 && isfinite(opts.sweep_interval) ||
        throw(ArgumentError("sweep_interval must be non-negative and finite"))
    opts.query_limit >= 1 || throw(ArgumentError("query_limit must be >= 1"))
    opts.empty_status_check_every >= 1 ||
        throw(ArgumentError("empty_status_check_every must be >= 1"))
    opts.backoff_base >= 0 && opts.backoff_cap >= 0 ||
        throw(ArgumentError("backoff parameters must be non-negative"))
    opts.poll_backoff_base >= 0 && opts.poll_backoff_cap >= 0 ||
        throw(ArgumentError("poll backoff parameters must be non-negative"))
    opts.resubmit_backoff_base >= 0 && opts.resubmit_backoff_cap >= 0 ||
        throw(ArgumentError("resubmit backoff parameters must be non-negative"))
    opts.backoff_jitter >= 0 && isfinite(opts.backoff_jitter) ||
        throw(ArgumentError("backoff_jitter must be non-negative and finite"))
    0.0 <= opts.poll_jitter < 1.0 ||
        throw(ArgumentError("poll_jitter must lie in [0, 1)"))
    opts.request_interval >= 0 && isfinite(opts.request_interval) ||
        throw(ArgumentError("request_interval must be non-negative and finite"))
    if opts.compiler !== nothing
        opts.compiler in ("quarkcircuit", "qsteed", "qiskit") ||
            throw(ArgumentError("compiler must be nothing, \"quarkcircuit\", \"qsteed\", or \"qiskit\""))
    end
    if opts.open_dd !== nothing
        opts.open_dd in ("XY4", "CPMG") ||
            throw(ArgumentError("open_dd must be nothing, \"XY4\", or \"CPMG\""))
    end
    all(q -> q >= 0, opts.target_qubits) ||
        throw(ArgumentError("target_qubits must be non-negative 0-based hardware indices"))
    opts
end

"""Exponential backoff delay in seconds with optional uniform jitter."""
function backoff_delay(attempt::Integer; base::Real=2.0, cap::Real=120.0,
                       jitter::Real=1.0, rng=Random.default_rng())
    attempt >= 0 || throw(ArgumentError("attempt must be >= 0"))
    raw = min(Float64(cap), Float64(base) * (2.0 ^ attempt))
    jitter > 0 ? raw + Float64(jitter) * rand(rng) : raw
end

"""Return true if a non-integer `/task/run` payload indicates a retryable limit/overload error."""
function looks_retryable_submit(payload)::Bool
    s = lowercase(payload isa AbstractString ? payload : JSON3.write(payload))
    any(k -> occursin(k, s), RETRYABLE_SUBMIT_KEYWORDS)
end

"""Return true if a task error string indicates a deterministic error that should not be resubmitted."""
function is_deterministic_error(err)::Bool
    s = lowercase(string(err))
    any(k -> occursin(k, s), DETERMINISTIC_ERROR_KEYWORDS)
end

"""Recursively convert JSON3 values to plain Julia Dict{String,Any}/Vector{Any}/scalars."""
function _json_to_plain(x)
    if x isa JSON3.Object || x isa AbstractDict
        return Dict{String,Any}(string(k) => _json_to_plain(v) for (k, v) in pairs(x))
    elseif x isa JSON3.Array || x isa AbstractVector
        return Any[_json_to_plain(v) for v in x]
    else
        return x
    end
end

"""Extract a status string from the various shapes returned by `/task/status/{tid}`."""
function extract_status(st; tid=nothing)::Union{String,Nothing}
    if st isa AbstractString
        return strip(String(st))
    elseif st isa AbstractDict
        if haskey(st, "status") && st["status"] isa AbstractString
            return strip(String(st["status"]))
        end
        if tid !== nothing
            for key in (tid, string(tid))
                if haskey(st, key)
                    return extract_status(st[key]; tid=tid)
                end
            end
        end
    end
    nothing
end

"""Parse submission timestamp from Quark taskId prefix (`YYMMDDHHMMSS`); returns `nothing` on failure."""
function parse_tid_timestamp(tid)::Union{DateTime,Nothing}
    s = string(tid)
    length(s) >= 12 && all(isdigit, SubString(s, 1, 12)) || return nothing
    try
        yy = parse(Int, SubString(s, 1, 2))
        mo = parse(Int, SubString(s, 3, 4))
        da = parse(Int, SubString(s, 5, 6))
        hh = parse(Int, SubString(s, 7, 8))
        mi = parse(Int, SubString(s, 9, 10))
        ss = parse(Int, SubString(s, 11, 12))
        return DateTime(2000 + yy, mo, da, hh, mi, ss)
    catch
        return nothing
    end
end

"""Build a padded `[start, end]` query time window formatted for `/task/query/`."""
function query_window_for_tids(tids; now_dt::DateTime=Dates.now())
    parsed = DateTime[]
    for tid in tids
        dt = parse_tid_timestamp(tid)
        dt === nothing || push!(parsed, dt)
    end
    start_dt = isempty(parsed) ? DateTime(2024, 4, 1, 1, 23, 45) : (minimum(parsed) - Day(1))
    end_dt = now_dt + Day(1)
    (Dates.format(start_dt, QUAFU_TIME_FORMAT), Dates.format(end_dt, QUAFU_TIME_FORMAT))
end

"""Normalize a task ID returned by `/task/run` into `Int64`."""
function _parse_tid(payload)::Int64
    if payload isa Integer && !(payload isa Bool)
        return Int64(payload)
    end
    throw(QuafuProtocolError("expected integer task ID from /task/run, got $(typeof(payload))"; payload=payload))
end

"""Normalize a raw `count` dictionary into `Dict{String,Int}`."""
function _normalize_counts(raw)::Dict{String,Int}
    raw isa AbstractDict || throw(QuafuProtocolError("expected count dictionary, got $(typeof(raw))"; payload=raw))
    out = Dict{String,Int}()
    for (k, v) in raw
        ks = strip(String(string(k)))
        !isempty(ks) && all(c -> c == '0' || c == '1', ks) ||
            throw(QuafuProtocolError("invalid bitstring key $(repr(k)) in counts"; payload=raw))
        v isa Integer && !(v isa Bool) && v >= 0 ||
            throw(QuafuProtocolError("invalid shot count $(repr(v)) for bitstring $(repr(k))"; payload=raw))
        out[ks] = Int(v)
    end
    out
end

"""
    counts_to_sample_result(counts, nbits; expected_shots=nothing, bit_order=:little, rng=Random.default_rng()) -> SampleResult

Convert a `counts` dictionary (`Dict{String,Int}`) into a big-endian `SampleResult`
(where classical bit 1 is stored at MSB `bit = nbits - 1` and printed on the left).

By default (`bit_order=:little`), input keys are interpreted using Quafu/Qiskit
little-endian convention (rightmost character is classical bit 1) and reversed into
QuKit big-endian order. Pass `bit_order=:big` if keys are already big-endian.
"""
function counts_to_sample_result(counts::AbstractDict, nbits::Integer;
                                 expected_shots::Union{Integer,Nothing}=nothing,
                                 bit_order::Symbol=:little,
                                 rng=Random.default_rng())
    1 <= nbits <= 64 || throw(ArgumentError("expected 1 to 64 output bits"))
    bit_order in (:little, :big) || throw(ArgumentError("bit_order must be :little or :big"))
    norm = _normalize_counts(counts)
    total = isempty(norm) ? 0 : sum(values(norm))
    if expected_shots !== nothing && total != expected_shots
        throw(QuafuProtocolError("counts sum ($total) does not match expected shots ($expected_shots)"; payload=norm))
    end
    nb = Int(nbits)
    bits = Vector{UInt64}(undef, total)
    pos = 1
    for (bitstr, n) in norm
        raw_word = parse(UInt64, bitstr; base=2)
        iszero(raw_word >> nb) ||
            throw(QuafuProtocolError("bitstring $(repr(bitstr)) exceeds $nb classical bits"; payload=norm))
        word = bit_order === :little ? (bitreverse(raw_word) >>> (64 - nb)) : raw_word
        for _ in 1:n
            bits[pos] = word
            pos += 1
        end
    end
    Random.shuffle!(rng, bits)
    SampleResult(nb, bits)
end

"""Encode URL query parameters matching `quark/quafu.py`."""
function _encode_query(pairs::Vector{Pair{String,String}})
    join(["$(HTTP.URIs.escapeuri(k))=$(HTTP.URIs.escapeuri(v))" for (k, v) in pairs], "&")
end

"""Build the JSON request body for `POST /task/run/`."""
function build_run_payload(qasm::AbstractString, opts::QuafuOptions)
    opt_dict = Dict{String,Any}(
        "compiler" => opts.compiler,
        "correct" => opts.correct,
        "target_qubits" => copy(opts.target_qubits),
    )
    if opts.open_dd !== nothing
        opt_dict["open_dd"] = opts.open_dd
    end
    if opts.clientip !== nothing
        opt_dict["clientip"] = opts.clientip
    end
    Dict{String,Any}(
        "circuit" => String(qasm),
        "compile" => opts.compile,
        "options" => opt_dict,
    )
end

"""Compute stable SHA-256 hex digest of an OpenQASM string."""
qasm_digest(qasm::AbstractString) = bytes2hex(sha256(String(qasm)))
