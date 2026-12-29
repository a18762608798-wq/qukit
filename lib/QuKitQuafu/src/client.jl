"""
    QuafuBackend <: AbstractBackend

Pure Julia (`HTTP.jl` + `JSON3.jl`) backend implementing the Quafu / QuarkStudio
(`/task/*`) HTTP protocol with rate limiting, retries, topology caching, and
manifest-backed duplicate-submission prevention.

Constructing a `QuafuBackend` performs **no** network access; call [`verify`](@ref)
explicitly to check credentials.
"""
mutable struct QuafuBackend <: AbstractBackend
    base_url::String
    token::String
    chip::String
    options::QuafuOptions
    topology::TopologyCache
    topology_path::Union{String,Nothing}
    topology_fetcher::Any
    manifest::Union{ManifestStore,Nothing}
    submit_sem::Base.Semaphore
    poll_sem::Base.Semaphore
    rate_lock::ReentrantLock
    last_request_time::Float64
    transport::Any
    rng::AbstractRNG
end

function QuafuBackend(;
    token::Union{AbstractString,Nothing}=nothing,
    chip::AbstractString="Baihua",
    base_url::AbstractString=DEFAULT_BASE_URL,
    options::QuafuOptions=QuafuOptions(),
    topology_cache_dir::Union{AbstractString,Nothing}=nothing,
    topology_throttle_interval::Real=60.0,
    topology_path::Union{AbstractString,Nothing}=nothing,
    topology_fetcher=nothing,
    manifest::Union{ManifestStore,Nothing}=nothing,
    manifest_path::Union{AbstractString,Nothing}=nothing,
    manifest_name::AbstractString="quafu",
    manifest_extra::AbstractDict=Dict{String,Any}(),
    manifest_on_mismatch::Symbol=:error,
    transport=nothing,
    rng::AbstractRNG=Random.default_rng(),
    require_token::Bool=true,
)
    _validate_options(options)
    resolved_token = if token !== nothing
        String(token)
    elseif haskey(ENV, "QPU_API_TOKEN") && !isempty(ENV["QPU_API_TOKEN"])
        ENV["QPU_API_TOKEN"]
    elseif haskey(ENV, "QUARK_TOKEN") && !isempty(ENV["QUARK_TOKEN"])
        ENV["QUARK_TOKEN"]
    else
        ""
    end
    if require_token && isempty(resolved_token)
        throw(QuafuAuthError("missing Quafu token; pass token=... or set QPU_API_TOKEN / QUARK_TOKEN"))
    end
    clean_url = rstrip(String(base_url), '/')
    isempty(clean_url) && throw(ArgumentError("base_url must not be empty"))
    if manifest !== nothing && manifest_path !== nothing
        throw(ArgumentError("specify either manifest or manifest_path, not both"))
    end
    mstore = if manifest !== nothing
        manifest
    elseif manifest_path !== nothing
        meta = manifest_meta(; name=manifest_name, chip=chip, base_url=clean_url,
                             options=options, extra=manifest_extra)
        ManifestStore(manifest_path, meta; on_mismatch=manifest_on_mismatch)
    else
        nothing
    end
    QuafuBackend(
        clean_url,
        resolved_token,
        String(chip),
        options,
        TopologyCache(; cache_dir=topology_cache_dir, throttle_interval=topology_throttle_interval),
        topology_path === nothing ? nothing : String(topology_path),
        topology_fetcher,
        mstore,
        Base.Semaphore(options.submit_concurrency),
        Base.Semaphore(options.poll_concurrency),
        ReentrantLock(),
        0.0,
        transport,
        rng,
    )
end

function Base.show(io::IO, b::QuafuBackend)
    tok_state = isempty(b.token) ? "unset" : "redacted"
    print(io, "QuafuBackend(chip=$(repr(b.chip)), base_url=$(repr(b.base_url)), token=$tok_state)")
end

function _require_token(b::QuafuBackend)
    isempty(b.token) &&
        throw(QuafuAuthError("missing Quafu token; pass token=... or set QPU_API_TOKEN / QUARK_TOKEN"))
    b.token
end

function _throttle_request!(b::QuafuBackend)
    interval = b.options.request_interval
    interval <= 0 && return nothing
    wait_s = lock(b.rate_lock) do
        now_t = time()
        due = b.last_request_time + interval
        if now_t < due
            b.last_request_time = due
            due - now_t
        else
            b.last_request_time = now_t
            0.0
        end
    end
    wait_s > 0 && sleep(wait_s)
    nothing
end

function _is_transient_io_error(e)::Bool
    e isa EOFError && return true
    e isa Base.IOError && return true
    e isa InterruptException && return false
    e isa OutOfMemoryError && return false
    e isa QuafuTransientError && return true
    # HTTP.jl v1/v2 exception types matched safely without hard-coding version internals
    ename = string(typeof(e))
    for tok in ("TimeoutError", "ConnectError", "DNSError", "ProtocolError",
                "TLSTransportError", "TLSHandshakeError", "RequestError", "ParseError",
                "HTTPTimeoutError", "EOFError", "IOError")
        occursin(tok, ename) && return true
    end
    false
end

const _HTTP_IS_V2 = let v = pkgversion(HTTP)
    v !== nothing && v >= v"2"
end

function _http_call(b::QuafuBackend, method::AbstractString, url::AbstractString;
                    body::Union{Nothing,String}=nothing)
    tok = _require_token(b)
    _throttle_request!(b)
    headers = Pair{String,String}["token" => tok]
    if body !== nothing
        push!(headers, "Content-Type" => "application/json")
    end
    resp = if b.transport !== nothing
        b.transport(method, url, headers, body, b.options)
    else
        req_body = body === nothing ? UInt8[] : Vector{UInt8}(codeunits(body))
        kwargs = if _HTTP_IS_V2
            (
                headers=headers,
                body=req_body,
                status_exception=false,
                retry=false,
                redirect=false,
                connect_timeout=b.options.connect_timeout,
                read_idle_timeout=b.options.read_timeout,
                request_timeout=b.options.connect_timeout + b.options.read_timeout,
            )
        else
            (
                headers=headers,
                body=req_body,
                status_exception=false,
                retry=false,
                redirect=false,
                connect_timeout=b.options.connect_timeout,
                readtimeout=b.options.read_timeout,
            )
        end
        try
            HTTP.request(method, url; kwargs...)
        catch e
            if _is_transient_io_error(e)
                throw(QuafuTransientError("HTTP $method $url failed: $(sprint(showerror, e))"; cause=e))
            end
            rethrow()
        end
    end
    if resp isa NamedTuple
        return (status=Int(resp.status), body=String(resp.body))
    else
        return (status=Int(resp.status), body=String(copy(resp.body)))
    end
end

function _decode_json_body(status::Int, raw::AbstractString, url::AbstractString)
    if isempty(strip(raw))
        throw(QuafuTransientError("empty response body (HTTP $status) from $url"; status=status))
    end
    try
        return _json_to_plain(JSON3.read(raw))
    catch e
        throw(QuafuTransientError("invalid JSON response (HTTP $status) from $url: $(sprint(showerror, e))"; status=status, cause=e))
    end
end

function _request_json(b::QuafuBackend, method::AbstractString, path::AbstractString;
                       query::Union{Nothing,Vector{Pair{String,String}}}=nothing,
                       data=nothing)
    url = b.base_url * path
    if query !== nothing && !isempty(query)
        url *= (occursin('?', url) ? "&" : "?") * _encode_query(query)
    end
    body = data === nothing ? nothing : JSON3.write(data)
    resp = _http_call(b, method, url; body=body)
    st = resp.status
    if st == 401 || st == 403
        throw(QuafuAuthError("HTTP $st from $url: $(first(resp.body, min(length(resp.body), 200)))"))
    elseif st in TRANSIENT_HTTP_STATUSES || st >= 500
        throw(QuafuTransientError("transient HTTP $st from $url: $(first(resp.body, min(length(resp.body), 200)))"; status=st))
    elseif st >= 400
        payload = try
            _json_to_plain(JSON3.read(resp.body))
        catch
            resp.body
        end
        throw(QuafuRejectedError("HTTP $st from $url: $(resp.body)"; status=st, payload=payload))
    end
    _decode_json_body(st, resp.body, url)
end

function _with_semaphore(f::Function, sem::Union{Base.Semaphore,Nothing})
    if sem === nothing
        return f()
    end
    Base.acquire(sem)
    try
        return f()
    finally
        Base.release(sem)
    end
end

function _retry_transient(f::Function, retries::Int, opts::QuafuOptions;
                          base::Real=opts.backoff_base,
                          cap::Real=opts.backoff_cap,
                          rng::AbstractRNG=Random.default_rng(),
                          label::AbstractString="request")
    last_err = nothing
    for attempt in 0:retries
        try
            return f()
        catch e
            e isa QuafuTransientError || rethrow()
            last_err = e
            attempt < retries || break
            delay = backoff_delay(attempt; base=base, cap=cap, jitter=opts.backoff_jitter, rng=rng)
            delay > 0 && sleep(delay)
        end
    end
    throw(QuafuTransientError("$label failed after $retries retries: $(sprint(showerror, last_err))";
                              status=last_err isa QuafuTransientError ? last_err.status : nothing,
                              cause=last_err))
end

"""
    verify(b::QuafuBackend)

Call `GET /task/verify` with exponential backoff on transient failures.
Matches `quark.Task.verify`: a JSON object (`Dict`) response indicates verification failure
and raises `QuafuAuthError`.
"""
function verify(b::QuafuBackend)
    res = _retry_transient(b.options.verify_retries, b.options; rng=b.rng, label="verify") do
        _with_semaphore(b.poll_sem) do
            _request_json(b, "GET", "/task/verify")
        end
    end
    if res isa AbstractDict
        throw(QuafuAuthError("token verification failed: $(JSON3.write(res))"))
    end
    res
end

"""
    queue_status(b::QuafuBackend) -> Dict{String,Any}

Query chip queue status via `GET /task/status/0`.
"""
function queue_status(b::QuafuBackend)
    res = _retry_transient(b.options.poll_retries, b.options;
                           base=b.options.poll_backoff_base, cap=b.options.poll_backoff_cap,
                           rng=b.rng, label="queue_status") do
        _with_semaphore(b.poll_sem) do
            _request_json(b, "GET", "/task/status/0")
        end
    end
    res isa AbstractDict ||
        throw(QuafuProtocolError("expected queue status dictionary from /task/status/0, got $(typeof(res))"; payload=res))
    res
end

"""
    task_status(b::QuafuBackend, tid::Integer)

Query a single task status via `GET /task/status/{tid}` (single request, no retry loop).
"""
function task_status(b::QuafuBackend, tid::Integer)
    _with_semaphore(b.poll_sem) do
        _request_json(b, "GET", "/task/status/$tid")
    end
end

"""
    cancel(b::QuafuBackend, tid::Integer)

Cancel a task via `GET /task/cancel/{tid}`.
"""
function cancel(b::QuafuBackend, tid::Integer)
    _with_semaphore(b.poll_sem) do
        _request_json(b, "GET", "/task/cancel/$tid")
    end
end

"""
    delete_task(b::QuafuBackend, tid::Integer)

Delete a task via `GET /task/delete/{tid}`.
"""
function delete_task(b::QuafuBackend, tid::Integer)
    _with_semaphore(b.poll_sem) do
        _request_json(b, "GET", "/task/delete/$tid")
    end
end

"""Best-effort cancel + delete of a task ID, swallowing all errors."""
function abandon_task(b::QuafuBackend, tid::Integer)
    try
        cancel(b, tid)
    catch
    end
    try
        delete_task(b, tid)
    catch
    end
    nothing
end

"""
    query(b::QuafuBackend; tid=2, chips=b.chip, status="Finished,Failed", ...)

Query task history via `GET /task/query/`.
"""
function query(b::QuafuBackend;
               tid::Union{Integer,Nothing}=2,
               chips::AbstractString=b.chip,
               status::AbstractString="Finished,Failed",
               start::AbstractString="2024-04-01-01-23-45",
               end_time::AbstractString=Dates.format(Dates.now(), QUAFU_TIME_FORMAT),
               offset::Integer=0,
               limit::Integer=10,
               sort::AbstractString="submitTime",
               order::AbstractString="desc")
    sort in ("taskId", "taskName", "chipName", "status", "submitTime") ||
        throw(ArgumentError("invalid sort field: $sort"))
    order in ("asc", "desc") || throw(ArgumentError("order must be \"asc\" or \"desc\""))
    offset >= 0 || throw(ArgumentError("offset must be >= 0"))
    limit >= 1 || throw(ArgumentError("limit must be >= 1"))
    params = Pair{String,String}[]
    tid !== nothing && push!(params, "tid" => string(tid))
    append!(params, Pair{String,String}[
        "chips" => String(chips),
        "status" => String(status),
        "start" => String(start),
        "end" => String(end_time),
        "offset" => string(offset),
        "limit" => string(limit),
        "sort" => String(sort),
        "order" => String(order),
    ])
    _with_semaphore(b.poll_sem) do
        _request_json(b, "GET", "/task/query/"; query=params)
    end
end

"""
    list_active_tids(b::QuafuBackend; chip=b.chip, start, end_time, limit=500, statuses="Submitted,Running")

Paginate `GET /task/query/` and return a `Set{String}` of active task IDs, or `nothing`
if the server returned an unexpected shape (caller should skip this round's diff).
"""
function list_active_tids(b::QuafuBackend;
                          chip::AbstractString=b.chip,
                          start::AbstractString,
                          end_time::AbstractString,
                          limit::Integer=b.options.query_limit,
                          statuses::AbstractString="Submitted,Running")
    active = Set{String}()
    offset = 0
    while true
        res = query(b; tid=nothing, chips=chip, status=statuses,
                    start=start, end_time=end_time, offset=offset, limit=limit,
                    sort="taskId", order="asc")
        res isa AbstractDict && haskey(res, "items") && res["items"] isa AbstractVector ||
            return nothing
        items = res["items"]
        for it in items
            it isa AbstractDict || continue
            tid = get(it, "taskId", nothing)
            tid === nothing || push!(active, string(tid))
        end
        length(items) < limit && return active
        offset += length(items)
    end
end

function _submit_once(b::QuafuBackend, qasm::AbstractString, shots::Integer,
                      name::AbstractString, chip::AbstractString)
    params = Pair{String,String}[
        "name" => String(name),
        "chip" => String(chip),
        "shots" => string(shots),
    ]
    payload = build_run_payload(qasm, b.options)
    res = _with_semaphore(b.submit_sem) do
        _request_json(b, "POST", "/task/run/"; query=params, data=payload)
    end
    if res isa Integer && !(res isa Bool)
        return Int64(res)
    end
    if looks_retryable_submit(res)
        throw(QuafuTransientError("retryable submit response for $name: $(JSON3.write(res))"))
    end
    throw(QuafuRejectedError("submit rejected for $name: $(JSON3.write(res))"; payload=res))
end

function _submit_qasm_raw(b::QuafuBackend, qasm::AbstractString, shots::Integer,
                          name::AbstractString; chip::AbstractString=b.chip)
    _retry_transient(b.options.submit_retries, b.options;
                     base=b.options.backoff_base, cap=b.options.backoff_cap,
                     rng=b.rng, label="submit $name") do
        _submit_once(b, qasm, shots, name, chip)
    end
end

"""
    submit(b::QuafuBackend, c::Circuit; shots, name="quafu_job", task_key=name, chip=b.chip, manifest=b.manifest) -> Int64
    submit(b::QuafuBackend, qasm::AbstractString; shots, name="quafu_job", task_key=name, chip=b.chip, manifest=b.manifest) -> Int64

Submit a measured circuit (or OpenQASM 2 string) via `POST /task/run/` and return `tid::Int64`.
When `manifest` is attached, skips already-submitted tasks (returning the saved `tid`) and
rejects already-`"submitting"` ambiguous entries or conflicting QASM/shots to prevent duplicate submission.
"""
function submit(b::QuafuBackend, c::Circuit; shots::Integer, kwargs...)
    submit(b, quafu_qasm(c); shots=shots, kwargs...)
end

function submit(b::QuafuBackend, qasm::AbstractString;
                shots::Integer,
                name::AbstractString="quafu_job",
                task_key::AbstractString=name,
                chip::AbstractString=b.chip,
                manifest::Union{ManifestStore,Nothing}=b.manifest)
    shots > 0 || throw(ArgumentError("shots must be positive"))
    qasm_str = String(qasm)
    qhash = qasm_digest(qasm_str)
    if manifest !== nothing
        plan = manifest_begin_submit!(manifest, task_key, qhash, shots)
        if plan.action === :submitted
            return plan.value::Int64
        elseif plan.action === :done
            # Already completed; return saved tid when available
            ent = manifest_entry(manifest, task_key)
            tid_val = ent === nothing ? nothing : get(ent, "tid", nothing)
            tid_val !== nothing && return Int64(tid_val)
            throw(QuafuManifestError("task '$task_key' is already done in manifest without a saved tid"))
        end
    end
    try
        tid = _submit_qasm_raw(b, qasm_str, shots, name; chip=chip)
        manifest !== nothing && manifest_record_submitted!(manifest, task_key, tid, qhash, shots)
        return tid
    catch e
        if manifest !== nothing
            ambiguous = !(e isa QuafuRejectedError || e isa QuafuAuthError)
            # Only mark ambiguous on unconfirmed transport failures; HTTP 429/5xx rejections may have retried cleanly.
            if e isa QuafuRejectedError || e isa QuafuAuthError
                manifest_record_submit_failed!(manifest, task_key, sprint(showerror, e); ambiguous=false)
            elseif e isa QuafuTransientError && (e.status !== nothing && e.status in (429, 502, 503, 504))
                manifest_record_submit_failed!(manifest, task_key, sprint(showerror, e); ambiguous=false)
            else
                manifest_record_submit_failed!(manifest, task_key, sprint(showerror, e); ambiguous=ambiguous)
            end
        end
        rethrow()
    end
end

function _fetch_result_once(b::QuafuBackend, tid::Integer)
    _with_semaphore(b.poll_sem) do
        _request_json(b, "GET", "/task/result/$tid")
    end
end

function _classify_result_payload(res, tid::Integer)
    if !(res isa AbstractDict) || isempty(res)
        return (state=:empty, value=res)
    end
    if haskey(res, "count") && res["count"] !== nothing
        return (state=:done, value=_normalize_counts(res["count"]))
    end
    err = get(res, "error", nothing)
    if err !== nothing && !(err isa AbstractString && isempty(strip(err)))
        if is_deterministic_error(err)
            return (state=:deterministic_error, value=err)
        end
        return (state=:task_error, value=err)
    end
    st = get(res, "status", nothing)
    if st isa AbstractString && strip(st) in TERMINAL_TASK_STATUSES
        return (state=:task_error, value="terminal status $(repr(st)) without count")
    end
    return (state=:pending, value=res)
end

"""
    result(b::QuafuBackend, tid::Integer; timeout=0.0, poll_interval=b.options.poll_interval)

Fetch task result via `GET /task/result/{tid}`.
- When `timeout == 0` (default): performs a single request and returns the decoded response.
- When `timeout > 0`: polls until `"count"` appears, a terminal/error payload is observed
  (raising `QuafuDeterministicError` or `QuafuTaskError`), or `timeout` elapses
  (raising `QuafuTimeoutError`). Empty `{}` responses probe `task_status` every
  `b.options.empty_status_check_every` rounds so queued tasks are never prematurely killed.
"""
function result(b::QuafuBackend, tid::Integer;
                timeout::Real=0.0,
                poll_interval::Real=b.options.poll_interval)
    timeout >= 0 && isfinite(timeout) || throw(ArgumentError("timeout must be non-negative and finite"))
    if timeout == 0
        return _fetch_result_once(b, tid)
    end
    start_t = time()
    empty_rounds = 0
    while true
        res = try
            _retry_transient(b.options.poll_retries, b.options;
                             base=b.options.poll_backoff_base,
                             cap=b.options.poll_backoff_cap,
                             rng=b.rng, label="result $tid") do
                _fetch_result_once(b, tid)
            end
        catch e
            e isa QuafuTransientError || rethrow()
            if time() - start_t > timeout
                throw(QuafuTimeoutError("task $tid result timeout after $(timeout)s"; tids=[string(tid)]))
            end
            poll_interval > 0 && sleep(poll_interval)
            continue
        end
        cls = _classify_result_payload(res, tid)
        if cls.state === :done
            return res
        elseif cls.state === :deterministic_error
            throw(QuafuDeterministicError("task $tid failed: $(cls.value)"; tid=tid, payload=res))
        elseif cls.state === :task_error
            throw(QuafuTaskError("task $tid failed: $(cls.value)"; tid=tid, payload=res))
        elseif cls.state === :empty
            empty_rounds += 1
            if empty_rounds % b.options.empty_status_check_every == 0
                raw_st = try
                    task_status(b, tid)
                catch
                    nothing
                end
                st_str = extract_status(raw_st; tid=tid)
                if st_str !== nothing && st_str in TERMINAL_TASK_STATUSES
                    throw(QuafuTaskError("task $tid returned empty result with terminal status $(repr(st_str))";
                                         tid=tid, payload=raw_st))
                end
            end
        else
            empty_rounds = 0
        end
        if time() - start_t > timeout
            throw(QuafuTimeoutError("task $tid result timeout after $(timeout)s"; tids=[string(tid)]))
        end
        if poll_interval > 0
            jit = b.options.poll_jitter
            factor = jit > 0 ? (1.0 - jit + 2.0 * jit * rand(b.rng)) : 1.0
            sleep(poll_interval * factor)
        end
    end
end

"""
    fetch_topology(b::QuafuBackend; chip=b.chip, force=false, fetcher=nothing) -> Dict{String,Any}

Fetch and cache a chip topology snapshot (`qubits_info`, `couplers_info`, `priority_qubits`).
When `!force`, returns the cached snapshot with zero network calls.
If uncached and within `b.topology.throttle_interval` of the previous fetch, raises `QuafuThrottleError`.

Note: `quarkstudio` delegates `Task.backend(chip)` to the optional `quarkcircuit` package
rather than a `/task/*` endpoint. Pass `fetcher`, `topology_fetcher`, or `topology_path`
on `QuafuBackend`, or preload a cached snapshot in `topology_cache_dir`.
"""
function fetch_topology(b::QuafuBackend; chip::AbstractString=b.chip,
                        force::Bool=false, fetcher=nothing)
    chip_str = String(chip)
    if !force
        cached = _load_cached_topology(b.topology, chip_str)
        cached !== nothing && return cached
        last_t = lock(b.topology.lock) do
            get(b.topology.last_fetch, chip_str, nothing)
        end
        if last_t !== nothing && (time() - last_t) < b.topology.throttle_interval
            throw(QuafuThrottleError(
                "topology fetch throttled for $chip_str (interval=$(b.topology.throttle_interval)s)",
                chip_str,
            ))
        end
    end
    fn = fetcher !== nothing ? fetcher : b.topology_fetcher
    info = if fn !== nothing
        fn(chip_str)
    elseif b.topology_path !== nothing
        path = replace(b.topology_path, "{chip}" => HTTP.URIs.escapeuri(chip_str))
        _with_semaphore(b.poll_sem) do
            _request_json(b, "GET", path)
        end
    else
        throw(ArgumentError(
            "no topology source configured for chip '$chip_str'; supply topology_fetcher, " *
            "topology_path, or a cached snapshot in topology_cache_dir"
        ))
    end
    info isa AbstractDict && haskey(info, "qubits_info") ||
        throw(QuafuProtocolError("topology response for $chip_str missing 'qubits_info'"; payload=info))
    plain = _json_to_plain(info)::Dict{String,Any}
    _store_cached_topology!(b.topology, chip_str, plain)
end
