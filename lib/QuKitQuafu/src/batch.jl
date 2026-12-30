mutable struct _CollectState
    key::String
    tid::Int64
    chip::String
    qasm::String
    qasm_hash::String
    shots::Int
    name::String
    tried_tids::Vector{Int64}
    resubmits::Int
    empty_rounds::Int
    start_time::Float64
    resubmitting::Bool
    on_done::Any
    on_resubmit::Any
    on_failed::Any
end

function _validate_measured_circuit(c::Circuit)
    1 <= c.nqubits <= 64 || throw(ArgumentError("packed measurement requires 1:64 qubits"))
    saw_measure = false
    for op in c.ops
        if op.gate isa Measure
            saw_measure = true
        elseif saw_measure
            throw(ArgumentError("only terminal measurements supported"))
        end
    end
    saw_measure || throw(ArgumentError("add terminal measurements first"))
    1 <= c.nclbits <= 64 || throw(ArgumentError("expected 1 to 64 classical bits"))
    c.nclbits
end

function _poll_sleep_duration(base_interval::Real, jitter::Real, rng::AbstractRNG)
    base_interval <= 0 && return 0.0
    factor = jitter > 0 ? (1.0 - jitter + 2.0 * jitter * rand(rng)) : 1.0
    Float64(base_interval) * factor
end

"""
    collect_tasks(b::QuafuBackend, items; sweep_interval=b.options.sweep_interval,
                  query_limit=b.options.query_limit, use_query=true,
                  manifest=b.manifest, fail_fast=true,
                  on_resubmit=nothing, on_failed=nothing, failures=nothing) -> Dict{String,Dict{String,Int}}

Batch-collect submitted Quafu tasks without head-of-line blocking:
- Queries `Submitted,Running` active task IDs per chip (when `use_query=true`) and only
  probes `/task/result/{tid}` for tasks that have left the active set.
- Falls back to skipping the round if `/task/query/` fails transiently or returns an
  unexpected shape (never kills queued tasks on query glitches).
- Wraps only individual HTTP calls with `b.poll_sem` / `b.submit_sem`.
- Probes `/task/status/{tid}` every `empty_status_check_every` consecutive empty `{}`
  responses and resubmits only when status is confirmed terminal.
- Runs resubmits in background `@async` tasks so other completed tasks collect immediately
  and retryable failures re-enter the queue without waiting for the rest of the batch.
- When `fail_fast=true` (default), fails fast on `QuafuDeterministicError`, exhausted
  `max_resubmits`, or `poll_timeout`.
- When `fail_fast=false`, isolates per-task failures (`QuafuDeterministicError`,
  `QuafuTaskError`, `QuafuProtocolError`, `QuafuRejectedError`), records them in
  `failures` (if provided) and `manifest` (if provided), invokes `on_failed(key, err)`
  callbacks, and continues collecting all remaining tasks. Authentication errors
  (`QuafuAuthError`) still fail fast.

Each element of `items` may be a `NamedTuple` or `AbstractDict` with keys:
- `key` (required): unique task identifier
- `tid` (required): `Integer` task ID
- `chip` (optional, defaults to `b.chip`)
- `qasm` (optional, required for resubmit)
- `shots` (optional, required for resubmit)
- `name` (optional, defaults to `key`)
- `resubmits` (optional): prior resubmit count (defaults to `max(0, length(history) - 1)` from `manifest` if present, else `0`)
- `on_done` (optional): `cb(key, counts)`
- `on_resubmit` (optional): `cb(key, new_tid)`
- `on_failed` (optional): `cb(key, err)`
"""
function collect_tasks(b::QuafuBackend, items;
                       sweep_interval::Real=b.options.sweep_interval,
                       query_limit::Integer=b.options.query_limit,
                       use_query::Bool=true,
                       manifest::Union{ManifestStore,Nothing}=b.manifest,
                       fail_fast::Bool=true,
                       on_resubmit=nothing,
                       on_failed=nothing,
                       failures::Union{Dict{String,Exception},Nothing}=nothing)
    isempty(items) && return Dict{String,Dict{String,Int}}()
    now_t = time()
    states = Dict{String,_CollectState}()
    for it in items
        getval(k, default=nothing) = it isa NamedTuple ? get(it, k, default) : get(it, string(k), get(it, k, default))
        key = String(getval(:key))
        tid = Int64(getval(:tid))
        chip = String(getval(:chip, b.chip))
        qasm = String(getval(:qasm, ""))
        shots = Int(getval(:shots, 0))
        name = String(getval(:name, key))
        on_done = getval(:on_done, nothing)
        item_on_resubmit = getval(:on_resubmit, nothing)
        item_on_failed = getval(:on_failed, nothing)
        qhash = isempty(qasm) ? "" : qasm_digest(qasm)
        tried_tids = Int64[tid]
        init_resubmits = getval(:resubmits, nothing)
        prior_resubmits = if init_resubmits !== nothing
            max(0, Int(init_resubmits))
        elseif manifest !== nothing
            ent = manifest_entry(manifest, key)
            hist = ent === nothing ? Any[] : get(ent, "history", Any[])
            if hist isa AbstractVector && !isempty(hist)
                tried_tids = Int64[Int64(x) for x in hist]
                tid in tried_tids || push!(tried_tids, tid)
                max(0, length(tried_tids) - 1)
            else
                0
            end
        else
            0
        end
        states[key] = _CollectState(
            key, tid, chip, qasm, qhash, shots, name,
            tried_tids, prior_resubmits, 0, now_t, false, on_done, item_on_resubmit, item_on_failed,
        )
    end

    done_results = Dict{String,Dict{String,Int}}()
    failed_results = Dict{String,Exception}()
    state_lock = ReentrantLock()
    resub_tasks = Task[]
    first_error = Ref{Any}(nothing)
    abort_flag = Threads.Atomic{Bool}(false)
    opts = b.options

    function set_error!(err)
        lock(state_lock) do
            if first_error[] === nothing
                first_error[] = err
            end
        end
        abort_flag[] = true
    end

    function record_task_failure!(st::_CollectState, err::Exception)
        if fail_fast || err isa QuafuAuthError
            set_error!(err)
            return nothing
        end
        already = lock(state_lock) do
            if haskey(done_results, st.key) || haskey(failed_results, st.key)
                true
            else
                failed_results[st.key] = err
                failures !== nothing && (failures[st.key] = err)
                false
            end
        end
        already && return nothing
        if manifest !== nothing
            manifest_record_failed!(manifest, st.key, sprint(showerror, err);
                                    deterministic=(err isa QuafuDeterministicError))
        end
        st.on_failed !== nothing && st.on_failed(st.key, err)
        on_failed !== nothing && on_failed(st.key, err)
        nothing
    end

    function schedule_resubmit!(st::_CollectState, err_msg)
        if is_deterministic_error(err_msg)
            record_task_failure!(st, QuafuDeterministicError(
                "task $(st.name) (tids=$(st.tried_tids)) failed deterministically: $err_msg";
                tid=st.tid, payload=err_msg,
            ))
            return nothing
        end
        if isempty(st.qasm) || st.shots <= 0
            record_task_failure!(st, QuafuTaskError(
                "task $(st.name) (tids=$(st.tried_tids)) failed and cannot resubmit without qasm/shots: $err_msg";
                tid=st.tid, payload=err_msg,
            ))
            return nothing
        end
        if st.resubmits >= opts.max_resubmits
            record_task_failure!(st, QuafuTaskError(
                "task $(st.name) exhausted max_resubmits=$(opts.max_resubmits) (tids=$(st.tried_tids)): $err_msg";
                tid=st.tid, payload=err_msg,
            ))
            return nothing
        end
        old_tid = st.tid
        resub_idx = lock(state_lock) do
            st.resubmits += 1
            st.empty_rounds = 0
            st.resubmitting = true
            st.resubmits
        end
        t = @async begin
            try
                abandon_task(b, old_tid)
                delay = backoff_delay(resub_idx; base=opts.resubmit_backoff_base,
                                      cap=opts.resubmit_backoff_cap,
                                      jitter=opts.backoff_jitter, rng=b.rng)
                if delay > 0
                    deadline = time() + delay
                    while !abort_flag[]
                        rem = deadline - time()
                        rem <= 0 && break
                        sleep(min(0.05, rem))
                    end
                end
                abort_flag[] && return nothing
                new_tid = _submit_qasm_raw(b, st.qasm, st.shots, st.name; chip=st.chip)
                if manifest !== nothing
                    manifest_record_submitted!(manifest, st.key, new_tid, st.qasm_hash, st.shots)
                end
                lock(state_lock) do
                    st.tid = new_tid
                    push!(st.tried_tids, new_tid)
                end
                if st.on_resubmit !== nothing
                    st.on_resubmit(st.key, new_tid)
                end
                if on_resubmit !== nothing
                    on_resubmit(st.key, new_tid)
                end
            catch e
                if e isa Exception
                    record_task_failure!(st, e)
                else
                    set_error!(e)
                end
            finally
                lock(state_lock) do
                    st.resubmitting = false
                end
            end
        end
        lock(state_lock) do
            push!(resub_tasks, t)
        end
        nothing
    end

    function probe_one!(st::_CollectState)
        abort_flag[] && return nothing
        cur_tid = lock(state_lock) do
            st.tid
        end
        res = try
            _retry_transient(opts.poll_retries, opts;
                             base=opts.poll_backoff_base, cap=opts.poll_backoff_cap,
                             rng=b.rng, label="result $cur_tid") do
                _fetch_result_once(b, cur_tid)
            end
        catch e
            e isa QuafuTransientError && return nothing
            if e isa Exception
                record_task_failure!(st, e)
            else
                set_error!(e)
            end
            return nothing
        end
        cls = _classify_result_payload(res, cur_tid)
        if cls.state === :empty
            round_n = lock(state_lock) do
                st.empty_rounds += 1
                st.empty_rounds
            end
            round_n % opts.empty_status_check_every == 0 || return nothing
            raw_st = try
                task_status(b, cur_tid)
            catch
                return nothing
            end
            st_str = extract_status(raw_st; tid=cur_tid)
            if st_str !== nothing && st_str in TERMINAL_TASK_STATUSES
                schedule_resubmit!(st, "empty result dict while status=$(repr(st_str))")
            end
            return nothing
        end
        lock(state_lock) do
            st.empty_rounds = 0
        end
        if cls.state === :done
            counts = cls.value::Dict{String,Int}
            try
                manifest !== nothing && manifest_record_done!(manifest, st.key, counts)
                st.on_done !== nothing && st.on_done(st.key, counts)
                lock(state_lock) do
                    done_results[st.key] = counts
                end
            catch e
                if e isa Exception
                    record_task_failure!(st, e)
                else
                    set_error!(e)
                end
            end
        elseif cls.state === :deterministic_error
            schedule_resubmit!(st, cls.value)
        elseif cls.state === :task_error
            schedule_resubmit!(st, cls.value)
        end
        nothing
    end

    try
        while true
            err = lock(state_lock) do
                first_error[]
            end
            err !== nothing && throw(err)

            pending, finished_count = lock(state_lock) do
                p = _CollectState[st for (k, st) in states
                                  if !haskey(done_results, k) && !haskey(failed_results, k) && !st.resubmitting]
                (p, length(done_results) + length(failed_results))
            end
            finished_count == length(states) && break

            tnow = time()
            if opts.poll_timeout !== nothing
                for (k, st) in states
                    is_fin = lock(state_lock) do
                        haskey(done_results, k) || haskey(failed_results, k)
                    end
                    is_fin && continue
                    if tnow - st.start_time > opts.poll_timeout
                        throw(QuafuTimeoutError(
                            "poll timeout for task $(st.name) (tids=$(st.tried_tids), timeout=$(opts.poll_timeout)s)";
                            tids=string.(st.tried_tids),
                        ))
                    end
                end
            end

            if isempty(pending)
                sleep(min(Float64(sweep_interval), 0.5))
                continue
            end

            ready = _CollectState[]
            if use_query
                by_chip = Dict{String,Vector{_CollectState}}()
                for st in pending
                    push!(get!(by_chip, st.chip, _CollectState[]), st)
                end
                for (chip, group) in by_chip
                    win_start, win_end = query_window_for_tids([st.tid for st in group])
                    active = try
                        list_active_tids(b; chip=chip, start=win_start, end_time=win_end, limit=query_limit)
                    catch
                        nothing
                    end
                    active === nothing && continue
                    for st in group
                        string(st.tid) in active || push!(ready, st)
                    end
                end
            else
                ready = pending
            end

            if !isempty(ready)
                @sync for st in ready
                    @async probe_one!(st)
                end
                err = lock(state_lock) do
                    first_error[]
                end
                err !== nothing && throw(err)
            end

            remaining = lock(state_lock) do
                length(states) - length(done_results) - length(failed_results)
            end
            if remaining > 0
                sleep_s = _poll_sleep_duration(sweep_interval, opts.poll_jitter, b.rng)
                if !isempty(ready) && sleep_s > 0
                    sleep_s = min(sleep_s, 3.0)
                end
                sleep_s > 0 && sleep(sleep_s)
            end
        end
        return done_results
    finally
        abort_flag[] = true
        for t in resub_tasks
            try
                wait(t)
            catch
            end
        end
    end
end

"""
    sample(b::QuafuBackend, c::Circuit; shots, rng=b.rng, name=nothing, task_key=nothing,
           use_query=false, manifest=b.manifest) -> SampleResult

Export a measured circuit to OpenQASM 2, submit or recover via `manifest`, poll until
finished (with automatic resubmit on retryable platform errors), and convert returned
counts into a `SampleResult`.
"""
function sample(b::QuafuBackend, c::Circuit;
                shots::Integer,
                rng::AbstractRNG=b.rng,
                name::Union{AbstractString,Nothing}=nothing,
                task_key::Union{AbstractString,Nothing}=nothing,
                use_query::Bool=false,
                manifest::Union{ManifestStore,Nothing}=b.manifest)
    shots > 0 || throw(ArgumentError("shots must be positive"))
    nbits = _validate_measured_circuit(c)
    qasm = quafu_qasm(c)
    qhash = qasm_digest(qasm)
    key = if task_key !== nothing
        String(task_key)
    elseif name !== nothing
        String(name)
    else
        "qasm_$(first(qhash, 16))_shots$(shots)"
    end
    job_name = name === nothing ? key : String(name)

    if manifest !== nothing
        ent = manifest_entry(manifest, key)
        if ent !== nothing
            _check_entry_identity(key, ent, qhash, shots)
            if get(ent, "status", nothing) == "done" && get(ent, "counts", nothing) !== nothing
                return counts_to_sample_result(ent["counts"], nbits; expected_shots=shots, rng=rng)
            end
        end
    end

    tid = submit(b, qasm; shots=shots, name=job_name, task_key=key, manifest=manifest)
    res_map = collect_tasks(
        b,
        [(key=key, tid=tid, chip=b.chip, qasm=qasm, shots=Int(shots), name=job_name)];
        sweep_interval=b.options.poll_interval,
        use_query=use_query,
        manifest=manifest,
    )
    counts_to_sample_result(res_map[key], nbits; expected_shots=shots, rng=rng)
end

"""
    sample_batch(b::QuafuBackend, circuits; shots, names=nothing, task_keys=nothing,
                 rng=b.rng, use_query=true, sweep_interval=b.options.sweep_interval,
                 manifest=b.manifest) -> Vector{SampleResult}

Concurrently submit (with `b.submit_sem` throttling and manifest deduplication) and
batch-collect a vector of measured circuits, returning one `SampleResult` per circuit.
"""
function sample_batch(b::QuafuBackend, circuits::AbstractVector{<:Circuit};
                      shots::Integer,
                      names::Union{Nothing,AbstractVector{<:AbstractString}}=nothing,
                      task_keys::Union{Nothing,AbstractVector{<:AbstractString}}=nothing,
                      rng::AbstractRNG=b.rng,
                      use_query::Bool=true,
                      sweep_interval::Real=b.options.sweep_interval,
                      manifest::Union{ManifestStore,Nothing}=b.manifest)
    shots > 0 || throw(ArgumentError("shots must be positive"))
    n = length(circuits)
    names === nothing || length(names) == n || throw(DimensionMismatch("names length must match circuits"))
    task_keys === nothing || length(task_keys) == n || throw(DimensionMismatch("task_keys length must match circuits"))
    n == 0 && return SampleResult[]

    nbits_vec = Vector{Int}(undef, n)
    qasms = Vector{String}(undef, n)
    keys = Vector{String}(undef, n)
    jnames = Vector{String}(undef, n)
    for i in 1:n
        nbits_vec[i] = _validate_measured_circuit(circuits[i])
        qasms[i] = quafu_qasm(circuits[i])
        qhash = qasm_digest(qasms[i])
        keys[i] = task_keys !== nothing ? String(task_keys[i]) :
                  names !== nothing ? String(names[i]) :
                  "batch_$(i)_$(first(qhash, 12))_shots$(shots)"
        jnames[i] = names !== nothing ? String(names[i]) : keys[i]
    end

    counts_by_key = Dict{String,Dict{String,Int}}()
    pending_items = NamedTuple[]
    items_lock = ReentrantLock()
    submit_err = Ref{Any}(nothing)

    @sync for i in 1:n
        @async begin
            try
                qhash = qasm_digest(qasms[i])
                if manifest !== nothing
                    ent = manifest_entry(manifest, keys[i])
                    if ent !== nothing
                        _check_entry_identity(keys[i], ent, qhash, shots)
                        if get(ent, "status", nothing) == "done" && get(ent, "counts", nothing) !== nothing
                            lock(items_lock) do
                                counts_by_key[keys[i]] = _normalize_counts(ent["counts"])
                            end
                            return nothing
                        end
                    end
                end
                tid = submit(b, qasms[i]; shots=shots, name=jnames[i], task_key=keys[i], manifest=manifest)
                lock(items_lock) do
                    push!(pending_items, (
                        key=keys[i],
                        tid=tid,
                        chip=b.chip,
                        qasm=qasms[i],
                        shots=Int(shots),
                        name=jnames[i],
                    ))
                end
            catch e
                lock(items_lock) do
                    submit_err[] === nothing && (submit_err[] = e)
                end
            end
        end
    end
    submit_err[] !== nothing && throw(submit_err[])

    if !isempty(pending_items)
        collected = collect_tasks(b, pending_items;
                                  sweep_interval=sweep_interval,
                                  use_query=use_query,
                                  manifest=manifest)
        merge!(counts_by_key, collected)
    end

    [counts_to_sample_result(counts_by_key[keys[i]], nbits_vec[i]; expected_shots=shots, rng=rng)
     for i in 1:n]
end
