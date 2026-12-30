"""
    load_manifest(path) -> Union{Dict{String,Any},Nothing}

Load a Quafu manifest JSON file if it exists, or return `nothing`.
"""
function load_manifest(path::AbstractString)
    isfile(path) || return nothing
    raw = read(path, String)
    isempty(strip(raw)) && throw(QuafuManifestError("manifest file is empty: $path"))
    parsed = try
        _json_to_plain(JSON3.read(raw))
    catch e
        throw(QuafuManifestError("corrupt manifest JSON at $path: $(sprint(showerror, e))"))
    end
    parsed isa Dict{String,Any} ||
        throw(QuafuManifestError("manifest root must be a JSON object: $path"))
    parsed
end

"""
    atomic_save_manifest(path, data)

Atomically write a manifest JSON file via a unique temporary file and rename (`mv`).
"""
function atomic_save_manifest(path::AbstractString, data::AbstractDict)
    dir = dirname(abspath(path))
    mkpath(dir)
    tmp = "$(path).tmp.$(getpid()).$(objectid(current_task())).$(rand(UInt32))"
    open(tmp, "w") do io
        write(io, JSON3.write(data))
        flush(io)
    end
    mv(tmp, path; force=true)
    path
end

"""Rename an incompatible manifest to a timestamped backup path without deleting it."""
function backup_incompatible(path::AbstractString)::String
    stamp = Dates.format(Dates.now(), dateformat"yyyymmdd_HHMMSS")
    base, ext = splitext(path)
    bak = "$(base).bak_$(stamp)$(isempty(ext) ? ".json" : ext)"
    n = 1
    while ispath(bak)
        bak = "$(base).bak_$(stamp)_$(n)$(isempty(ext) ? ".json" : ext)"
        n += 1
    end
    mv(path, bak)
    bak
end

"""Build a manifest `meta` dictionary for compatibility checking across runs."""
function manifest_meta(; name::AbstractString, chip::AbstractString, base_url::AbstractString,
                       options::QuafuOptions, extra::AbstractDict=Dict{String,Any}())
    Dict{String,Any}(
        "name" => String(name),
        "chip" => String(chip),
        "base_url" => String(base_url),
        "compiler" => options.compiler,
        "correct" => options.correct,
        "open_dd" => options.open_dd,
        "target_qubits" => copy(options.target_qubits),
        "extra" => _json_to_plain(extra),
    )
end

"""Return true if `manifest` matches the expected `meta` dictionary."""
function is_manifest_compatible(manifest, meta::AbstractDict)::Bool
    manifest isa AbstractDict || return false
    haskey(manifest, "meta") && haskey(manifest, "tasks") || return false
    manifest["meta"] == meta && manifest["tasks"] isa AbstractDict
end

const _FLOCK_EX = Cint(2)
const _FLOCK_NB = Cint(4)
const _FLOCK_UN = Cint(8)

function _flock_acquire(lock_path::AbstractString; blocking::Bool=true)::Union{IOStream,Nothing}
    Sys.isunix() || return nothing
    dir = dirname(abspath(lock_path))
    mkpath(dir)
    io = open(lock_path, "a+")
    try
        op = blocking ? _FLOCK_EX : (_FLOCK_EX | _FLOCK_NB)
        ret = ccall(:flock, Cint, (RawFD, Cint), fd(io), op)
        if ret != 0
            err = Libc.errno()
            close(io)
            if !blocking && (err == Libc.EAGAIN || err == (Sys.isapple() ? Cint(35) : Cint(11)))
                throw(QuafuManifestError("manifest lock busy: $lock_path"))
            end
            throw(QuafuManifestError("failed to acquire manifest lock $lock_path (errno=$err: $(Libc.strerror(err)))"))
        end
        return io
    catch
        isopen(io) && close(io)
        rethrow()
    end
end

function _flock_release!(io::Union{IOStream,Nothing})
    io === nothing && return nothing
    try
        ccall(:flock, Cint, (RawFD, Cint), fd(io), _FLOCK_UN)
    finally
        isopen(io) && close(io)
    end
    return nothing
end

"""
    with_manifest_lock(f, path::AbstractString; blocking=true)

Execute `f()` while holding an advisory cross-process `flock` on `path`.
On non-Unix platforms this is a no-op fallback. Always releases the lock in `finally`.
"""
function with_manifest_lock(f::Function, lock_path::AbstractString; blocking::Bool=true)
    io = _flock_acquire(lock_path; blocking=blocking)
    try
        return f()
    finally
        _flock_release!(io)
    end
end

"""
    ManifestStore(path, meta; on_mismatch=:error, file_lock=true)

Thread-safe and cross-process-safe persistent manifest storing submitted `tid`s,
retry histories, QASM hashes, and collected `counts` so interrupted runs recover
without duplicate submission.

`on_mismatch` controls behavior when an existing manifest has incompatible `meta`:
- `:error` (default): throw `QuafuManifestError`
- `:backup`: rename the old manifest to a timestamped `.bak_*.json` file and start fresh

When `file_lock=true` (default), disk initialization and mutations acquire a sidecar
advisory `flock` (`\$(path).lock`) on Unix/Linux systems (no-op on non-Unix).
"""
mutable struct ManifestStore
    path::String
    meta::Dict{String,Any}
    data::Dict{String,Any}
    lock::ReentrantLock
    backup_path::Union{String,Nothing}
    file_lock::Bool
    lock_path::String
    flock_depth::Int
    flock_io::Union{IOStream,Nothing}
end

function ManifestStore(path::AbstractString, meta::AbstractDict;
                       on_mismatch::Symbol=:error, file_lock::Bool=true)
    on_mismatch in (:error, :backup) ||
        throw(ArgumentError("on_mismatch must be :error or :backup"))
    meta_plain = _json_to_plain(meta)::Dict{String,Any}
    lock_path = String(path) * ".lock"
    init_fn = function ()
        existing = load_manifest(path)
        backup_path = nothing
        if existing === nothing
            data = Dict{String,Any}(
                "meta" => meta_plain,
                "tasks" => Dict{String,Any}(),
            )
        elseif is_manifest_compatible(existing, meta_plain)
            data = existing
        elseif on_mismatch === :backup
            backup_path = backup_incompatible(path)
            data = Dict{String,Any}(
                "meta" => meta_plain,
                "tasks" => Dict{String,Any}(),
            )
        else
            throw(QuafuManifestError("manifest meta mismatch at $path; pass on_mismatch=:backup or use a new manifest path"))
        end
        return (data, backup_path)
    end
    data, backup_path = file_lock ? with_manifest_lock(init_fn, lock_path) : init_fn()
    ManifestStore(String(path), meta_plain, data, ReentrantLock(), backup_path,
                  file_lock, lock_path, 0, nothing)
end

"""
    with_manifest_lock(f, store::ManifestStore; blocking=true)

Execute `f()` while holding `store.lock` and, if `store.file_lock` is enabled,
the sidecar advisory `flock` on `store.lock_path`. Reentrant within the same
task/store instance (nested calls never deadlock).
"""
function with_manifest_lock(f::Function, store::ManifestStore; blocking::Bool=true)
    lock(store.lock) do
        if !store.file_lock || !Sys.isunix()
            return f()
        end
        if store.flock_depth == 0
            store.flock_io = _flock_acquire(store.lock_path; blocking=blocking)
        end
        store.flock_depth += 1
        try
            return f()
        finally
            store.flock_depth -= 1
            if store.flock_depth == 0
                io = store.flock_io
                store.flock_io = nothing
                _flock_release!(io)
            end
        end
    end
end

function _manifest_now_str()
    Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")
end

function _save_locked!(store::ManifestStore)
    atomic_save_manifest(store.path, store.data)
end

function _check_entry_identity(task_key::AbstractString, entry::AbstractDict,
                               qasm_hash::AbstractString, shots::Integer)
    if haskey(entry, "qasm_sha256") && entry["qasm_sha256"] !== nothing &&
       entry["qasm_sha256"] != qasm_hash
        throw(QuafuManifestError("task '$task_key' already exists in manifest with different circuit QASM"))
    end
    if haskey(entry, "shots") && entry["shots"] !== nothing &&
       Int(entry["shots"]) != Int(shots)
        throw(QuafuManifestError("task '$task_key' already exists in manifest with shots=$(entry["shots"]) != $shots"))
    end
end

"""Look up a task entry by key (returns a shallow copy or `nothing`)."""
function manifest_entry(store::ManifestStore, task_key::AbstractString)
    lock(store.lock) do
        tasks = store.data["tasks"]
        haskey(tasks, task_key) ? deepcopy(tasks[task_key]) : nothing
    end
end

"""
    manifest_begin_submit!(store, task_key, qasm_hash, shots) -> NamedTuple

Atomically inspect and reserve a task before calling `POST /task/run/`:
- `(:done, counts)` if already completed (skip network entirely)
- `(:submitted, tid)` if already submitted (skip submit, resume polling)
- `(:submit, nothing)` if newly reserved as `"submitting"`
- throws `QuafuManifestError` if previously left in `"submitting"` (ambiguous prior POST)
  or if `qasm_hash`/`shots` conflict with an existing entry.
"""
function manifest_begin_submit!(store::ManifestStore, task_key::AbstractString,
                                qasm_hash::AbstractString, shots::Integer)
    with_manifest_lock(store) do
        tasks = store.data["tasks"]
        if haskey(tasks, task_key)
            entry = tasks[task_key]
            _check_entry_identity(task_key, entry, qasm_hash, shots)
            st = get(entry, "status", nothing)
            if st == "done" && get(entry, "counts", nothing) !== nothing
                return (action=:done, value=_normalize_counts(entry["counts"]))
            elseif st == "submitted" && get(entry, "tid", nothing) !== nothing
                return (action=:submitted, value=Int64(entry["tid"]))
            elseif st == "submitting"
                throw(QuafuManifestError(
                    "task '$task_key' is in ambiguous 'submitting' state in manifest; " *
                    "verify on cloud before clearing to avoid duplicate submission"
                ))
            end
        end
        prev_history = haskey(tasks, task_key) ? Any[tasks[task_key]["history"]...] : Any[]
        tasks[String(task_key)] = Dict{String,Any}(
            "tid" => nothing,
            "history" => prev_history,
            "status" => "submitting",
            "shots" => Int(shots),
            "qasm_sha256" => String(qasm_hash),
            "counts" => nothing,
            "error" => nothing,
            "updated_at" => _manifest_now_str(),
        )
        _save_locked!(store)
        return (action=:submit, value=nothing)
    end
end

"""Record a successfully submitted `tid` and persist immediately."""
function manifest_record_submitted!(store::ManifestStore, task_key::AbstractString,
                                    tid::Integer, qasm_hash::AbstractString, shots::Integer)
    tid64 = Int64(tid)
    with_manifest_lock(store) do
        tasks = store.data["tasks"]
        if haskey(tasks, task_key)
            entry = tasks[task_key]
            _check_entry_identity(task_key, entry, qasm_hash, shots)
            history = Any[get(entry, "history", Any[])...]
            tid64 in history || push!(history, tid64)
            entry["tid"] = tid64
            entry["history"] = history
            entry["status"] = "submitted"
            entry["shots"] = Int(shots)
            entry["qasm_sha256"] = String(qasm_hash)
            entry["error"] = nothing
            entry["updated_at"] = _manifest_now_str()
        else
            tasks[String(task_key)] = Dict{String,Any}(
                "tid" => tid64,
                "history" => Any[tid64],
                "status" => "submitted",
                "shots" => Int(shots),
                "qasm_sha256" => String(qasm_hash),
                "counts" => nothing,
                "error" => nothing,
                "updated_at" => _manifest_now_str(),
            )
        end
        _save_locked!(store)
    end
    tid64
end

"""Record a definite failed submission (e.g. rejected/no tid created) so it may be retried later."""
function manifest_record_submit_failed!(store::ManifestStore, task_key::AbstractString, err_msg::AbstractString;
                                        ambiguous::Bool=false)
    with_manifest_lock(store) do
        tasks = store.data["tasks"]
        haskey(tasks, task_key) || return nothing
        entry = tasks[task_key]
        # Never overwrite an already-submitted or done task.
        get(entry, "status", nothing) in ("done", "submitted") && return nothing
        entry["status"] = ambiguous ? "submitting" : "failed"
        entry["error"] = String(err_msg)
        entry["updated_at"] = _manifest_now_str()
        _save_locked!(store)
    end
    nothing
end

"""Record collected `counts` and mark the task `"done"` immediately on disk."""
function manifest_record_done!(store::ManifestStore, task_key::AbstractString,
                               counts::AbstractDict)
    norm = _normalize_counts(counts)
    with_manifest_lock(store) do
        tasks = store.data["tasks"]
        entry = get!(tasks, String(task_key)) do
            Dict{String,Any}(
                "tid" => nothing,
                "history" => Any[],
                "shots" => isempty(norm) ? 0 : sum(values(norm)),
                "qasm_sha256" => nothing,
            )
        end
        entry["status"] = "done"
        entry["counts"] = norm
        entry["error"] = nothing
        entry["updated_at"] = _manifest_now_str()
        _save_locked!(store)
    end
    norm
end

"""Record a terminal collection failure without overwriting an already-done entry."""
function manifest_record_failed!(store::ManifestStore, task_key::AbstractString,
                                 err_msg::AbstractString; deterministic::Bool=false)
    with_manifest_lock(store) do
        tasks = store.data["tasks"]
        entry = get!(tasks, String(task_key)) do
            Dict{String,Any}(
                "tid" => nothing,
                "history" => Any[],
                "shots" => nothing,
                "qasm_sha256" => nothing,
            )
        end
        get(entry, "status", nothing) == "done" && return nothing
        entry["status"] = "failed"
        entry["error"] = String(err_msg)
        entry["deterministic"] = deterministic
        entry["updated_at"] = _manifest_now_str()
        _save_locked!(store)
    end
    nothing
end

"""Return `(task_key, tid)` pairs currently in `"submitted"` state for recovery."""
function pending_tids(store::ManifestStore)::Vector{Tuple{String,Int64}}
    lock(store.lock) do
        _pending_tids_from_dict(store.data)
    end
end

function pending_tids(path::AbstractString)::Vector{Tuple{String,Int64}}
    m = load_manifest(path)
    m === nothing ? Tuple{String,Int64}[] : _pending_tids_from_dict(m)
end

function _pending_tids_from_dict(m::AbstractDict)::Vector{Tuple{String,Int64}}
    out = Tuple{String,Int64}[]
    tasks = get(m, "tasks", Dict{String,Any}())
    for (k, entry) in tasks
        if entry isa AbstractDict && get(entry, "status", nothing) == "submitted" &&
           get(entry, "tid", nothing) !== nothing
            push!(out, (String(k), Int64(entry["tid"])))
        end
    end
    sort!(out; by=first)
    out
end
