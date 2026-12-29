"""
    TopologyCache(; cache_dir=nothing, throttle_interval=60.0)

In-memory and optional on-disk cache with fetch throttling for chip topology snapshots
(`qubits_info`, `couplers_info`, `priority_qubits`, `calibration_time`).
"""
mutable struct TopologyCache
    cache_dir::Union{String,Nothing}
    throttle_interval::Float64
    last_fetch::Dict{String,Float64}
    memory::Dict{String,Dict{String,Any}}
    lock::ReentrantLock
end

function TopologyCache(; cache_dir::Union{AbstractString,Nothing}=nothing,
                       throttle_interval::Real=60.0)
    throttle_interval >= 0 && isfinite(throttle_interval) ||
        throw(ArgumentError("throttle_interval must be non-negative and finite"))
    TopologyCache(
        cache_dir === nothing ? nothing : String(cache_dir),
        Float64(throttle_interval),
        Dict{String,Float64}(),
        Dict{String,Dict{String,Any}}(),
        ReentrantLock(),
    )
end

function _safe_calib_stamp(ts::AbstractString)
    join([isletter(c) || isdigit(c) ? c : '_' for c in ts])
end

function _topology_cache_path(cache_dir::AbstractString, chip::AbstractString, calibration_time::AbstractString)
    joinpath(cache_dir, "$(chip)_$(_safe_calib_stamp(calibration_time)).json")
end

function _load_cached_topology(cache::TopologyCache, chip::AbstractString)
    lock(cache.lock) do
        if haskey(cache.memory, chip)
            return deepcopy(cache.memory[chip])
        end
        cache.cache_dir === nothing && return nothing
        isdir(cache.cache_dir) || return nothing
        prefix = "$(chip)_"
        cands = sort!(filter(f -> startswith(f, prefix) && endswith(f, ".json"), readdir(cache.cache_dir)))
        isempty(cands) && return nothing
        path = joinpath(cache.cache_dir, last(cands))
        parsed = _json_to_plain(JSON3.read(read(path, String)))
        parsed isa Dict{String,Any} && haskey(parsed, "qubits_info") || return nothing
        cache.memory[String(chip)] = parsed
        return deepcopy(parsed)
    end
end

function _store_cached_topology!(cache::TopologyCache, chip::AbstractString, info::Dict{String,Any})
    lock(cache.lock) do
        cache.memory[String(chip)] = deepcopy(info)
        cache.last_fetch[String(chip)] = time()
        if cache.cache_dir !== nothing
            mkpath(cache.cache_dir)
            ts = string(get(info, "calibration_time", "unknown"))
            path = _topology_cache_path(cache.cache_dir, chip, ts)
            tmp = "$(path).tmp.$(getpid()).$(rand(UInt32))"
            open(tmp, "w") do io
                write(io, JSON3.write(info))
                flush(io)
            end
            mv(tmp, path; force=true)
        end
    end
    info
end

"""Return usable coupler edges (`fidelity > 0`) keyed by `(min(a,b), max(a,b))`."""
function usable_edges(info::AbstractDict)::Dict{Tuple{Int,Int},Float64}
    edges = Dict{Tuple{Int,Int},Float64}()
    couplers = get(info, "couplers_info", Dict{String,Any}())
    for c in values(couplers)
        c isa AbstractDict || continue
        qs = get(c, "qubits_index", nothing)
        qs !== nothing && length(qs) == 2 || continue
        f = get(c, "fidelity", 0)
        f === nothing && continue
        fv = Float64(f)
        if fv > 0
            a, b = Int(qs[1]), Int(qs[2])
            edges[(min(a, b), max(a, b))] = fv
        end
    end
    edges
end

"""Return the first recommended chain of the given length from `priority_qubits`, or `nothing`."""
function priority_seed(info::AbstractDict, len::Integer)::Union{Vector{Int},Nothing}
    for cand in get(info, "priority_qubits", Any[])
        if length(cand) == len
            return Int[Int(x) for x in cand]
        end
    end
    nothing
end
