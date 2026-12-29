# Histogram NPZ I/O (hist-v1 format).

export import_hist_group, import_hist_pair

"""Verify that the NPZ dictionary is hist-v1."""
function _check_hist_format(group_data, filepath)
    @assert haskey(group_data, "measurement_hist_keys") "$filepath is not hist-v1: missing measurement_hist_keys."
    if haskey(group_data, "format_version")
        @assert Int(group_data["format_version"][]) == 1 "$filepath format_version must be 1."
    end
end

"""Parse per-setting histogram arrays with the given prefix (\"measurement_\", \"trivial_\", \"trivial_plain_\")."""
function _parse_hist_prefix(group_data, prefix, N)
    kc = prefix * "hist_keys"
    cc = prefix * "hist_counts"
    oc = prefix * "hist_offsets"
    (haskey(group_data, kc) && haskey(group_data, cc) && haskey(group_data, oc)) || return nothing
    keys = Vector{UInt64}(vec(group_data[kc]))
    counts = Vector{Int64}(vec(group_data[cc]))
    offsets = Vector{Int64}(vec(group_data[oc]))
    NU = length(offsets) - 1
    @assert NU >= 1 && offsets[1] == 0 "invalid hist_offsets"
    slices = [(keys[offsets[s]+1:offsets[s+1]], counts[offsets[s]+1:offsets[s+1]]) for s in 1:NU]
    nms = [sum(c) for (_, c) in slices]
    @assert all(==(nms[1]), nms) "per-setting shot counts must be equal"
    per = [HistData(k, c, nms[1], N) for (k, c) in slices]
    return per, nms[1], NU
end

"""Build `(hgroup, htrivial, hplain, N, NU, NM)` from a loaded NPZ dict."""
function _read_hist_groups(group_data, permuted_order)
    settings = ComplexF64.(group_data["measurement_settings"])
    NU_file, N = size(settings, 1), size(settings, 2)
    perm = isnothing(permuted_order) ? collect(1:N) : collect(Int, permuted_order)
    @assert sort(perm) == collect(1:N) "permuted_order must be a permutation of 1:N"
    main = _parse_hist_prefix(group_data, "measurement_", N)
    @assert !isnothing(main) && main[3] == NU_file "main hist missing or setting count mismatch"
    main_per, NM, NU = main
    t = _parse_hist_prefix(group_data, "trivial_", N)
    p = _parse_hist_prefix(group_data, "trivial_plain_", N)
    if !isnothing(t)
        @assert t[3] == NU && t[2] == NM "trivial hist NU/NM mismatch with main data"
    end
    if !isnothing(p)
        @assert p[3] == NU && p[2] == NM "trivial_plain hist NU/NM mismatch with main data"
    end

    function permute_one(per, set)
        ms = map(per) do d
            pkeys = permute_hist_keys(d.keys, perm, N)
            if issorted(pkeys)
                HistData(pkeys, d.counts, d.nm, N)
            else
                ord = sortperm(pkeys)
                HistData(pkeys[ord], d.counts[ord], d.nm, N)
            end
        end
        HistGroup(ms, set, N, NU, NM)
    end

    hgroup = permute_one(main_per, settings[:, perm, :, :])
    htrivial = isnothing(t) ? nothing :
        permute_one(t[1], ComplexF64.(group_data["trivial_measurement_settings"])[:, perm, :, :])
    hplain = isnothing(p) ? nothing :
        permute_one(p[1], ComplexF64.(group_data["trivial_measurement_settings"])[:, perm, :, :])
    return hgroup, htrivial, hplain, N, NU, NM
end

"""
    import_hist_group(filepath::AbstractString; permuted_order=nothing) -> (hgroup, htrivial, hplain)

Load a hist-v1 `.npz` file into `(hgroup, htrivial, hplain)` `HistGroup`s
(`nothing` for missing optional calibration keys).
"""
function import_hist_group(filepath::AbstractString; permuted_order=nothing)
    group_data = npzread(String(filepath))
    _check_hist_format(group_data, filepath)
    hgroup, htrivial, hplain, _, _, _ = _read_hist_groups(group_data, permuted_order)
    return hgroup, htrivial, hplain
end

"""
    import_hist_pair(filepath1::AbstractString, filepath2::AbstractString; permuted_order=nothing)
        -> (h1, h2, ht1, ht2, hp1)

Load a paired set of hist-v1 `.npz` files (used for `Z_T` Hamming estimation)
sharing the same `permuted_order` and verifying matching `(N, NU, NM)`.
"""
function import_hist_pair(
    filepath1::AbstractString,
    filepath2::AbstractString;
    permuted_order=nothing,
)
    h1, ht1, hp1 = import_hist_group(filepath1; permuted_order)
    h2, ht2, _ = import_hist_group(filepath2; permuted_order)
    @assert h1.N == h2.N "qubit counts must match between paired experiments"
    @assert h1.NU == h2.NU "setting counts must match between paired experiments"
    @assert h1.NM == h2.NM "shot counts per setting must match between paired experiments"
    return h1, h2, ht1, ht2, hp1
end
