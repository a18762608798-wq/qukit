# High-level Hamming and Shadow estimators for purity, reflect, Z_R, reversal, and Z_T.

export get_reflect_hamming, get_purity_hamming, get_z_r_hamming, get_reversal_hamming, get_z_t_hamming,
       get_reflect_shadow, get_purity_shadow, get_z_r_shadow, get_reversal_shadow, get_z_t_shadow

# ─────────────────────────────────────────────────────────────────────────────
# Hamming estimators
# ─────────────────────────────────────────────────────────────────────────────

"""
    get_reflect_hamming(group::HistGroup; trivial=nothing, is_mitigation=false,
                        is_compute_sem=false, is_show_progress=false)
    get_reflect_hamming(filepath::AbstractString; permuted_order=nothing, ...)
"""
function get_reflect_hamming(
    group::HistGroup;
    trivial=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
)
    u_num = group.NU
    datas = group.measurements
    pairs_num = group.N ÷ 2
    odd_order = [2i - 1 for i in 1:pairs_num]
    even_order = [2i for i in 1:pairs_num]
    if is_mitigation
        @assert !isnothing(trivial) "is_mitigation=true requires a trivial HistGroup"
        xs, ys = get_reflect_xy(trivial, odd_order, even_order)
    end
    reflect_ests = Vector{Float64}(undef, u_num)
    Threads.@threads for u_idx in 1:u_num
        data = datas[u_idx]
        reflect_ests[u_idx] = is_mitigation ?
            get_reflect_robust(data, odd_order, even_order, xs, ys) :
            get_reflect_hamming(data)
    end
    reflect_est = mean(reflect_ests)
    if is_compute_sem
        return reflect_est, std(reflect_ests) / sqrt(u_num)
    end
    return reflect_est
end

function get_reflect_hamming(
    filepath::AbstractString;
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
)
    group, trivial, _ = import_hist_group(filepath; permuted_order)
    return get_reflect_hamming(
        group; trivial, is_mitigation, is_compute_sem, is_show_progress,
    )
end

"""
    get_purity_hamming(group::HistGroup; trivial=nothing, is_mitigation=false,
                       is_compute_sem=false, is_show_progress=false)
    get_purity_hamming(filepath::AbstractString; permuted_order=nothing, ...)
"""
function get_purity_hamming(
    group::HistGroup;
    trivial=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    if is_mitigation && resample_calibration
        @assert !isnothing(trivial) "is_mitigation=true requires a trivial HistGroup"
        est, bias, sem = _joint_purity_hamming_stats(group, trivial)
        val = bias_correct ? (est - bias) : est
        return is_compute_sem ? (val, sem) : val
    end
    if is_mitigation
        @assert !isnothing(trivial) "is_mitigation=true requires a trivial HistGroup"
        xs, ys = get_purity_xy(trivial, 1:group.N)
    end
    u_num = group.NU
    datas = group.measurements
    purity_ests = Vector{Float64}(undef, u_num)
    Threads.@threads for u_idx in 1:u_num
        data = datas[u_idx]
        purity_ests[u_idx] = is_mitigation ?
            get_overlap_robust(data, data, xs, ys; apply_bias_correction=true) :
            get_overlap(data, data; apply_bias_correction=true)
    end
    purity_est = mean(purity_ests)
    if is_compute_sem
        return purity_est, std(purity_ests) / sqrt(u_num)
    end
    return purity_est
end

function get_purity_hamming(
    filepath::AbstractString;
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    group, trivial, _ = import_hist_group(filepath; permuted_order)
    return get_purity_hamming(
        group; trivial, is_mitigation, is_compute_sem, is_show_progress,
        resample_calibration, bias_correct,
    )
end

"""
    get_z_r_hamming(group::HistGroup; trivial=nothing, is_mitigation=false,
                    is_compute_sem=false, is_show_progress=false)
    get_z_r_hamming(filepath::AbstractString; permuted_order=nothing, ...)

Returns `z_r` or `(z_r, bias, sem)` when `is_compute_sem=true`.
If `filepath` is a directory, processes sorted `.npz` files and returns `(vals, sems)`.
"""
function get_z_r_hamming(
    group::HistGroup;
    trivial=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    if is_mitigation && resample_calibration
        @assert !isnothing(trivial) "is_mitigation=true requires a trivial HistGroup"
        est, bias, sem = _joint_zr_hamming_stats(group, trivial)
        val = bias_correct ? (est - bias) : est
        return is_compute_sem ? (val, bias, sem) : val
    end
    pairs_num = group.N ÷ 2
    odd_order = [2i - 1 for i in 1:pairs_num]
    even_order = [2i for i in 1:pairs_num]
    odd_group = reduce_to_subsystem(group, odd_order)
    even_group = reduce_to_subsystem(group, even_order)
    if is_mitigation
        @assert !isnothing(trivial) "is_mitigation=true requires a trivial HistGroup"
        rxs, rys = get_reflect_xy(trivial, odd_order, even_order)
        oxs, oys = get_purity_xy(trivial, odd_order)
        exs, eys = get_purity_xy(trivial, even_order)
    end

    u_num = group.NU
    datas = group.measurements
    odd_datas = odd_group.measurements
    even_datas = even_group.measurements
    reflect_ests = Vector{Float64}(undef, u_num)
    odd_ests = Vector{Float64}(undef, u_num)
    even_ests = Vector{Float64}(undef, u_num)

    Threads.@threads for u_idx in 1:u_num
        if is_mitigation
            reflect_ests[u_idx] = get_reflect_robust(datas[u_idx], odd_order, even_order, rxs, rys)
            odd_ests[u_idx] = get_overlap_robust(odd_datas[u_idx], odd_datas[u_idx], oxs, oys; apply_bias_correction=true)
            even_ests[u_idx] = get_overlap_robust(even_datas[u_idx], even_datas[u_idx], exs, eys; apply_bias_correction=true)
        else
            reflect_ests[u_idx] = get_reflect_hamming(datas[u_idx])
            odd_ests[u_idx] = get_overlap(odd_datas[u_idx], odd_datas[u_idx]; apply_bias_correction=true)
            even_ests[u_idx] = get_overlap(even_datas[u_idx], even_datas[u_idx]; apply_bias_correction=true)
        end
    end

    z_r_est, z_r_loos = _get_z_r_loos_hamming(reflect_ests, odd_ests, even_ests)
    if is_compute_sem || bias_correct
        sem = sqrt((u_num - 1)^2 / u_num * var(z_r_loos))
        z_r_jack = u_num * z_r_est - (u_num - 1) * mean(z_r_loos)
        bias = z_r_est - z_r_jack
        val = bias_correct ? z_r_jack : z_r_est
        return is_compute_sem ? (val, bias, sem) : val
    end
    return z_r_est
end

function get_z_r_hamming(
    filepath::AbstractString;
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    path = String(filepath)
    if isdir(path)
        files = sort(filter(f -> endswith(f, ".npz"), readdir(path; join=true)))
        @assert !isempty(files) "no .npz files found in $path"
        vals = Vector{Float64}(undef, length(files))
        sems = Vector{Float64}(undef, length(files))
        for (i, f) in enumerate(files)
            v, _, s = get_z_r_hamming(
                f; permuted_order, is_mitigation, is_compute_sem=true, is_show_progress,
                resample_calibration, bias_correct,
            )
            vals[i], sems[i] = v, s
        end
        return vals, sems
    end
    group, trivial, _ = import_hist_group(path; permuted_order)
    return get_z_r_hamming(
        group; trivial, is_mitigation, is_compute_sem, is_show_progress,
        resample_calibration, bias_correct,
    )
end

"""
    get_reversal_hamming(group1::HistGroup, group2::HistGroup; trivial1=nothing, trivial2=nothing,
                         is_mitigation=false, is_compute_sem=false, is_show_progress=false)
    get_reversal_hamming(filepath1::AbstractString, filepath2::AbstractString; ...)
"""
function get_reversal_hamming(
    group1::HistGroup,
    group2::HistGroup;
    trivial1=nothing,
    trivial2=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
)
    @assert group1.N == group2.N "qubit counts must match between paired experiments"
    @assert group1.NU == group2.NU "setting counts must match between paired experiments"
    if is_mitigation
        @assert !isnothing(trivial1) && !isnothing(trivial2) "is_mitigation=true requires trivial1 and trivial2"
        xs, ys = get_cross_xy(trivial1, trivial2, 1:group1.N)
    end
    u_num = group1.NU
    datas1 = group1.measurements
    datas2 = group2.measurements
    zt_ests = Vector{Float64}(undef, u_num)
    Threads.@threads for u_idx in 1:u_num
        zt_ests[u_idx] = is_mitigation ?
            get_overlap_robust(datas1[u_idx], datas2[u_idx], xs, ys; apply_bias_correction=false) :
            get_reversal_hamming(datas1[u_idx], datas2[u_idx])
    end
    zt_est = mean(zt_ests)
    if is_compute_sem
        return zt_est, std(zt_ests) / sqrt(u_num)
    end
    return zt_est
end

function get_reversal_hamming(
    filepath1::AbstractString,
    filepath2::AbstractString;
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
)
    if is_mitigation
        group1, group2, _, trivial2, plain1 = import_hist_pair(
            filepath1, filepath2; permuted_order,
        )
        return get_reversal_hamming(
            group1, group2;
            trivial1=plain1, trivial2, is_mitigation, is_compute_sem, is_show_progress,
        )
    end
    group1, group2, _, _, _ = import_hist_pair(filepath1, filepath2; permuted_order)
    return get_reversal_hamming(
        group1, group2; is_mitigation, is_compute_sem, is_show_progress,
    )
end

"""
    get_z_t_hamming(group1::HistGroup, group2::HistGroup; trivial1=nothing, trivial2=nothing,
                    is_mitigation=false, is_compute_sem=false, is_show_progress=false)
    get_z_t_hamming(filepath1::AbstractString, filepath2::AbstractString=""; ...)

Returns `z_t` or `(z_t, bias, sem)` when `is_compute_sem=true`.
If `filepath1` is a directory, pairs sorted `*exp1*.npz` / `*exp2*.npz` files and returns `(vals, sems)`.
"""
function get_z_t_hamming(
    group1::HistGroup,
    group2::HistGroup;
    trivial1=nothing,
    trivial2=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    @assert group1.N == group2.N "qubit counts must match between paired experiments"
    @assert group1.NU == group2.NU "setting counts must match between paired experiments"
    if is_mitigation && resample_calibration
        @assert !isnothing(trivial1) && !isnothing(trivial2) "is_mitigation=true requires trivial1 and trivial2"
        est, bias, sem = _joint_zt_hamming_stats(group1, group2, trivial1, trivial2)
        val = bias_correct ? (est - bias) : est
        return is_compute_sem ? (val, bias, sem) : val
    end
    pairs_num = group1.N ÷ 2
    odd_order = [2i - 1 for i in 1:pairs_num]
    even_order = [2i for i in 1:pairs_num]
    odd_group1 = reduce_to_subsystem(group1, odd_order)
    even_group1 = reduce_to_subsystem(group1, even_order)
    odd_group2 = reduce_to_subsystem(group2, odd_order)
    even_group2 = reduce_to_subsystem(group2, even_order)
    if is_mitigation
        @assert !isnothing(trivial1) && !isnothing(trivial2) "is_mitigation=true requires trivial1 and trivial2"
        zxs, zys = get_cross_xy(trivial1, trivial2, 1:group1.N)
        oxs1, oys1 = get_purity_xy(trivial1, odd_order)
        exs1, eys1 = get_purity_xy(trivial1, even_order)
        oxs2, oys2 = get_purity_xy(trivial2, odd_order)
        exs2, eys2 = get_purity_xy(trivial2, even_order)
    end

    u_num = group1.NU
    datas1 = group1.measurements
    datas2 = group2.measurements
    odd_datas1 = odd_group1.measurements
    even_datas1 = even_group1.measurements
    odd_datas2 = odd_group2.measurements
    even_datas2 = even_group2.measurements
    zt_ests = Vector{Float64}(undef, u_num)
    odd_ests = Vector{Float64}(undef, u_num)
    even_ests = Vector{Float64}(undef, u_num)

    Threads.@threads for u_idx in 1:u_num
        if is_mitigation
            zt_ests[u_idx] = get_overlap_robust(datas1[u_idx], datas2[u_idx], zxs, zys; apply_bias_correction=false)
            odd_ests[u_idx] = (
                get_overlap_robust(odd_datas1[u_idx], odd_datas1[u_idx], oxs1, oys1; apply_bias_correction=true) +
                get_overlap_robust(odd_datas2[u_idx], odd_datas2[u_idx], oxs2, oys2; apply_bias_correction=true)
            ) / 2
            even_ests[u_idx] = (
                get_overlap_robust(even_datas1[u_idx], even_datas1[u_idx], exs1, eys1; apply_bias_correction=true) +
                get_overlap_robust(even_datas2[u_idx], even_datas2[u_idx], exs2, eys2; apply_bias_correction=true)
            ) / 2
        else
            zt_ests[u_idx] = get_reversal_hamming(datas1[u_idx], datas2[u_idx])
            odd_ests[u_idx] = (
                get_overlap(odd_datas1[u_idx], odd_datas1[u_idx]; apply_bias_correction=true) +
                get_overlap(odd_datas2[u_idx], odd_datas2[u_idx]; apply_bias_correction=true)
            ) / 2
            even_ests[u_idx] = (
                get_overlap(even_datas1[u_idx], even_datas1[u_idx]; apply_bias_correction=true) +
                get_overlap(even_datas2[u_idx], even_datas2[u_idx]; apply_bias_correction=true)
            ) / 2
        end
    end

    z_t_est, z_t_loos = _get_z_t_loos_hamming(zt_ests, odd_ests, even_ests)
    if is_compute_sem || bias_correct
        sem = sqrt((u_num - 1)^2 / u_num * var(z_t_loos))
        z_t_jack = u_num * z_t_est - (u_num - 1) * mean(z_t_loos)
        bias = z_t_est - z_t_jack
        val = bias_correct ? z_t_jack : z_t_est
        return is_compute_sem ? (val, bias, sem) : val
    end
    return z_t_est
end

function get_z_t_hamming(
    filepath1::AbstractString,
    filepath2::AbstractString="";
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    path1 = String(filepath1)
    if isdir(path1)
        all_files = sort(filter(f -> endswith(f, ".npz"), readdir(path1; join=true)))
        files1 = filter(f -> occursin("exp1", basename(f)), all_files)
        files2 = filter(f -> occursin("exp2", basename(f)), all_files)
        @assert !isempty(files1) && length(files1) == length(files2) "paired exp1/exp2 file counts mismatch or empty in $path1"
        @assert all(replace(basename(a), "exp1" => "exp2") == basename(b) for (a, b) in zip(files1, files2)) "exp1/exp2 filenames must match 1-to-1"
        vals = Vector{Float64}(undef, length(files1))
        sems = Vector{Float64}(undef, length(files1))
        for (i, (a, b)) in enumerate(zip(files1, files2))
            v, _, s = get_z_t_hamming(
                a, b; permuted_order, is_mitigation, is_compute_sem=true, is_show_progress,
                resample_calibration, bias_correct,
            )
            vals[i], sems[i] = v, s
        end
        return vals, sems
    end
    if is_mitigation
        group1, group2, _, trivial2, plain1 = import_hist_pair(
            path1, filepath2; permuted_order,
        )
        return get_z_t_hamming(
            group1, group2;
            trivial1=plain1, trivial2, is_mitigation, is_compute_sem, is_show_progress,
            resample_calibration, bias_correct,
        )
    end
    group1, group2, _, _, _ = import_hist_pair(path1, filepath2; permuted_order)
    return get_z_t_hamming(
        group1, group2; is_mitigation, is_compute_sem, is_show_progress,
        resample_calibration, bias_correct,
    )
end

# ─────────────────────────────────────────────────────────────────────────────
# Shadow estimators (primary signatures without site_indices ξ, plus compat overloads)
# ─────────────────────────────────────────────────────────────────────────────

"""
    get_reflect_shadow(hgroup::HistGroup, G=nothing; is_compute_sem=false, is_show_progress=false)
    get_reflect_shadow(hgroup::HistGroup, ξ::AbstractVector, G=nothing; ...)   # compat
    get_reflect_shadow(filepath::AbstractString; permuted_order=nothing, is_mitigation=false, ...)
"""
function get_reflect_shadow(
    hgroup::HistGroup,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
)
    n_site = hgroup.N
    permuted_G = isnothing(G) ? ones(Float64, n_site) : Float64.(G)
    shadows = get_dense_shadows(hgroup; G=permuted_G)
    adjacent_swap_op = create_adjacent_swap_op(n_site)
    if is_compute_sem
        exps = [real(get_expect_shadow(adjacent_swap_op, sh)) for sh in shadows]
        return mean(exps), std(exps) / sqrt(length(exps))
    end
    combined = sum(sh.rho for sh in shadows) / length(shadows)
    return real(get_expect_shadow(adjacent_swap_op, Shadow(combined, n_site)))
end

get_reflect_shadow(
    hgroup::HistGroup,
    ::AbstractVector,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    kwargs...,
) = get_reflect_shadow(hgroup, G; kwargs...)

get_reflect_shadow(
    hgroup::HistGroup,
    ::Nothing,
    G::Union{Nothing,AbstractVector{<:Real}};
    kwargs...,
) = get_reflect_shadow(hgroup, G; kwargs...)

function get_reflect_shadow(
    filepath::AbstractString;
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
)
    hgroup, htrivial, _ = import_hist_group(filepath; permuted_order)
    @assert !is_mitigation || !isnothing(htrivial) "is_mitigation=true requires trivial hist in npz"
    G = is_mitigation ? modified_get_calibration_vector(htrivial) : nothing
    return get_reflect_shadow(hgroup, G; is_compute_sem, is_show_progress)
end

"""
    get_purity_shadow(hgroup::HistGroup, G=nothing; is_compute_sem=false, is_show_progress=false)
    get_purity_shadow(hgroup::HistGroup, ξ::AbstractVector, G=nothing; ...)   # compat
    get_purity_shadow(filepath::AbstractString; permuted_order=nothing, is_mitigation=false, ...)
"""
function get_purity_shadow(
    hgroup::HistGroup,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    trivial::Union{Nothing,HistGroup}=nothing,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    if resample_calibration
        @assert !isnothing(trivial) "resample_calibration=true requires `trivial::HistGroup`"
        est, bias, sem = _joint_purity_shadow_stats(hgroup, trivial)
        val = bias_correct ? (est - bias) : est
        return is_compute_sem ? (val, sem) : val
    end
    n_site = hgroup.N
    permuted_G = isnothing(G) ? ones(Float64, n_site) : Float64.(G)
    shadows = get_dense_shadows(hgroup; G=permuted_G)
    if is_compute_sem || bias_correct
        purity, bias, sem = modified_get_purity_shadow(
            shadows; is_compute_sem=true, is_show_progress=is_show_progress,
        )
        val = bias_correct ? (purity - bias) : purity
        return is_compute_sem ? (val, sem) : val
    end
    return modified_get_purity_shadow(
        shadows; is_compute_sem=false, is_show_progress=is_show_progress,
    )
end

get_purity_shadow(
    hgroup::HistGroup,
    ::AbstractVector,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    kwargs...,
) = get_purity_shadow(hgroup, G; kwargs...)

get_purity_shadow(
    hgroup::HistGroup,
    ::Nothing,
    G::Union{Nothing,AbstractVector{<:Real}};
    kwargs...,
) = get_purity_shadow(hgroup, G; kwargs...)

function get_purity_shadow(
    filepath::AbstractString;
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    hgroup, htrivial, _ = import_hist_group(filepath; permuted_order)
    @assert !is_mitigation || !isnothing(htrivial) "is_mitigation=true requires trivial hist in npz"
    if is_mitigation && resample_calibration
        return get_purity_shadow(
            hgroup, nothing; trivial=htrivial, is_compute_sem, is_show_progress,
            resample_calibration=true, bias_correct,
        )
    end
    G = is_mitigation ? modified_get_calibration_vector(htrivial) : nothing
    return get_purity_shadow(hgroup, G; is_compute_sem, is_show_progress, bias_correct)
end

"""
    get_z_r_shadow(hgroup::HistGroup, G=nothing; is_compute_sem=false, is_show_progress=false)
    get_z_r_shadow(hgroup::HistGroup, ξ::AbstractVector, G=nothing; ...)   # compat
    get_z_r_shadow(filepath::AbstractString; permuted_order=nothing, is_mitigation=false, ...)

Returns `z_r` or `(z_r, bias, sem)` when `is_compute_sem=true`.
If `filepath` is a directory, processes sorted `.npz` files and returns `(vals, sems)`.
"""
function get_z_r_shadow(
    hgroup::HistGroup,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    trivial::Union{Nothing,HistGroup}=nothing,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    if resample_calibration
        @assert !isnothing(trivial) "resample_calibration=true requires `trivial::HistGroup`"
        (est, bias, sem), _ = _joint_shadow_mbti_stats(hgroup, trivial)
        val = bias_correct ? (est - bias) : est
        return is_compute_sem ? (val, bias, sem) : val
    end
    qubits_num = hgroup.N
    pairs_num = qubits_num ÷ 2
    odd_order = [2i - 1 for i in 1:pairs_num]
    even_order = [2i for i in 1:pairs_num]
    odd_group = reduce_to_subsystem(hgroup, odd_order)
    even_group = reduce_to_subsystem(hgroup, even_order)
    permuted_G = isnothing(G) ? ones(Float64, qubits_num) : Float64.(G)
    shadows = get_dense_shadows(hgroup; G=permuted_G)
    odd_shadows = get_dense_shadows(odd_group; G=permuted_G[odd_order])
    even_shadows = get_dense_shadows(even_group; G=permuted_G[even_order])
    adjacent_swap_op = create_adjacent_swap_op(qubits_num)

    n_ru = length(shadows)
    z_r_est, z_r_loos = _get_z_r_loos_shadow(
        shadows, odd_shadows, even_shadows, adjacent_swap_op, is_show_progress,
    )
    if is_compute_sem || bias_correct
        sem = sqrt((n_ru - 1)^2 / n_ru * var(z_r_loos))
        z_r_jack = n_ru * z_r_est - (n_ru - 1) * mean(z_r_loos)
        bias = z_r_est - z_r_jack
        val = bias_correct ? z_r_jack : z_r_est
        return is_compute_sem ? (val, bias, sem) : val
    end
    return z_r_est
end

get_z_r_shadow(
    hgroup::HistGroup,
    ::AbstractVector,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    kwargs...,
) = get_z_r_shadow(hgroup, G; kwargs...)

get_z_r_shadow(
    hgroup::HistGroup,
    ::Nothing,
    G::Union{Nothing,AbstractVector{<:Real}};
    kwargs...,
) = get_z_r_shadow(hgroup, G; kwargs...)

function get_z_r_shadow(
    filepath::AbstractString;
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    path = String(filepath)
    if isdir(path)
        files = sort(filter(f -> endswith(f, ".npz"), readdir(path; join=true)))
        @assert !isempty(files) "no .npz files found in $path"
        vals = Vector{Float64}(undef, length(files))
        sems = Vector{Float64}(undef, length(files))
        for (i, f) in enumerate(files)
            v, _, s = get_z_r_shadow(
                f; permuted_order, is_mitigation, is_compute_sem=true, is_show_progress,
                resample_calibration, bias_correct,
            )
            vals[i], sems[i] = v, s
        end
        return vals, sems
    end
    hgroup, htrivial, _ = import_hist_group(path; permuted_order)
    @assert !is_mitigation || !isnothing(htrivial) "is_mitigation=true requires trivial hist in npz"
    if is_mitigation && resample_calibration
        return get_z_r_shadow(
            hgroup, nothing; trivial=htrivial, is_compute_sem, is_show_progress,
            resample_calibration=true, bias_correct,
        )
    end
    G = is_mitigation ? modified_get_calibration_vector(htrivial) : nothing
    return get_z_r_shadow(hgroup, G; is_compute_sem, is_show_progress, bias_correct)
end

"""
    get_reversal_shadow(hgroup::HistGroup, G=nothing; is_compute_sem=false, is_show_progress=false)
    get_reversal_shadow(hgroup::HistGroup, ξ::AbstractVector, G=nothing; ...)   # compat
    get_reversal_shadow(filepath::AbstractString; permuted_order=nothing, is_mitigation=false, ...)
"""
function get_reversal_shadow(
    hgroup::HistGroup,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
)
    qubits_num = hgroup.N
    @assert iseven(qubits_num) "bitsnum must be even"
    pairs_num = qubits_num ÷ 2
    odd_order = [2i - 1 for i in 1:pairs_num]
    permuted_G = isnothing(G) ? ones(Float64, qubits_num) : Float64.(G)
    shadows = get_dense_shadows(hgroup; G=permuted_G)
    uT = create_unitary_part_reversal_op(odd_order, qubits_num)

    n_ru = length(shadows)
    zt_est, loos = _get_reversal_loos_shadow(
        shadows, uT, odd_order; is_show_progress=is_show_progress,
    )
    if is_compute_sem
        sem = sqrt((n_ru - 1)^2 / n_ru * var(loos))
        return zt_est, sem
    end
    return zt_est
end

get_reversal_shadow(
    hgroup::HistGroup,
    ::AbstractVector,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    kwargs...,
) = get_reversal_shadow(hgroup, G; kwargs...)

get_reversal_shadow(
    hgroup::HistGroup,
    ::Nothing,
    G::Union{Nothing,AbstractVector{<:Real}};
    kwargs...,
) = get_reversal_shadow(hgroup, G; kwargs...)

function get_reversal_shadow(
    filepath::AbstractString;
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
)
    hgroup, htrivial, _ = import_hist_group(filepath; permuted_order)
    @assert !is_mitigation || !isnothing(htrivial) "is_mitigation=true requires trivial hist in npz"
    G = is_mitigation ? modified_get_calibration_vector(htrivial) : nothing
    return get_reversal_shadow(hgroup, G; is_compute_sem, is_show_progress)
end

"""
    get_z_t_shadow(hgroup::HistGroup, G=nothing; is_compute_sem=false, is_show_progress=false)
    get_z_t_shadow(hgroup::HistGroup, ξ::AbstractVector, G=nothing; ...)   # compat
    get_z_t_shadow(filepath::AbstractString; permuted_order=nothing, is_mitigation=false, ...)

Returns `z_t` or `(z_t, bias, sem)` when `is_compute_sem=true`.
If `filepath` is a directory, processes sorted `.npz` files and returns `(vals, sems)`.
"""
function get_z_t_shadow(
    hgroup::HistGroup,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    trivial::Union{Nothing,HistGroup}=nothing,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    if resample_calibration
        @assert !isnothing(trivial) "resample_calibration=true requires `trivial::HistGroup`"
        _, (est, bias, sem) = _joint_shadow_mbti_stats(hgroup, trivial)
        val = bias_correct ? (est - bias) : est
        return is_compute_sem ? (val, bias, sem) : val
    end
    qubits_num = hgroup.N
    @assert iseven(qubits_num) "bitsnum must be even"
    pairs_num = qubits_num ÷ 2
    odd_order = [2i - 1 for i in 1:pairs_num]
    even_order = [2i for i in 1:pairs_num]
    odd_group = reduce_to_subsystem(hgroup, odd_order)
    even_group = reduce_to_subsystem(hgroup, even_order)
    permuted_G = isnothing(G) ? ones(Float64, qubits_num) : Float64.(G)
    shadows = get_dense_shadows(hgroup; G=permuted_G)
    odd_shadows = get_dense_shadows(odd_group; G=permuted_G[odd_order])
    even_shadows = get_dense_shadows(even_group; G=permuted_G[even_order])
    uT = create_unitary_part_reversal_op(odd_order, qubits_num)

    n_ru = length(shadows)
    z_t_est, z_t_loos = _get_z_t_loos_shadow(
        shadows, odd_shadows, even_shadows, uT, odd_order, is_show_progress,
    )
    if is_compute_sem || bias_correct
        sem = sqrt((n_ru - 1)^2 / n_ru * var(z_t_loos))
        z_t_jack = n_ru * z_t_est - (n_ru - 1) * mean(z_t_loos)
        bias = z_t_est - z_t_jack
        val = bias_correct ? z_t_jack : z_t_est
        return is_compute_sem ? (val, bias, sem) : val
    end
    return z_t_est
end

get_z_t_shadow(
    hgroup::HistGroup,
    ::AbstractVector,
    G::Union{Nothing,AbstractVector{<:Real}}=nothing;
    kwargs...,
) = get_z_t_shadow(hgroup, G; kwargs...)

get_z_t_shadow(
    hgroup::HistGroup,
    ::Nothing,
    G::Union{Nothing,AbstractVector{<:Real}};
    kwargs...,
) = get_z_t_shadow(hgroup, G; kwargs...)

function get_z_t_shadow(
    filepath::AbstractString;
    permuted_order=nothing,
    is_mitigation::Bool=false,
    is_compute_sem::Bool=false,
    is_show_progress::Bool=false,
    resample_calibration::Bool=false,
    bias_correct::Bool=false,
)
    path = String(filepath)
    if isdir(path)
        files = sort(filter(f -> endswith(f, ".npz"), readdir(path; join=true)))
        @assert !isempty(files) "no .npz files found in $path"
        vals = Vector{Float64}(undef, length(files))
        sems = Vector{Float64}(undef, length(files))
        for (i, f) in enumerate(files)
            v, _, s = get_z_t_shadow(
                f; permuted_order, is_mitigation, is_compute_sem=true, is_show_progress,
                resample_calibration, bias_correct,
            )
            vals[i], sems[i] = v, s
        end
        return vals, sems
    end
    hgroup, htrivial, _ = import_hist_group(path; permuted_order)
    @assert !is_mitigation || !isnothing(htrivial) "is_mitigation=true requires trivial hist in npz"
    if is_mitigation && resample_calibration
        return get_z_t_shadow(
            hgroup, nothing; trivial=htrivial, is_compute_sem, is_show_progress,
            resample_calibration=true, bias_correct,
        )
    end
    G = is_mitigation ? modified_get_calibration_vector(htrivial) : nothing
    return get_z_t_shadow(hgroup, G; is_compute_sem, is_show_progress, bias_correct)
end
