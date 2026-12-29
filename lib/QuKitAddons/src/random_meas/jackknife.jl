# Jackknife leave-one-out estimators and trace-moment functions (pure Julia, no Combinatorics/ProgressMeter).

export modified_get_trace_moment, modified_get_purity_shadow

"""Generate all ordered `k`-permutations of `1:n` without external dependencies."""
function _permutations(n::Int, k::Int)::Vector{Vector{Int}}
    @assert 0 <= k <= n "k must satisfy 0 <= k <= n"
    result = Vector{Vector{Int}}()
    buf = Vector{Int}(undef, k)
    used = falses(n)
    function _rec(depth::Int)
        if depth > k
            push!(result, copy(buf))
            return
        end
        for i in 1:n
            if !used[i]
                used[i] = true
                buf[depth] = i
                _rec(depth + 1)
                used[i] = false
            end
        end
    end
    _rec(1)
    return result
end

"""Setting-level leave-one-out means."""
function _get_setting_loos(ests::Vector{Float64})::Vector{Float64}
    n = length(ests)
    @assert n >= 2 "at least 2 settings are required for leave-one-out estimation"
    ssum = sum(ests)
    return [(ssum - ests[i]) / (n - 1) for i in 1:n]
end

"""Hamming Z_R estimate and setting-level leave-one-out jackknife values."""
function _get_z_r_loos_hamming(
    reflect_ests::Vector{Float64},
    odd_ests::Vector{Float64},
    even_ests::Vector{Float64},
)
    n = length(reflect_ests)
    @assert length(odd_ests) == n && length(even_ests) == n "all three estimators must have equal length"
    @assert n >= 2 "at least 2 settings are required for leave-one-out estimation"
    zr(R_val, P1, P2) = R_val / sqrt((P1 + P2) / 2)
    z_r_est = zr(mean(reflect_ests), mean(odd_ests), mean(even_ests))
    z_r_loos = zr.(_get_setting_loos(reflect_ests), _get_setting_loos(odd_ests), _get_setting_loos(even_ests))
    return z_r_est, z_r_loos
end

"""Hamming Z_T estimate and setting-level leave-one-out jackknife values."""
function _get_z_t_loos_hamming(
    zt_ests::Vector{Float64},
    odd_ests::Vector{Float64},
    even_ests::Vector{Float64},
)
    n = length(zt_ests)
    @assert length(odd_ests) == n && length(even_ests) == n "all three estimators must have equal length"
    @assert n >= 2 "at least 2 settings are required for leave-one-out estimation"
    zt_norm(zt_val, P1, P2) = zt_val / ((P1 + P2) / 2)^(3 / 2)
    z_t_est = zt_norm(mean(zt_ests), mean(odd_ests), mean(even_ests))
    z_t_loos = zt_norm.(_get_setting_loos(zt_ests), _get_setting_loos(odd_ests), _get_setting_loos(even_ests))
    return z_t_est, z_t_loos
end

"""First-moment shadow estimate and leave-one-out jackknife values."""
function _get_moment1_loos_shadow(
    shadows::AbstractMatrix{Shadow};
    O::Union{Nothing,AbstractMatrix}=nothing,
    is_show_progress::Bool=false,
)
    n_ru, n_m = size(shadows)
    @assert n_ru >= 2 "at least 2 random unitaries are required for 1-moment estimation"
    T_rs = Vector{Float64}(undef, n_ru)
    for r in 1:n_ru
        s = 0.0
        for m in 1:n_m
            s += real(get_trace_product(shadows[r, m]; O=O))
        end
        T_rs[r] = s / n_m
    end
    tot = sum(T_rs)
    θ = tot / n_ru
    loos = [(tot - T_rs[i]) / (n_ru - 1) for i in 1:n_ru]
    return θ, loos
end

_get_moment1_loos_shadow(shadows::AbstractVector{Shadow}; kwargs...) =
    _get_moment1_loos_shadow(reshape(shadows, length(shadows), 1); kwargs...)

"""
O(NU) exact purity (k=2 trace moment) shadow estimate and leave-one-out jackknife values.
Uses `∑_{a≠b} Tr(S_a S_b) = Tr(S²) - ∑_a D_a`.
"""
function _get_purity_loos_shadow(
    shadows::AbstractMatrix{Shadow};
    is_compute_renyi::Bool=false,
    is_show_progress::Bool=false,
)
    n_ru, n_m = size(shadows)
    @assert n_ru >= 3 "at least 3 random unitaries are required for 2-moment estimation"
    npair = n_ru * (n_ru - 1) * n_m^2
    dim = 1 << shadows[1, 1].N

    S_rs = Vector{Matrix{ComplexF64}}(undef, n_ru)
    D_rs = Vector{Float64}(undef, n_ru)
    S = zeros(ComplexF64, dim, dim)
    for r in 1:n_ru
        acc = copy(shadows[r, 1].rho)
        for m in 2:n_m
            acc .+= shadows[r, m].rho
        end
        S_rs[r] = acc
        S .+= acc
        d = 0.0
        for m in 1:n_m, mp in 1:n_m
            d += real(_tr_prod2(shadows[r, m].rho, shadows[r, mp].rho))
        end
        D_rs[r] = d
    end

    D_sum = sum(D_rs)
    θ_raw = (real(_tr_prod2(S, S)) - D_sum) / npair
    θ = is_compute_renyi ? -log2(θ_raw) : θ_raw

    loos = Vector{Float64}(undef, n_ru)
    denom = (n_ru - 1) * (n_ru - 2) * n_m^2
    Threads.@threads for i in 1:n_ru
        Si = S .- S_rs[i]
        loos[i] = (real(_tr_prod2(Si, Si)) - (D_sum - D_rs[i])) / denom
    end
    return θ, loos
end

_get_purity_loos_shadow(shadows::AbstractVector{Shadow}; kwargs...) =
    _get_purity_loos_shadow(reshape(shadows, length(shadows), 1); kwargs...)

"""
O(NU) exact partial-time-reversal overlap (`Z_T` numerator) shadow estimate and
leave-one-out jackknife values. Uses `∑_{a≠b} Tr(A_a uT B_b^{T_1} uT†)`.
"""
function _get_reversal_loos_shadow(
    shadows::AbstractVector{Shadow},
    uT::AbstractMatrix{<:Number},
    tpos::AbstractVector{Int};
    is_show_progress::Bool=false,
)
    n_ru = length(shadows)
    @assert n_ru >= 3 "at least 3 random unitaries are required for reversal estimation"
    dim = 1 << shadows[1].N
    U = Matrix{ComplexF64}(uT)
    Ud = Matrix{ComplexF64}(U')

    S_A = zeros(ComplexF64, dim, dim)
    S_C = zeros(ComplexF64, dim, dim)
    C_rs = Vector{Matrix{ComplexF64}}(undef, n_ru)
    selfs = Vector{Float64}(undef, n_ru)

    for r in 1:n_ru
        Ar = shadows[r].rho
        Bt = partial_transpose(shadows[r], tpos).rho
        Cr = U * Bt * Ud
        C_rs[r] = Cr
        S_A .+= Ar
        S_C .+= Cr
        selfs[r] = real(_tr_prod2(Ar, Cr))
    end

    self_sum = sum(selfs)
    F = real(_tr_prod2(S_A, S_C))
    θ = (F - self_sum) / (n_ru * (n_ru - 1))

    loos = Vector{Float64}(undef, n_ru)
    denom = (n_ru - 1) * (n_ru - 2)
    Threads.@threads for i in 1:n_ru
        Ai = S_A .- shadows[i].rho
        Ci = S_C .- C_rs[i]
        Fi = real(_tr_prod2(Ai, Ci))
        loos[i] = (Fi - (self_sum - selfs[i])) / denom
    end
    return θ, loos
end

"""Shadow `Z_R` estimate and leave-one-out jackknife values."""
function _get_z_r_loos_shadow(
    shadows::AbstractMatrix{Shadow},
    odd_shadows::AbstractMatrix{Shadow},
    even_shadows::AbstractMatrix{Shadow},
    reflect_op::AbstractMatrix{<:Number},
    is_show_progress::Bool=false,
)
    n_ru, _ = size(shadows)
    @assert n_ru >= 3 "at least 3 random unitaries are required for z_r estimation"
    reflect_expect, reflect_loos = _get_moment1_loos_shadow(
        shadows; O=reflect_op, is_show_progress=is_show_progress,
    )
    odd_expect, odd_loos = _get_purity_loos_shadow(
        odd_shadows; is_show_progress=is_show_progress,
    )
    even_expect, even_loos = _get_purity_loos_shadow(
        even_shadows; is_show_progress=is_show_progress,
    )
    zr(R_val, P1, P2) = R_val / sqrt((P1 + P2) / 2)
    z_r_est = zr(reflect_expect, odd_expect, even_expect)
    z_r_loos = zr.(reflect_loos, odd_loos, even_loos)
    return z_r_est, z_r_loos
end

function _get_z_r_loos_shadow(
    shadows::AbstractVector{Shadow},
    odd_shadows::AbstractVector{Shadow},
    even_shadows::AbstractVector{Shadow},
    reflect_op::AbstractMatrix{<:Number},
    is_show_progress::Bool=false,
)
    return _get_z_r_loos_shadow(
        reshape(shadows, length(shadows), 1),
        reshape(odd_shadows, length(odd_shadows), 1),
        reshape(even_shadows, length(even_shadows), 1),
        reflect_op,
        is_show_progress,
    )
end

"""Shadow `Z_T` estimate and leave-one-out jackknife values."""
function _get_z_t_loos_shadow(
    shadows::AbstractMatrix{Shadow},
    odd_shadows::AbstractMatrix{Shadow},
    even_shadows::AbstractMatrix{Shadow},
    uT::AbstractMatrix{<:Number},
    tpos::AbstractVector{Int},
    is_show_progress::Bool=false,
)
    n_ru, _ = size(shadows)
    @assert n_ru >= 3 "at least 3 random unitaries are required for z_t estimation"
    zt_expect, zt_loos = _get_reversal_loos_shadow(
        vec(shadows), uT, tpos; is_show_progress=is_show_progress,
    )
    odd_expect, odd_loos = _get_purity_loos_shadow(
        odd_shadows; is_show_progress=is_show_progress,
    )
    even_expect, even_loos = _get_purity_loos_shadow(
        even_shadows; is_show_progress=is_show_progress,
    )
    zt_norm(zt_val, P1, P2) = zt_val / ((P1 + P2) / 2)^(3 / 2)
    z_t_est = zt_norm(zt_expect, odd_expect, even_expect)
    z_t_loos = zt_norm.(zt_loos, odd_loos, even_loos)
    return z_t_est, z_t_loos
end

function _get_z_t_loos_shadow(
    shadows::AbstractVector{Shadow},
    odd_shadows::AbstractVector{Shadow},
    even_shadows::AbstractVector{Shadow},
    uT::AbstractMatrix{<:Number},
    tpos::AbstractVector{Int},
    is_show_progress::Bool=false,
)
    return _get_z_t_loos_shadow(
        reshape(shadows, length(shadows), 1),
        reshape(odd_shadows, length(odd_shadows), 1),
        reshape(even_shadows, length(even_shadows), 1),
        uT,
        tpos,
        is_show_progress,
    )
end

"""Estimate multiple trace moments `k_vec` with optional jackknife bias and covariance."""
function modified_get_trace_moments(
    shadows::AbstractMatrix{Shadow},
    k_vec::AbstractVector{Int};
    O::Union{Nothing,AbstractMatrix}=nothing,
    is_compute_cov::Bool=false,
    is_compute_renyi::Bool=false,
    is_show_progress::Bool=false,
)
    n_ru, n_m = size(shadows)
    k_vec_sorted = sort(unique(k_vec))
    nK = length(k_vec_sorted)
    θ_est = zeros(Float64, nK)
    jackmat = is_compute_cov ? zeros(Float64, n_ru, nK) : nothing

    function single_k(k::Int)
        @assert !(k == 1 && is_compute_renyi) "is_compute_renyi must be false when k == 1"
        perms = _permutations(n_ru, k)
        cprod = collect(CartesianIndices(ntuple(_ -> 1:n_m, k)))
        n_perm = length(perms)
        perm_avg = zeros(Float64, n_perm)
        Threads.@threads for pidx in eachindex(perms)
            r = perms[pidx]
            ssum = 0.0
            for m in cprod
                ssum += real(get_trace_product((shadows[r[i], m[i]] for i in 1:k)...; O=O))
            end
            perm_avg[pidx] = ssum / length(cprod)
        end
        avgfun(x) = is_compute_renyi ? (1 / (1 - k)) * log2(mean(x)) : mean(x)
        θ = avgfun(perm_avg)
        if !is_compute_cov
            return θ, nothing
        end
        jackvals = zeros(Float64, n_ru)
        Threads.@threads for i in 1:n_ru
            s = 0.0
            cnt = 0
            for (idx, r) in enumerate(perms)
                if i ∉ r
                    s += perm_avg[idx]
                    cnt += 1
                end
            end
            μ = s / cnt
            jackvals[i] = is_compute_renyi ? (1 / (1 - k)) * log2(μ) : μ
        end
        return θ, jackvals
    end

    for (idx, k) in enumerate(k_vec_sorted)
        θ_est[idx], jv = single_k(k)
        if is_compute_cov
            jackmat[:, idx] = jv
        end
    end

    if is_compute_cov
        Σ = zeros(Float64, nK, nK)
        for a in 1:nK, b in a:nK
            ja = jackmat[:, a] .- mean(jackmat[:, a])
            jb = jackmat[:, b] .- mean(jackmat[:, b])
            cov = (n_ru - 1) / n_ru * dot(ja, jb)
            Σ[a, b] = Σ[b, a] = cov
        end
        θ_jack = n_ru * θ_est .- (n_ru - 1) * vec(mean(jackmat; dims=1))
        return θ_est, θ_est - θ_jack, Σ
    end
    return θ_est
end

"""
    modified_get_trace_moment(shadows, kth_moment; O=nothing, is_compute_sem=false,
                              is_compute_renyi=false, is_show_progress=false)

Estimate the `k`-th trace moment `Tr(ρᵏ)` (or `Tr(O ρᵏ)` if `O` is given) using
dense classical shadows. When `is_compute_sem=true`, returns `(estimate, bias, sem)`.
"""
function modified_get_trace_moment(
    shadows::AbstractMatrix{Shadow},
    kth_moment::Int;
    O::Union{Nothing,AbstractMatrix}=nothing,
    is_compute_sem::Bool=false,
    is_compute_renyi::Bool=false,
    is_show_progress::Bool=false,
)
    if is_compute_sem
        s, bias, cov = modified_get_trace_moments(
            shadows, [kth_moment];
            O=O, is_compute_cov=true, is_compute_renyi=is_compute_renyi,
            is_show_progress=is_show_progress,
        )
        return s[1], bias[1], sqrt(cov[1, 1])
    else
        s = modified_get_trace_moments(
            shadows, [kth_moment];
            O=O, is_compute_cov=false, is_compute_renyi=is_compute_renyi,
            is_show_progress=is_show_progress,
        )
        return s[1]
    end
end

modified_get_trace_moment(shadows::AbstractVector{Shadow}, kth_moment::Int; kwargs...) =
    modified_get_trace_moment(reshape(shadows, length(shadows), 1), kth_moment; kwargs...)

"""
    modified_get_purity_shadow(shadows; is_compute_sem=false, is_compute_renyi=false,
                               is_show_progress=false)

Estimate purity `Tr(ρ²)` (or Rényi-2 entropy if `is_compute_renyi=true`) from dense
classical shadows using the O(NU) jackknife algorithm.
"""
function modified_get_purity_shadow(
    shadows::AbstractMatrix{Shadow};
    is_compute_sem::Bool=false,
    is_compute_renyi::Bool=false,
    is_show_progress::Bool=false,
)
    n_ru, _ = size(shadows)
    θ_est, loos = _get_purity_loos_shadow(
        shadows; is_compute_renyi=is_compute_renyi, is_show_progress=is_show_progress,
    )
    if is_compute_sem
        variance = (n_ru - 1)^2 / n_ru * var(loos)
        sem = sqrt(variance)
        θ_jack = n_ru * θ_est - (n_ru - 1) * mean(loos)
        return θ_est, θ_est - θ_jack, sem
    else
        return θ_est
    end
end

modified_get_purity_shadow(shadows::AbstractVector{Shadow}; kwargs...) =
    modified_get_purity_shadow(reshape(shadows, length(shadows), 1); kwargs...)
