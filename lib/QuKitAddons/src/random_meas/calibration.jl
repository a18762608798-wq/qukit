# Robust Hamming calibration from trivial (|0...0⟩) histograms.

export get_f0, get_R_purity, get_R_reflect, get_R_mirror, get_R_cross,
       get_xy, get_purity_xy, get_reflect_xy, get_mirror_xy, get_cross_xy

"""
    get_f0(group::HistGroup, cols=1:group.N) -> Vector{Float64}

Estimate the |0⟩ outcome frequency f̂₀ averaged over all settings and shots
for each column in `cols`.
"""
function get_f0(group::HistGroup, cols::AbstractVector{Int}=1:group.N)
    f0 = zeros(Float64, length(cols))
    total = 0
    for d in group.measurements
        total += d.nm
        for (j, c) in enumerate(cols)
            s = 0
            for (k, w) in zip(d.keys, d.counts)
                s += (hist_bit(k, c) == 0) * w
            end
            f0[j] += s
        end
    end
    return f0 ./ total
end

"""
    get_R_purity(group::HistGroup, cols=1:group.N) -> Vector{Float64}

Estimate the purity-pairing coincidence rate R̂ across distinct shots (k ≠ k')
within each setting, averaged over settings.
"""
function get_R_purity(group::HistGroup, cols::AbstractVector{Int}=1:group.N)
    nus = group.measurements
    nu = length(nus)
    R = zeros(Float64, length(cols))
    for d in nus
        nm = d.nm
        @assert nm >= 2 "purity calibration requires at least 2 shots per setting"
        denom = nm * (nm - 1)
        for (j, c) in enumerate(cols)
            c0 = 0
            for (k, w) in zip(d.keys, d.counts)
                c0 += (hist_bit(k, c) == 0) * w
            end
            c1 = nm - c0
            R[j] += (c0 * (c0 - 1) + c1 * (c1 - 1)) / denom
        end
    end
    return R ./ nu
end

"""
    get_R_reflect(group::HistGroup, as, bs) -> Vector{Float64}

Estimate the reflection/mirror-pairing coincidence rate R̂ for same-shot pairs
`(as[p], bs[p])`, averaged over all settings and shots.
"""
function get_R_reflect(group::HistGroup, as::AbstractVector{Int}, bs::AbstractVector{Int})
    @assert length(as) == length(bs) "pair index vectors must have equal length"
    np = length(as)
    R = zeros(Float64, np)
    total = 0
    for d in group.measurements
        total += d.nm
        for (k, w) in zip(d.keys, d.counts)
            for p in 1:np
                R[p] += (hist_bit(k, as[p]) == hist_bit(k, bs[p])) * w
            end
        end
    end
    return R ./ total
end

const get_R_mirror = get_R_reflect

"""
    get_R_cross(group1::HistGroup, group2::HistGroup, cols=1:group1.N) -> Vector{Float64}

Estimate the cross-experiment coincidence rate R̂ for `Z_T` paired settings.
Warns if any entry is below `0.45` (which indicates `trivial_1` likely contains `u_T`).
"""
function get_R_cross(group1::HistGroup, group2::HistGroup, cols::AbstractVector{Int}=1:group1.N)
    nus1 = group1.measurements
    nus2 = group2.measurements
    @assert length(nus1) == length(nus2) "setting counts must match between paired experiments"
    nu = length(nus1)
    R = zeros(Float64, length(cols))
    for (d1, d2) in zip(nus1, nus2)
        nm = d1.nm
        @assert nm == d2.nm "shot counts per setting must match between paired experiments"
        for (j, c) in enumerate(cols)
            c0a = 0
            c0b = 0
            for (k, w) in zip(d1.keys, d1.counts)
                c0a += (hist_bit(k, c) == 0) * w
            end
            for (k, w) in zip(d2.keys, d2.counts)
                c0b += (hist_bit(k, c) == 0) * w
            end
            R[j] += (c0a * c0b + (nm - c0a) * (nm - c0b)) / nm^2
        end
    end
    R ./= nu
    if any(R .< 0.45)
        @warn "cross coincidence rate R̂ far below expected ~2/3 (min=$(minimum(R))): trivial_1 may include u_T." maxlog = 1
    end
    return R
end

"""
    get_xy(R::Real, da::Real, db::Real) -> (x, y)

Compute robust Hamming kernel weights `(x̂, ŷ)` from coincidence rate `R̂` and
single-qubit biases `da, db` (`δ̂ = 2f̂₀ - 1`).
In the noiseless limit `(R = 2/3, da = db = 0)`, returns `(2.0, -1.0)`.
"""
function get_xy(R::Float64, da::Float64, db::Float64)
    eps = da * db
    A = 6R - 2 - 2eps
    denom = A - 1 - eps
    @assert !iszero(denom) "degenerate calibration denominator Â - 1 - ε̂ = 0 (R=$R, δ=($da, $db))"
    q = 3 / denom
    p = 1 - eps * q
    return (p + q) / 2, (p - q) / 2
end

get_xy(R::Real, da::Real, db::Real) = get_xy(Float64(R), Float64(da), Float64(db))

"""
    get_purity_xy(triv::HistGroup, cols=1:triv.N) -> (xs, ys)

Calibrated kernel weights `(x̂, ŷ)` per column for purity estimation.
"""
function get_purity_xy(triv::HistGroup, cols::AbstractVector{Int}=1:triv.N)
    f0 = get_f0(triv, cols)
    R = get_R_purity(triv, cols)
    n = length(cols)
    xs = Vector{Float64}(undef, n)
    ys = Vector{Float64}(undef, n)
    for j in 1:n
        d = 2 * f0[j] - 1
        xs[j], ys[j] = get_xy(R[j], d, d)
    end
    return xs, ys
end

"""
    get_reflect_xy(triv::HistGroup, as, bs) -> (xs, ys)

Calibrated kernel weights `(x̂, ŷ)` per mirror pair `(as[p], bs[p])` for `Z_R` estimation.
"""
function get_reflect_xy(triv::HistGroup, as::AbstractVector{Int}, bs::AbstractVector{Int})
    fa = get_f0(triv, as)
    fb = get_f0(triv, bs)
    R = get_R_reflect(triv, as, bs)
    n = length(as)
    xs = Vector{Float64}(undef, n)
    ys = Vector{Float64}(undef, n)
    for p in 1:n
        xs[p], ys[p] = get_xy(R[p], 2 * fa[p] - 1, 2 * fb[p] - 1)
    end
    return xs, ys
end

const get_mirror_xy = get_reflect_xy

"""
    get_cross_xy(triv1::HistGroup, triv2::HistGroup, cols=1:triv1.N) -> (xs, ys)

Calibrated kernel weights `(x̂, ŷ)` per column for `Z_T` cross-experiment estimation.
"""
function get_cross_xy(triv1::HistGroup, triv2::HistGroup, cols::AbstractVector{Int}=1:triv1.N)
    f1 = get_f0(triv1, cols)
    f2 = get_f0(triv2, cols)
    R = get_R_cross(triv1, triv2, cols)
    n = length(cols)
    xs = Vector{Float64}(undef, n)
    ys = Vector{Float64}(undef, n)
    for j in 1:n
        xs[j], ys[j] = get_xy(R[j], 2 * f1[j] - 1, 2 * f2[j] - 1)
    end
    return xs, ys
end
