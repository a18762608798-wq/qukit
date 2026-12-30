# Exact O(NU) joint leave-one-setting-out jackknife for mitigated Hamming and
# classical-shadow estimators (MBTIs and subsystem purities).
#
# When `resample_calibration=true` on mitigated runs, leaving out setting k
# removes setting k from BOTH target and reference (calibration) histograms,
# refits calibration weights on the remaining NU - 1 reference settings, and
# evaluates the target estimator on the remaining NU - 1 target settings with
# those updated weights. This propagates reference-state calibration uncertainty
# (including target-reference covariance on shared random unitaries) into both
# the jackknife standard error and bias estimate `bias = est - est_jack`.

export joint_purity_hamming, joint_purity_shadow,
       joint_zr_hamming, joint_zt_hamming, joint_shadow_mbti

# ─────────────────────────────────────────────────────────────────────────────
# Reference-state per-setting sufficient statistics
# ─────────────────────────────────────────────────────────────────────────────

function _jj_ref_f0_stats(t::HistGroup, cols::AbstractVector{Int})
    nu = t.NU
    nc = length(cols)
    c0 = Matrix{Float64}(undef, nu, nc)
    nm = Vector{Float64}(undef, nu)
    @inbounds for k in 1:nu
        d = t.measurements[k]
        nm[k] = Float64(d.nm)
        for j in 1:nc
            col = cols[j]
            s = 0
            for (key, w) in zip(d.keys, d.counts)
                s += (hist_bit(key, col) == 0) * w
            end
            c0[k, j] = Float64(s)
        end
    end
    return c0, nm
end

function _jj_ref_R_purity_stats(c0::Matrix{Float64}, nm::Vector{Float64})
    nu, nc = size(c0)
    r = Matrix{Float64}(undef, nu, nc)
    @inbounds for k in 1:nu
        nmk = nm[k]
        @assert nmk >= 2 "purity calibration requires at least 2 shots per setting"
        denom = nmk * (nmk - 1.0)
        for j in 1:nc
            a = c0[k, j]
            b = nmk - a
            r[k, j] = (a * (a - 1.0) + b * (b - 1.0)) / denom
        end
    end
    return r
end

function _jj_ref_R_reflect_stats(t::HistGroup, as::AbstractVector{Int}, bs::AbstractVector{Int})
    nu = t.NU
    np = length(as)
    cm = Matrix{Float64}(undef, nu, np)
    @inbounds for k in 1:nu
        d = t.measurements[k]
        for p in 1:np
            a, b = as[p], bs[p]
            s = 0
            for (key, w) in zip(d.keys, d.counts)
                s += (hist_bit(key, a) == hist_bit(key, b)) * w
            end
            cm[k, p] = Float64(s)
        end
    end
    return cm
end

function _jj_ref_R_cross_stats(c0a::Matrix{Float64}, c0b::Matrix{Float64}, nm::Vector{Float64})
    nu, nc = size(c0a)
    r = Matrix{Float64}(undef, nu, nc)
    @inbounds for k in 1:nu
        nmk = nm[k]
        inv_nm2 = 1.0 / (nmk * nmk)
        for j in 1:nc
            a0 = c0a[k, j]
            b0 = c0b[k, j]
            r[k, j] = (a0 * b0 + (nmk - a0) * (nmk - b0)) * inv_nm2
        end
    end
    return r
end

function _jj_ref_shadow_G_stats(t::HistGroup)
    nu = t.NU
    nq = t.N
    gmat = Matrix{Float64}(undef, nu, nq)
    @inbounds for k in 1:nu
        d = t.measurements[k]
        inv_nm = 1.0 / d.nm
        for i in 1:nq
            c0 = 0
            for (key, w) in zip(d.keys, d.counts)
                c0 += (hist_bit(key, i) == 0) * w
            end
            pm0 = c0 * inv_nm
            pm1 = 1.0 - pm0
            pe0 = abs2(t.settings[k, i, 1, 1])
            pe1 = abs2(t.settings[k, i, 2, 1])
            gmat[k, i] = 3.0 * (pm0 * pe0 + pm1 * pe1 - pe0 * pe0 - pe1 * pe1) + 1.0
        end
    end
    return gmat
end

# ─────────────────────────────────────────────────────────────────────────────
# Hamming mismatch-pattern tables and O(2^n) evaluation
# ─────────────────────────────────────────────────────────────────────────────

function _jj_overlap_mismatch_table(
    g1::HistGroup,
    g2::HistGroup;
    apply_bias_correction::Bool,
)
    n = g1.N
    @assert n == g2.N && g1.NU == g2.NU
    nu = g1.NU
    nbins = 1 << n
    C = zeros(Float64, nbins, nu)
    @inbounds for k in 1:nu
        d1 = g1.measurements[k]
        d2 = g2.measurements[k]
        for (ka, wa) in zip(d1.keys, d1.counts)
            for (kb, wb) in zip(d2.keys, d2.counts)
                C[Int(ka ⊻ kb) + 1, k] += Float64(wa) * Float64(wb)
            end
        end
        if apply_bias_correction
            @assert d1.nm == d2.nm && d1.nm >= 2
            nm = Float64(d1.nm)
            C[1, k] -= nm
            inv_d = 1.0 / (nm * (nm - 1.0))
            for b in 1:nbins
                C[b, k] *= inv_d
            end
        else
            inv_d = 1.0 / (Float64(d1.nm) * Float64(d2.nm))
            for b in 1:nbins
                C[b, k] *= inv_d
            end
        end
    end
    return C
end

function _jj_reflect_mismatch_table(g::HistGroup, as::AbstractVector{Int}, bs::AbstractVector{Int})
    np = length(as)
    @assert length(bs) == np
    nu = g.NU
    nbins = 1 << np
    C = zeros(Float64, nbins, nu)
    @inbounds for k in 1:nu
        d = g.measurements[k]
        inv_nm = 1.0 / d.nm
        for (key, w) in zip(d.keys, d.counts)
            mask = 0
            for p in 1:np
                if hist_bit(key, as[p]) != hist_bit(key, bs[p])
                    mask |= (1 << (p - 1))
                end
            end
            C[mask + 1, k] += w * inv_nm
        end
    end
    return C
end

@inline function _jj_eval_hamming(
    c::AbstractVector{Float64},
    xs::AbstractVector{Float64},
    ys::AbstractVector{Float64},
)::Float64
    n = length(xs)
    nbins = 1 << n
    acc = 0.0
    @inbounds for mask in 0:(nbins - 1)
        w = 1.0
        for i in 1:n
            w *= iszero((mask >> (i - 1)) & 1) ? xs[i] : ys[i]
        end
        acc += c[mask + 1] * w
    end
    return acc
end

@inline function _jj_fill_purity_xy!(
    xs::Vector{Float64}, ys::Vector{Float64},
    f0::AbstractVector{Float64}, R::AbstractVector{Float64},
)
    @inbounds for j in eachindex(xs)
        d = 2.0 * f0[j] - 1.0
        xs[j], ys[j] = get_xy(R[j], d, d)
    end
    return xs, ys
end

@inline function _jj_fill_reflect_xy!(
    xs::Vector{Float64}, ys::Vector{Float64},
    fa::AbstractVector{Float64}, fb::AbstractVector{Float64},
    R::AbstractVector{Float64},
)
    @inbounds for p in eachindex(xs)
        xs[p], ys[p] = get_xy(R[p], 2.0 * fa[p] - 1.0, 2.0 * fb[p] - 1.0)
    end
    return xs, ys
end

@inline function _jj_fill_cross_xy!(
    xs::Vector{Float64}, ys::Vector{Float64},
    f1::AbstractVector{Float64}, f2::AbstractVector{Float64},
    R::AbstractVector{Float64},
)
    @inbounds for j in eachindex(xs)
        xs[j], ys[j] = get_xy(R[j], 2.0 * f1[j] - 1.0, 2.0 * f2[j] - 1.0)
    end
    return xs, ys
end

@inline function _jj_summary(est::Float64, loos::Vector{Float64})
    n = length(loos)
    sem = sqrt((n - 1)^2 / n * var(loos))
    est_jack = n * est - (n - 1) * mean(loos)
    return est, est - est_jack, sem
end

# ─────────────────────────────────────────────────────────────────────────────
# Internal joint-resampling Hamming kernels -> (est, bias, sem)
# ─────────────────────────────────────────────────────────────────────────────

function _joint_purity_hamming_stats(g::HistGroup, trivial::HistGroup)
    @assert trivial.NU == g.NU && trivial.N == g.N "target and trivial HistGroups must match in N and NU"
    @assert g.NU >= 2 "at least 2 settings are required for jackknife"
    nu, n = g.NU, g.N
    cols = collect(1:n)
    C = _jj_overlap_mismatch_table(g, g; apply_bias_correction=true)
    Ctot = vec(sum(C; dims=2))

    c0, nm = _jj_ref_f0_stats(trivial, cols)
    r = _jj_ref_R_purity_stats(c0, nm)
    s_c0 = vec(sum(c0; dims=1))
    s_nm = sum(nm)
    s_r = vec(sum(r; dims=1))

    xs = Vector{Float64}(undef, n)
    ys = Vector{Float64}(undef, n)
    f0_buf = Vector{Float64}(undef, n)
    R_buf = Vector{Float64}(undef, n)
    c_buf = Vector{Float64}(undef, size(C, 1))

    @. f0_buf = s_c0 / s_nm
    @. R_buf = s_r / nu
    _jj_fill_purity_xy!(xs, ys, f0_buf, R_buf)
    @. c_buf = Ctot / nu
    est = _jj_eval_hamming(c_buf, xs, ys)

    loos = Vector{Float64}(undef, nu)
    inv_nm1 = 1.0 / (nu - 1)
    @inbounds for k in 1:nu
        inv_snm = 1.0 / (s_nm - nm[k])
        for j in 1:n
            f0_buf[j] = (s_c0[j] - c0[k, j]) * inv_snm
            R_buf[j] = (s_r[j] - r[k, j]) * inv_nm1
        end
        _jj_fill_purity_xy!(xs, ys, f0_buf, R_buf)
        for b in eachindex(c_buf)
            c_buf[b] = (Ctot[b] - C[b, k]) * inv_nm1
        end
        loos[k] = _jj_eval_hamming(c_buf, xs, ys)
    end
    return _jj_summary(est, loos)
end

function _joint_zr_hamming_stats(g::HistGroup, t::HistGroup)
    @assert t.NU == g.NU && t.N == g.N "target and trivial HistGroups must match in N and NU"
    @assert g.NU >= 2 "at least 2 settings are required for jackknife"
    nu, n = g.NU, g.N
    np = n ÷ 2
    odd_order = [2i - 1 for i in 1:np]
    even_order = [2i for i in 1:np]
    odd_g = reduce_to_subsystem(g, odd_order)
    even_g = reduce_to_subsystem(g, even_order)

    Cref = _jj_reflect_mismatch_table(g, odd_order, even_order)
    Codd = _jj_overlap_mismatch_table(odd_g, odd_g; apply_bias_correction=true)
    Cevn = _jj_overlap_mismatch_table(even_g, even_g; apply_bias_correction=true)
    Cref_tot = vec(sum(Cref; dims=2))
    Codd_tot = vec(sum(Codd; dims=2))
    Cevn_tot = vec(sum(Cevn; dims=2))

    c0_all, nm = _jj_ref_f0_stats(t, collect(1:n))
    r_pur_all = _jj_ref_R_purity_stats(c0_all, nm)
    cm_ref = _jj_ref_R_reflect_stats(t, odd_order, even_order)

    s_c0 = vec(sum(c0_all; dims=1))
    s_nm = sum(nm)
    s_rpur = vec(sum(r_pur_all; dims=1))
    s_cmref = vec(sum(cm_ref; dims=1))

    rxs, rys = Vector{Float64}(undef, np), Vector{Float64}(undef, np)
    oxs, oys = Vector{Float64}(undef, np), Vector{Float64}(undef, np)
    exs, eys = Vector{Float64}(undef, np), Vector{Float64}(undef, np)
    fa, fb, Rref = Vector{Float64}(undef, np), Vector{Float64}(undef, np), Vector{Float64}(undef, np)
    Rodd, Revn = Vector{Float64}(undef, np), Vector{Float64}(undef, np)
    cref_b = Vector{Float64}(undef, size(Cref, 1))
    codd_b = Vector{Float64}(undef, size(Codd, 1))
    cevn_b = Vector{Float64}(undef, size(Cevn, 1))

    @inbounds for p in 1:np
        oa, eb = odd_order[p], even_order[p]
        fa[p] = s_c0[oa] / s_nm
        fb[p] = s_c0[eb] / s_nm
        Rref[p] = s_cmref[p] / s_nm
        Rodd[p] = s_rpur[oa] / nu
        Revn[p] = s_rpur[eb] / nu
    end
    _jj_fill_reflect_xy!(rxs, rys, fa, fb, Rref)
    _jj_fill_purity_xy!(oxs, oys, fa, Rodd)
    _jj_fill_purity_xy!(exs, eys, fb, Revn)
    @. cref_b = Cref_tot / nu
    @. codd_b = Codd_tot / nu
    @. cevn_b = Cevn_tot / nu
    zr_fn(R_val, P1, P2) = R_val / sqrt((P1 + P2) / 2.0)
    z_est = zr_fn(
        _jj_eval_hamming(cref_b, rxs, rys),
        _jj_eval_hamming(codd_b, oxs, oys),
        _jj_eval_hamming(cevn_b, exs, eys),
    )

    loos = Vector{Float64}(undef, nu)
    inv_nm1 = 1.0 / (nu - 1)
    @inbounds for k in 1:nu
        inv_snm = 1.0 / (s_nm - nm[k])
        for p in 1:np
            oa, eb = odd_order[p], even_order[p]
            fa[p] = (s_c0[oa] - c0_all[k, oa]) * inv_snm
            fb[p] = (s_c0[eb] - c0_all[k, eb]) * inv_snm
            Rref[p] = (s_cmref[p] - cm_ref[k, p]) * inv_snm
            Rodd[p] = (s_rpur[oa] - r_pur_all[k, oa]) * inv_nm1
            Revn[p] = (s_rpur[eb] - r_pur_all[k, eb]) * inv_nm1
        end
        _jj_fill_reflect_xy!(rxs, rys, fa, fb, Rref)
        _jj_fill_purity_xy!(oxs, oys, fa, Rodd)
        _jj_fill_purity_xy!(exs, eys, fb, Revn)
        for b in eachindex(cref_b)
            cref_b[b] = (Cref_tot[b] - Cref[b, k]) * inv_nm1
            codd_b[b] = (Codd_tot[b] - Codd[b, k]) * inv_nm1
            cevn_b[b] = (Cevn_tot[b] - Cevn[b, k]) * inv_nm1
        end
        loos[k] = zr_fn(
            _jj_eval_hamming(cref_b, rxs, rys),
            _jj_eval_hamming(codd_b, oxs, oys),
            _jj_eval_hamming(cevn_b, exs, eys),
        )
    end
    return _jj_summary(z_est, loos)
end

function _joint_zt_hamming_stats(g1::HistGroup, g2::HistGroup, t1::HistGroup, t2::HistGroup)
    @assert g1.NU == g2.NU == t1.NU == t2.NU && g1.N == g2.N == t1.N == t2.N
    @assert g1.NU >= 2 "at least 2 settings are required for jackknife"
    nu, n = g1.NU, g1.N
    np = n ÷ 2
    odd_order = [2i - 1 for i in 1:np]
    even_order = [2i for i in 1:np]
    odd_g1 = reduce_to_subsystem(g1, odd_order)
    even_g1 = reduce_to_subsystem(g1, even_order)
    odd_g2 = reduce_to_subsystem(g2, odd_order)
    even_g2 = reduce_to_subsystem(g2, even_order)

    Czt = _jj_overlap_mismatch_table(g1, g2; apply_bias_correction=false)
    Co1 = _jj_overlap_mismatch_table(odd_g1, odd_g1; apply_bias_correction=true)
    Ce1 = _jj_overlap_mismatch_table(even_g1, even_g1; apply_bias_correction=true)
    Co2 = _jj_overlap_mismatch_table(odd_g2, odd_g2; apply_bias_correction=true)
    Ce2 = _jj_overlap_mismatch_table(even_g2, even_g2; apply_bias_correction=true)
    Czt_tot = vec(sum(Czt; dims=2))
    Co1_tot = vec(sum(Co1; dims=2))
    Ce1_tot = vec(sum(Ce1; dims=2))
    Co2_tot = vec(sum(Co2; dims=2))
    Ce2_tot = vec(sum(Ce2; dims=2))

    cols_all = collect(1:n)
    c0_1, nm1 = _jj_ref_f0_stats(t1, cols_all)
    c0_2, nm2 = _jj_ref_f0_stats(t2, cols_all)
    r_pur1 = _jj_ref_R_purity_stats(c0_1, nm1)
    r_pur2 = _jj_ref_R_purity_stats(c0_2, nm2)
    r_cross = _jj_ref_R_cross_stats(c0_1, c0_2, nm1)

    s_c0_1 = vec(sum(c0_1; dims=1)); s_nm1 = sum(nm1)
    s_c0_2 = vec(sum(c0_2; dims=1)); s_nm2 = sum(nm2)
    s_rp1 = vec(sum(r_pur1; dims=1))
    s_rp2 = vec(sum(r_pur2; dims=1))
    s_rc = vec(sum(r_cross; dims=1))

    zxs, zys = Vector{Float64}(undef, n), Vector{Float64}(undef, n)
    ox1, oy1 = Vector{Float64}(undef, np), Vector{Float64}(undef, np)
    ex1, ey1 = Vector{Float64}(undef, np), Vector{Float64}(undef, np)
    ox2, oy2 = Vector{Float64}(undef, np), Vector{Float64}(undef, np)
    ex2, ey2 = Vector{Float64}(undef, np), Vector{Float64}(undef, np)
    f1_all, f2_all, Rc = Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n)
    fo1, fe1, fo2, fe2 = (Vector{Float64}(undef, np) for _ in 1:4)
    Ro1, Re1, Ro2, Re2 = (Vector{Float64}(undef, np) for _ in 1:4)
    czt_b = Vector{Float64}(undef, size(Czt, 1))
    co1_b, ce1_b, co2_b, ce2_b = (Vector{Float64}(undef, size(Co1, 1)) for _ in 1:4)

    zt_fn(zt_val, P1, P2) = zt_val / ((P1 + P2) / 2.0)^(1.5)

    @inbounds for j in 1:n
        f1_all[j] = s_c0_1[j] / s_nm1
        f2_all[j] = s_c0_2[j] / s_nm2
        Rc[j] = s_rc[j] / nu
    end
    @inbounds for p in 1:np
        oa, eb = odd_order[p], even_order[p]
        fo1[p] = f1_all[oa]; fe1[p] = f1_all[eb]
        fo2[p] = f2_all[oa]; fe2[p] = f2_all[eb]
        Ro1[p] = s_rp1[oa] / nu; Re1[p] = s_rp1[eb] / nu
        Ro2[p] = s_rp2[oa] / nu; Re2[p] = s_rp2[eb] / nu
    end
    _jj_fill_cross_xy!(zxs, zys, f1_all, f2_all, Rc)
    _jj_fill_purity_xy!(ox1, oy1, fo1, Ro1); _jj_fill_purity_xy!(ex1, ey1, fe1, Re1)
    _jj_fill_purity_xy!(ox2, oy2, fo2, Ro2); _jj_fill_purity_xy!(ex2, ey2, fe2, Re2)
    @. czt_b = Czt_tot / nu
    @. co1_b = Co1_tot / nu; @. ce1_b = Ce1_tot / nu
    @. co2_b = Co2_tot / nu; @. ce2_b = Ce2_tot / nu
    z_est = zt_fn(
        _jj_eval_hamming(czt_b, zxs, zys),
        0.5 * (_jj_eval_hamming(co1_b, ox1, oy1) + _jj_eval_hamming(co2_b, ox2, oy2)),
        0.5 * (_jj_eval_hamming(ce1_b, ex1, ey1) + _jj_eval_hamming(ce2_b, ex2, ey2)),
    )

    loos = Vector{Float64}(undef, nu)
    inv_nm1 = 1.0 / (nu - 1)
    @inbounds for k in 1:nu
        inv_snm1 = 1.0 / (s_nm1 - nm1[k])
        inv_snm2 = 1.0 / (s_nm2 - nm2[k])
        for j in 1:n
            f1_all[j] = (s_c0_1[j] - c0_1[k, j]) * inv_snm1
            f2_all[j] = (s_c0_2[j] - c0_2[k, j]) * inv_snm2
            Rc[j] = (s_rc[j] - r_cross[k, j]) * inv_nm1
        end
        for p in 1:np
            oa, eb = odd_order[p], even_order[p]
            fo1[p] = f1_all[oa]; fe1[p] = f1_all[eb]
            fo2[p] = f2_all[oa]; fe2[p] = f2_all[eb]
            Ro1[p] = (s_rp1[oa] - r_pur1[k, oa]) * inv_nm1
            Re1[p] = (s_rp1[eb] - r_pur1[k, eb]) * inv_nm1
            Ro2[p] = (s_rp2[oa] - r_pur2[k, oa]) * inv_nm1
            Re2[p] = (s_rp2[eb] - r_pur2[k, eb]) * inv_nm1
        end
        _jj_fill_cross_xy!(zxs, zys, f1_all, f2_all, Rc)
        _jj_fill_purity_xy!(ox1, oy1, fo1, Ro1); _jj_fill_purity_xy!(ex1, ey1, fe1, Re1)
        _jj_fill_purity_xy!(ox2, oy2, fo2, Ro2); _jj_fill_purity_xy!(ex2, ey2, fe2, Re2)
        for b in eachindex(czt_b)
            czt_b[b] = (Czt_tot[b] - Czt[b, k]) * inv_nm1
        end
        for b in eachindex(co1_b)
            co1_b[b] = (Co1_tot[b] - Co1[b, k]) * inv_nm1
            ce1_b[b] = (Ce1_tot[b] - Ce1[b, k]) * inv_nm1
            co2_b[b] = (Co2_tot[b] - Co2[b, k]) * inv_nm1
            ce2_b[b] = (Ce2_tot[b] - Ce2[b, k]) * inv_nm1
        end
        loos[k] = zt_fn(
            _jj_eval_hamming(czt_b, zxs, zys),
            0.5 * (_jj_eval_hamming(co1_b, ox1, oy1) + _jj_eval_hamming(co2_b, ox2, oy2)),
            0.5 * (_jj_eval_hamming(ce1_b, ex1, ey1) + _jj_eval_hamming(ce2_b, ex2, ey2)),
        )
    end
    return _jj_summary(z_est, loos)
end

# ─────────────────────────────────────────────────────────────────────────────
# Classical shadow Pauli-basis decomposition and O(NU * 2^n) LOO evaluation
# ─────────────────────────────────────────────────────────────────────────────

function _jj_rho_to_pauli_vec!(out::AbstractVector{Float64}, rho::Matrix{ComplexF64}, n::Int)
    dim = 1 << n
    buf = Vector{ComplexF64}(undef, 1 << (2 * n))
    @inbounds for bra in 0:(dim - 1)
        for ket in 0:(dim - 1)
            idx = 0
            for q in 0:(n - 1)
                bk = (ket >> q) & 1
                bb = (bra >> q) & 1
                idx |= ((bk | (bb << 1)) << (2 * q))
            end
            buf[idx + 1] = rho[ket + 1, bra + 1]
        end
    end
    len = length(buf)
    @inbounds for q in 0:(n - 1)
        stride = 1 << (2 * q)
        block = stride << 2
        for base in 0:block:(len - 1)
            for off in 0:(stride - 1)
                i00 = base + off + 1
                i10 = i00 + stride
                i01 = i10 + stride
                i11 = i01 + stride
                a00 = buf[i00]
                a10 = buf[i10]
                a01 = buf[i01]
                a11 = buf[i11]
                buf[i00] = a00 + a11
                buf[i10] = a10 + a01
                buf[i01] = im * (a01 - a10)
                buf[i11] = a00 - a11
            end
        end
    end
    @inbounds for i in eachindex(out)
        out[i] = real(buf[i])
    end
    return out
end

function _jj_pauli_supports(n::Int)
    np = 1 << (2 * n)
    supp = Vector{Int}(undef, np)
    @inbounds for p in 0:(np - 1)
        s = 0
        tmp = p
        for q in 0:(n - 1)
            if (tmp & 3) != 0
                s |= (1 << q)
            end
            tmp >>= 2
        end
        supp[p + 1] = s
    end
    return supp
end

function _jj_shadows_pauli_matrix(h::HistGroup)
    n = h.N
    nu = h.NU
    shadows = get_dense_shadows(h; G=ones(Float64, n))
    C = Matrix{Float64}(undef, 1 << (2 * n), nu)
    Threads.@threads for k in 1:nu
        _jj_rho_to_pauli_vec!(@view(C[:, k]), shadows[k].rho, n)
    end
    return C
end

function _jj_u2_by_support(C::Matrix{Float64}, n::Int)
    np, nu = size(C)
    @assert nu >= 3 "at least 3 random settings are required for k=2 shadow jackknife"
    ns = 1 << n
    supp = _jj_pauli_supports(n)
    U_full = zeros(Float64, ns)
    U_loo = zeros(Float64, ns, nu)
    @inbounds for p in 1:np
        sidx = supp[p] + 1
        s1 = 0.0
        s2 = 0.0
        for k in 1:nu
            ck = C[p, k]
            s1 += ck
            s2 += ck * ck
        end
        U_full[sidx] += s1 * s1 - s2
        for k in 1:nu
            ck = C[p, k]
            d1 = s1 - ck
            d2 = s2 - ck * ck
            U_loo[sidx, k] += d1 * d1 - d2
        end
    end
    scale_full = 1.0 / ((1 << n) * Float64(nu) * Float64(nu - 1))
    scale_loo = 1.0 / ((1 << n) * Float64(nu - 1) * Float64(nu - 2))
    U_full .*= scale_full
    U_loo .*= scale_loo
    return U_full, U_loo
end

@inline function _jj_support_scales!(λ::Vector{Float64}, G::AbstractVector{Float64})
    n = length(G)
    @inbounds begin
        λ[1] = 1.0
        for q in 0:(n - 1)
            denom = 2.0 * G[q + 1] - 1.0
            @assert !iszero(denom) "calibration factor G[$(q + 1)]=$(G[q + 1]) makes 2G-1 zero"
            inv_f = 1.0 / denom
            bit = 1 << q
            for m in 0:(bit - 1)
                λ[bit + m + 1] = λ[m + 1] * inv_f
            end
        end
    end
    return λ
end

function _joint_purity_shadow_stats(g::HistGroup, trivial::HistGroup)
    @assert trivial.NU == g.NU && trivial.N == g.N "target and trivial HistGroups must match in N and NU"
    n, nu = g.N, g.NU
    C = _jj_shadows_pauli_matrix(g)
    U_full, U_loo = _jj_u2_by_support(C, n)

    gmat = _jj_ref_shadow_G_stats(trivial)
    s_g = vec(sum(gmat; dims=1))
    G_buf = Vector{Float64}(undef, n)
    λ = Vector{Float64}(undef, 1 << n)

    @. G_buf = s_g / nu
    _jj_support_scales!(λ, G_buf)
    est = sum(λ[s]^2 * U_full[s] for s in eachindex(λ))

    loos = Vector{Float64}(undef, nu)
    inv_nm1 = 1.0 / (nu - 1)
    @inbounds for k in 1:nu
        for j in 1:n
            G_buf[j] = (s_g[j] - gmat[k, j]) * inv_nm1
        end
        _jj_support_scales!(λ, G_buf)
        acc = 0.0
        for s in eachindex(λ)
            acc += λ[s] * λ[s] * U_loo[s, k]
        end
        loos[k] = acc
    end
    return _jj_summary(est, loos)
end

function _joint_shadow_mbti_stats(g::HistGroup, t::HistGroup)
    @assert t.NU == g.NU && t.N == g.N "target and trivial HistGroups must match in N and NU"
    n, nu = g.N, g.NU
    @assert iseven(n) "bitsnum must be even"
    np = n ÷ 2
    odd_order = [2i - 1 for i in 1:np]
    even_order = [2i for i in 1:np]

    odd_g = reduce_to_subsystem(g, odd_order)
    even_g = reduce_to_subsystem(g, even_order)

    C_full = _jj_shadows_pauli_matrix(g)
    C_odd = _jj_shadows_pauli_matrix(odd_g)
    C_evn = _jj_shadows_pauli_matrix(even_g)

    U_full, U_full_loo = _jj_u2_by_support(C_full, n)
    U_odd, U_odd_loo = _jj_u2_by_support(C_odd, np)
    U_evn, U_evn_loo = _jj_u2_by_support(C_evn, np)

    ns_full = 1 << n
    A_ref = zeros(Float64, ns_full, nu)
    supp_full = _jj_pauli_supports(n)
    swap_pref = 1.0 / (1 << np)
    @inbounds for p in 0:(1 << (2 * n) - 1)
        matched = true
        for pair in 0:(np - 1)
            q1 = (p >> (4 * pair)) & 3
            q2 = (p >> (4 * pair + 2)) & 3
            if q1 != q2
                matched = false
                break
            end
        end
        matched || continue
        sidx = supp_full[p + 1] + 1
        for k in 1:nu
            A_ref[sidx, k] += swap_pref * C_full[p + 1, k]
        end
    end
    A_ref_tot = vec(sum(A_ref; dims=2))

    odd_mask = 0
    for q in odd_order
        odd_mask |= (1 << (q - 1))
    end
    sigma = [iseven(count_ones(s & odd_mask)) ? 1.0 : -1.0 for s in 0:(ns_full - 1)]

    gmat = _jj_ref_shadow_G_stats(t)
    s_g = vec(sum(gmat; dims=1))

    G_full = Vector{Float64}(undef, n)
    G_odd = Vector{Float64}(undef, np)
    G_evn = Vector{Float64}(undef, np)
    λ_full = Vector{Float64}(undef, ns_full)
    λ_odd = Vector{Float64}(undef, 1 << np)
    λ_evn = Vector{Float64}(undef, 1 << np)

    @. G_full = s_g / nu
    @inbounds for p in 1:np
        G_odd[p] = G_full[odd_order[p]]
        G_evn[p] = G_full[even_order[p]]
    end
    _jj_support_scales!(λ_full, G_full)
    _jj_support_scales!(λ_odd, G_odd)
    _jj_support_scales!(λ_evn, G_evn)

    R_est = sum(λ_full[s] * (A_ref_tot[s] / nu) for s in 1:ns_full)
    ZT_num_est = sum(sigma[s] * λ_full[s]^2 * U_full[s] for s in 1:ns_full)
    P_odd_est = sum(λ_odd[s]^2 * U_odd[s] for s in eachindex(λ_odd))
    P_evn_est = sum(λ_evn[s]^2 * U_evn[s] for s in eachindex(λ_evn))
    P_avg_est = 0.5 * (P_odd_est + P_evn_est)
    zr_est = R_est / sqrt(P_avg_est)
    zt_est = ZT_num_est / (P_avg_est^1.5)

    zr_loos = Vector{Float64}(undef, nu)
    zt_loos = Vector{Float64}(undef, nu)
    inv_nm1 = 1.0 / (nu - 1)
    @inbounds for k in 1:nu
        for j in 1:n
            G_full[j] = (s_g[j] - gmat[k, j]) * inv_nm1
        end
        for p in 1:np
            G_odd[p] = G_full[odd_order[p]]
            G_evn[p] = G_full[even_order[p]]
        end
        _jj_support_scales!(λ_full, G_full)
        _jj_support_scales!(λ_odd, G_odd)
        _jj_support_scales!(λ_evn, G_evn)

        r_val = 0.0
        zt_val = 0.0
        for s in 1:ns_full
            ls = λ_full[s]
            r_val += ls * (A_ref_tot[s] - A_ref[s, k]) * inv_nm1
            zt_val += sigma[s] * ls * ls * U_full_loo[s, k]
        end
        p_odd = 0.0
        p_evn = 0.0
        for s in eachindex(λ_odd)
            lo = λ_odd[s]
            le = λ_evn[s]
            p_odd += lo * lo * U_odd_loo[s, k]
            p_evn += le * le * U_evn_loo[s, k]
        end
        p_avg = 0.5 * (p_odd + p_evn)
        zr_loos[k] = r_val / sqrt(p_avg)
        zt_loos[k] = zt_val / (p_avg^1.5)
    end
    return _jj_summary(zr_est, zr_loos), _jj_summary(zt_est, zt_loos)
end

# ─────────────────────────────────────────────────────────────────────────────
# Public convenience wrappers (bias-corrected + joint calibration resampling)
# ─────────────────────────────────────────────────────────────────────────────

"""
    joint_purity_hamming(g::HistGroup; trivial=nothing, is_mitigation=false) -> (val, sem)

Hamming subsystem purity with joint leave-one-setting-out resampling on
`(g, trivial)` and jackknife bias correction when `is_mitigation=true`.
"""
function joint_purity_hamming(
    g::HistGroup;
    trivial::Union{Nothing,HistGroup}=nothing,
    is_mitigation::Bool=false,
)
    if !is_mitigation
        return get_purity_hamming(
            g; is_mitigation=false, is_compute_sem=true, is_show_progress=false,
        )
    end
    @assert !isnothing(trivial) "is_mitigation=true requires a trivial HistGroup"
    est, bias, sem = _joint_purity_hamming_stats(g, trivial)
    return est - bias, sem
end

"""
    joint_purity_shadow(g::HistGroup; trivial=nothing, is_mitigation=false) -> (val, sem)

Classical-shadow subsystem purity with joint leave-one-setting-out resampling
on `(g, trivial)` and jackknife bias correction when `is_mitigation=true`.
"""
function joint_purity_shadow(
    g::HistGroup;
    trivial::Union{Nothing,HistGroup}=nothing,
    is_mitigation::Bool=false,
)
    if !is_mitigation
        return get_purity_shadow(
            g, nothing; is_compute_sem=true, is_show_progress=false,
        )
    end
    @assert !isnothing(trivial) "is_mitigation=true requires a trivial HistGroup"
    est, bias, sem = _joint_purity_shadow_stats(g, trivial)
    return est - bias, sem
end

"""
    joint_zr_hamming(g::HistGroup, t, is_mitigation::Bool) -> (z_r_jack, bias, sem)

Normalized reflection invariant `Z_R` (Hamming) with jackknife bias correction.
When `is_mitigation=true`, jointly resamples `(g, t)` to propagate reference
calibration uncertainty.
"""
function joint_zr_hamming(g::HistGroup, t::Union{Nothing,HistGroup}, is_mitigation::Bool)
    if !is_mitigation
        v, b, s = get_z_r_hamming(
            g; trivial=nothing, is_mitigation=false, is_compute_sem=true, is_show_progress=false,
        )
        return (v - b, b, s)
    end
    @assert !isnothing(t) "is_mitigation=true requires a trivial HistGroup"
    v, b, s = _joint_zr_hamming_stats(g, t)
    return (v - b, b, s)
end

"""
    joint_zt_hamming(g1, g2; t1=nothing, t2=nothing, is_mitigation=false, m=is_mitigation) -> (z_t_jack, bias, sem)

Normalized time-reversal invariant `Z_T` (Hamming) with jackknife bias
correction. When mitigated, jointly resamples `(g1, g2, t1, t2)` to propagate
reference calibration uncertainty.
"""
function joint_zt_hamming(
    g1::HistGroup,
    g2::HistGroup;
    t1::Union{Nothing,HistGroup}=nothing,
    t2::Union{Nothing,HistGroup}=nothing,
    is_mitigation::Bool=false,
    m::Bool=is_mitigation,
)
    if !m
        v, b, s = get_z_t_hamming(
            g1, g2; trivial1=nothing, trivial2=nothing,
            is_mitigation=false, is_compute_sem=true, is_show_progress=false,
        )
        return (v - b, b, s)
    end
    @assert !isnothing(t1) && !isnothing(t2) "mitigation requires both t1 and t2 HistGroups"
    v, b, s = _joint_zt_hamming_stats(g1, g2, t1, t2)
    return (v - b, b, s)
end

"""
    joint_shadow_mbti(g::HistGroup, t, is_mitigation::Bool) -> (vr_jack, sr, vt_jack, st)

Computes both `Z_R` and `Z_T` classical-shadow MBTIs with jackknife bias
correction, sharing the Pauli-basis decomposition. When `is_mitigation=true`,
jointly resamples `(g, t)` to propagate CRM calibration uncertainty.
"""
function joint_shadow_mbti(g::HistGroup, t::Union{Nothing,HistGroup}, is_mitigation::Bool)
    if !is_mitigation
        vr, br, sr = get_z_r_shadow(g, nothing; is_compute_sem=true, is_show_progress=false)
        vt, bt, st = get_z_t_shadow(g, nothing; is_compute_sem=true, is_show_progress=false)
        return (vr - br, sr, vt - bt, st)
    end
    @assert !isnothing(t) "is_mitigation=true requires a trivial HistGroup"
    (vr, br, sr), (vt, bt, st) = _joint_shadow_mbti_stats(g, t)
    return (vr - br, sr, vt - bt, st)
end
