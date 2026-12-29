# Robust and standard Hamming kernel estimators on HistData.

export get_overlap_robust, get_overlap, get_reflect_hamming, get_reflect_robust,
       get_reversal_hamming

"""
    get_overlap_robust(data1::HistData, data2::HistData, xs, ys; apply_bias_correction=false) -> Float64

Single-setting calibrated Hamming overlap:
`(1 / (NM₁ NM₂)) ∑_{a,b} w_a w_b ∏_i g_i(s^a_i, s^b_i)` where `g_i` is `xs[i]` on match
and `ys[i]` on mismatch. When `apply_bias_correction=true`, subtracts the diagonal
self-pairing term `(∏ xs) / (NM - 1)` for unbiased purity estimation.
"""
function get_overlap_robust(
    data1::HistData,
    data2::HistData,
    xs::AbstractVector{Float64},
    ys::AbstractVector{Float64};
    apply_bias_correction::Bool=false,
)
    N = data1.n
    @assert N == data2.n "qubit counts must match"
    @assert length(xs) == length(ys) == N "kernel weight lengths must equal N"
    nm1, nm2 = data1.nm, data2.nm
    raw = 0.0
    @inbounds for (ka, wa) in zip(data1.keys, data1.counts)
        for (kb, wb) in zip(data2.keys, data2.counts)
            diff = ka ⊻ kb
            prod_val = 1.0
            for i in 1:N
                prod_val *= iszero((diff >> (i - 1)) & 0x1) ? xs[i] : ys[i]
            end
            raw += wa * wb * prod_val
        end
    end
    raw /= nm1 * nm2

    if apply_bias_correction
        @assert nm1 == nm2 "bias correction requires equal shot counts"
        NM = nm1
        @assert NM >= 2 "bias correction requires at least 2 shots per setting"
        return raw * NM^2 / (NM * (NM - 1)) - prod(xs) / (NM - 1)
    end
    return raw
end

"""
    get_overlap(data1::HistData, data2::HistData; apply_bias_correction=false) -> Float64

Single-setting standard Hamming overlap (`x = 2`, `y = -1`).
"""
function get_overlap(
    data1::HistData,
    data2::HistData;
    apply_bias_correction::Bool=false,
)
    N = data1.n
    return get_overlap_robust(
        data1, data2, fill(2.0, N), fill(-1.0, N);
        apply_bias_correction=apply_bias_correction,
    )
end

"""
    get_reflect_hamming(data::HistData) -> Float64

Single-setting standard Hamming reflection estimate on adjacent pairs `(2p-1, 2p)`.
"""
function get_reflect_hamming(data::HistData)
    N = data.n
    np = N ÷ 2
    @assert 2 * np == N "reflect requires an even number of qubits"
    ssum = 0.0
    pref = 2.0^np
    @inbounds for (k, w) in zip(data.keys, data.counts)
        D = 0
        for p in 1:np
            D += hist_bit(k, 2p - 1) != hist_bit(k, 2p)
        end
        ssum += w * pref * (-2.0)^(-D)
    end
    return ssum / data.nm
end

"""
    get_reflect_robust(data::HistData, as, bs, xs, ys) -> Float64

Single-setting calibrated Hamming reflection estimate for mirror pairs `(as[p], bs[p])`.
"""
function get_reflect_robust(
    data::HistData,
    as::AbstractVector{Int},
    bs::AbstractVector{Int},
    xs::AbstractVector{Float64},
    ys::AbstractVector{Float64},
)
    np = length(as)
    @assert length(bs) == np "pair index vectors must have equal length"
    @assert length(xs) == length(ys) == np "kernel weight lengths must equal pair count"
    ssum = 0.0
    @inbounds for (k, w) in zip(data.keys, data.counts)
        prod_val = 1.0
        for p in 1:np
            prod_val *= hist_bit(k, as[p]) == hist_bit(k, bs[p]) ? xs[p] : ys[p]
        end
        ssum += w * prod_val
    end
    return ssum / data.nm
end

"""
    get_reversal_hamming(data1::HistData, data2::HistData) -> Float64

Single-setting paired cross-overlap (`Z_T` numerator) with standard Hamming kernel
and no diagonal bias correction.
"""
function get_reversal_hamming(data1::HistData, data2::HistData)
    return get_overlap(data1, data2; apply_bias_correction=false)
end
