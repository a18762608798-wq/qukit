# Matrix-free streaming factorized classical-shadow Pauli/Hamiltonian estimation.
#
# Bit convention matches HistData / HistGroup:
# character j (1-based) of each Pauli string corresponds to column j (hist_bit(k, j)),
# measurement unitary h.settings[s, j, :, :], and calibration weight G[j].

export get_pauli_expect_factorized, get_hamiltonian_expect_factorized

struct _ParsedPauli
    sites::Vector{Int}
    axes::Vector{UInt8} # 0x01 => X, 0x02 => Y, 0x03 => Z
    mask::UInt64
end

function _compute_shadow_alphas(G::AbstractVector{<:Real}, N::Int)::Vector{Float64}
    @assert length(G) == N "G length must equal N=$N, got $(length(G))."
    alphas = Vector{Float64}(undef, N)
    @inbounds for j in 1:N
        denom = 2.0 * Float64(G[j]) - 1.0
        @assert !iszero(denom) "calibration factor G[$j]=$(G[j]) makes 2G-1 zero."
        alphas[j] = 3.0 / denom
    end
    return alphas
end

function _parse_paulis(paulis::AbstractVector{<:AbstractString}, N::Int)
    M = length(paulis)
    parsed = Vector{_ParsedPauli}(undef, M)
    unique_masks = UInt64[]
    mask_to_idx = Dict{UInt64,Int}()
    mask_idx = Vector{Int}(undef, M)

    for (m, p) in enumerate(paulis)
        if length(p) != N
            throw(ArgumentError("Pauli string length must equal N=$N, item $m has length $(length(p)): \"$p\""))
        end
        sites = Int[]
        axes = UInt8[]
        mask = UInt64(0)
        for (j, ch) in enumerate(p)
            if ch == 'I'
                continue
            elseif ch == 'X'
                push!(sites, j); push!(axes, 0x01); mask |= UInt64(1) << (j - 1)
            elseif ch == 'Y'
                push!(sites, j); push!(axes, 0x02); mask |= UInt64(1) << (j - 1)
            elseif ch == 'Z'
                push!(sites, j); push!(axes, 0x03); mask |= UInt64(1) << (j - 1)
            else
                throw(ArgumentError("invalid Pauli character '$ch' in \"$p\" (allowed: I, X, Y, Z)"))
            end
        end
        parsed[m] = _ParsedPauli(sites, axes, mask)
        mi = get(mask_to_idx, mask, 0)
        if mi == 0
            push!(unique_masks, mask)
            mi = length(unique_masks)
            mask_to_idx[mask] = mi
        end
        mask_idx[m] = mi
    end

    return parsed, unique_masks, mask_idx
end

@inline function _fill_setting_geom!(
    geom::Matrix{Float64},
    settings::Array{ComplexF64,4},
    s::Int,
    alphas::Vector{Float64},
    N::Int,
)
    @inbounds for j in 1:N
        u0 = settings[s, j, 1, 1]
        u1 = settings[s, j, 1, 2]
        c = u0 * conj(u1)
        αj = alphas[j]
        geom[1, j] = αj * (2.0 * real(c))       # X
        geom[2, j] = αj * (2.0 * imag(c))       # Y
        geom[3, j] = αj * (abs2(u0) - abs2(u1)) # Z
    end
    return geom
end

@inline function _hist_parity_expect(d::HistData, mask::UInt64)::Float64
    iszero(mask) && return 1.0
    acc = Int64(0)
    ks = d.keys
    cs = d.counts
    @inbounds for idx in eachindex(ks, cs)
        acc += iseven(count_ones(ks[idx] & mask)) ? cs[idx] : -cs[idx]
    end
    return Float64(acc) / Float64(d.nm)
end

@inline function _pauli_geom_factor(geom::Matrix{Float64}, p::_ParsedPauli)::Float64
    g = 1.0
    sites = p.sites
    axes = p.axes
    @inbounds for idx in eachindex(sites, axes)
        g *= geom[axes[idx], sites[idx]]
    end
    return g
end

"""
    get_pauli_expect_factorized(h::HistGroup, paulis; G=ones(Float64, h.N)) -> Vector{Float64}
    get_pauli_expect_factorized(h::HistGroup, pauli::AbstractString; G=ones(Float64, h.N)) -> Float64

Matrix-free streaming factorized classical-shadow expectation estimator for one
or more Pauli strings on a `HistGroup`.
"""
function get_pauli_expect_factorized(
    h::HistGroup,
    paulis::AbstractVector{<:AbstractString};
    G::AbstractVector{<:Real}=ones(Float64, h.N),
)::Vector{Float64}
    N = h.N
    NU = h.NU
    @assert NU >= 1 "HistGroup must contain at least 1 setting"
    alphas = _compute_shadow_alphas(G, N)
    parsed, unique_masks, mask_idx = _parse_paulis(paulis, N)

    M = length(paulis)
    M == 0 && return Float64[]
    K = length(unique_masks)

    nchunks = min(NU, max(1, Threads.nthreads()))
    chunk_size = cld(NU, nchunks)
    chunk_sums = [zeros(Float64, M) for _ in 1:nchunks]

    Threads.@threads for c in 1:nchunks
        s_start = (c - 1) * chunk_size + 1
        s_end = min(c * chunk_size, NU)
        s_start > s_end && continue

        local_acc = chunk_sums[c]
        geom = Matrix{Float64}(undef, 3, N)
        parity_vals = Vector{Float64}(undef, K)
        parity_ready = Vector{Bool}(undef, K)

        for s in s_start:s_end
            _fill_setting_geom!(geom, h.settings, s, alphas, N)
            fill!(parity_ready, false)
            d = h.measurements[s]
            @inbounds for m in 1:M
                g = _pauli_geom_factor(geom, parsed[m])
                iszero(g) && continue
                mi = mask_idx[m]
                if !parity_ready[mi]
                    parity_vals[mi] = _hist_parity_expect(d, unique_masks[mi])
                    parity_ready[mi] = true
                end
                local_acc[m] += g * parity_vals[mi]
            end
        end
    end

    total = zeros(Float64, M)
    for c in 1:nchunks
        total .+= chunk_sums[c]
    end
    total ./= NU
    return total
end

function get_pauli_expect_factorized(
    h::HistGroup,
    pauli::AbstractString;
    G::AbstractVector{<:Real}=ones(Float64, h.N),
)::Float64
    return get_pauli_expect_factorized(h, [pauli]; G=G)[1]
end

"""
    get_hamiltonian_expect_factorized(h::HistGroup, paulis, coeffs;
                                      G=ones(Float64, h.N), is_compute_sem=false)

Matrix-free streaming factorized classical-shadow expectation value for
`H = ∑_m coeffs[m] * P_m`. Returns `est` or `(est, sem)` when `is_compute_sem=true`.
"""
function get_hamiltonian_expect_factorized(
    h::HistGroup,
    paulis::AbstractVector{<:AbstractString},
    coeffs::AbstractVector{<:Real};
    G::AbstractVector{<:Real}=ones(Float64, h.N),
    is_compute_sem::Bool=false,
)
    N = h.N
    NU = h.NU
    @assert NU >= 1 "HistGroup must contain at least 1 setting"
    @assert length(paulis) == length(coeffs) "paulis and coeffs lengths must match"
    alphas = _compute_shadow_alphas(G, N)
    parsed, unique_masks, mask_idx = _parse_paulis(paulis, N)

    M = length(paulis)
    if M == 0
        per_setting_ests = zeros(Float64, NU)
        est = 0.0
        return is_compute_sem ? (est, std(per_setting_ests) / sqrt(NU)) : est
    end

    coeffs_f64 = Float64[Float64(c) for c in coeffs]
    K = length(unique_masks)
    per_setting_ests = Vector{Float64}(undef, NU)

    nchunks = min(NU, max(1, Threads.nthreads()))
    chunk_size = cld(NU, nchunks)

    Threads.@threads for c in 1:nchunks
        s_start = (c - 1) * chunk_size + 1
        s_end = min(c * chunk_size, NU)
        s_start > s_end && continue

        geom = Matrix{Float64}(undef, 3, N)
        parity_vals = Vector{Float64}(undef, K)
        parity_ready = Vector{Bool}(undef, K)

        for s in s_start:s_end
            _fill_setting_geom!(geom, h.settings, s, alphas, N)
            fill!(parity_ready, false)
            d = h.measurements[s]
            s_acc = 0.0
            @inbounds for m in 1:M
                coeff = coeffs_f64[m]
                iszero(coeff) && continue
                g = _pauli_geom_factor(geom, parsed[m])
                iszero(g) && continue
                mi = mask_idx[m]
                if !parity_ready[mi]
                    parity_vals[mi] = _hist_parity_expect(d, unique_masks[mi])
                    parity_ready[mi] = true
                end
                s_acc += coeff * g * parity_vals[mi]
            end
            @inbounds per_setting_ests[s] = s_acc
        end
    end

    est = mean(per_setting_ests)
    if is_compute_sem
        sem = std(per_setting_ests) / sqrt(NU)
        return est, sem
    else
        return est
    end
end
