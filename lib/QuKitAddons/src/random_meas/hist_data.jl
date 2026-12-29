# Histogram data model (hist-v1).
#
# Convention (matches qmeas hist-v1 and RandomMeasAdd):
# - key is a UInt64 integer; bit j-1 (0-based, i.e., (key >> (j - 1)) & 1)
#   is the value of column j (1-based) in flattened measurement order.
# - Each setting stores sorted unique keys and non-negative weights summing to nm (shots).
# - settings has shape (NU, N, 2, 2), holding the local measurement unitaries.

export HistData, HistGroup, hist_bit, hist_dist, reduce_to_subsystem, permute_hist_keys

"""Histogram data for a single random-measurement setting."""
struct HistData
    keys::Vector{UInt64}
    counts::Vector{Int64}
    nm::Int
    n::Int
    function HistData(keys, counts, nm, n)
        @assert length(keys) == length(counts) "keys/counts length mismatch"
        @assert issorted(keys) "keys must be sorted ascending"
        @assert sum(counts) == nm "sum(counts)=$(sum(counts)) != shots=$nm"
        @assert all(>=(0), counts) "counts must be non-negative"
        @assert 0 <= n <= 64 "n=$n out of UInt64 key range"
        new(Vector{UInt64}(keys), Vector{Int64}(counts), Int(nm), Int(n))
    end
end

"""Histogram group for a full SettingRun (NU settings, N qubits, NM shots/setting)."""
struct HistGroup
    measurements::Vector{HistData}
    settings::Array{ComplexF64,4}
    N::Int
    NU::Int
    NM::Int
    function HistGroup(measurements, settings, N, NU, NM)
        @assert length(measurements) == NU "number of measurements must equal NU"
        @assert size(settings) == (NU, N, 2, 2) "settings shape must be (NU, N, 2, 2)"
        for d in measurements
            @assert d.n == N && d.nm == NM "HistData n/nm must match HistGroup"
        end
        new(Vector{HistData}(measurements), Array{ComplexF64,4}(settings), Int(N), Int(NU), Int(NM))
    end
end

"""Return bit `j` (1-based) of `key` as 0 or 1."""
@inline hist_bit(key::UInt64, j::Int) = Int((key >> (j - 1)) & 0x1)

"""Hamming distance between two histogram keys."""
@inline hist_dist(a::UInt64, b::UInt64) = count_ones(a ⊻ b)

"""
    reduce_to_subsystem(h::HistGroup, cols::AbstractVector{Int}) -> HistGroup

Marginalize a `HistGroup` onto columns `cols` (1-based), reordering bits and
slicing `settings` to match the order of `cols`.
"""
function reduce_to_subsystem(h::HistGroup, cols::AbstractVector{Int})
    @assert all(1 .<= cols .<= h.N) "column index out of range"
    @assert length(unique(cols)) == length(cols) "columns must be unique"
    ms = map(h.measurements) do d
        agg = Dict{UInt64,Int64}()
        for (k, c) in zip(d.keys, d.counts)
            nk = UInt64(0)
            for (p, c0) in enumerate(cols)
                nk |= UInt64(hist_bit(k, c0)) << (p - 1)
            end
            agg[nk] = get(agg, nk, 0) + c
        end
        ks = sort!(collect(keys(agg)))
        HistData(ks, Int64[agg[k] for k in ks], d.nm, length(cols))
    end
    return HistGroup(ms, h.settings[:, cols, :, :], length(cols), h.NU, h.NM)
end

"""
    permute_hist_keys(keys, perm, N) -> Vector{UInt64}

Permute bit columns: new column `j` receives old column `perm[j]` (1-based).
"""
function permute_hist_keys(keys::AbstractVector{UInt64}, perm::AbstractVector{Int}, N::Int)
    @assert sort(perm) == collect(1:N) "perm must be a permutation of 1:N"
    return map(keys) do k
        nk = UInt64(0)
        for (j, p) in enumerate(perm)
            nk |= UInt64(hist_bit(k, p)) << (j - 1)
        end
        nk
    end
end
