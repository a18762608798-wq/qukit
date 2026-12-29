export fill_idle_bases, derandomize_pauli, optimize_joint_qwc

const _DESIGN_DEFAULT_EXPANSION_CANDIDATES = 96
const _DESIGN_DEFAULT_MAX_ITERATIONS = 80
const _DESIGN_DEFAULT_SHOT_SWEEPS = 4
const _DESIGN_DEFAULT_TOLERANCE = 1e-12

# Single-qubit Pauli encoding matching qmeas/joint_qwc: I=0, X=1, Y=2, Z=3.
@inline function _pauli_code(p::PauliString{W}, q::Int) where {W}
    w = ((q - 1) >>> 6) + 1
    b = (q - 1) & 63
    @inbounds x = (p.xmask[w] >>> b) & UInt64(1)
    @inbounds z = (p.zmask[w] >>> b) & UInt64(1)
    if x == 0
        return z == 0 ? 0x00 : 0x03
    else
        return z == 0 ? 0x01 : 0x02
    end
end

@inline function _valid_word_mask(nqubits::Int, w::Int, ::Val{W}) where {W}
    w < W && return typemax(UInt64)
    rem = nqubits & 63
    return rem == 0 ? typemax(UInt64) : (UInt64(1) << rem) - UInt64(1)
end

@inline function _is_full_xyz(p::PauliString{W}) where {W}
    @inbounds for w in 1:W
        (p.xmask[w] | p.zmask[w]) == _valid_word_mask(p.nqubits, w, Val(W)) || return false
    end
    return true
end

@inline function _set_pauli_axis(p::PauliString{W}, q::Int, axis::UInt8) where {W}
    w = ((q - 1) >>> 6) + 1
    bit = UInt64(1) << ((q - 1) & 63)
    nb = ~bit
    xbit = (axis == 0x01 || axis == 0x02) ? bit : UInt64(0)
    zbit = (axis == 0x02 || axis == 0x03) ? bit : UInt64(0)
    xmask = ntuple(i -> @inbounds(i == w ? (p.xmask[i] & nb) | xbit : p.xmask[i]), Val(W))
    zmask = ntuple(i -> @inbounds(i == w ? (p.zmask[i] & nb) | zbit : p.zmask[i]), Val(W))
    return PauliString{W}(p.nqubits, xmask, zmask)
end

function _pauli_codes_matrix(terms::Vector{PauliString{W}}, nqubits::Int) where {W}
    m = length(terms)
    codes = Matrix{UInt8}(undef, m, nqubits)
    @inbounds for q in 1:nqubits
        w = ((q - 1) >>> 6) + 1
        b = (q - 1) & 63
        for i in 1:m
            t = terms[i]
            x = (t.xmask[w] >>> b) & UInt64(1)
            z = (t.zmask[w] >>> b) & UInt64(1)
            codes[i, q] = x == 0 ? (z == 0 ? 0x00 : 0x03) : (z == 0 ? 0x01 : 0x02)
        end
    end
    return codes
end

function _codes_to_pauli(codes::AbstractVector{UInt8}, nqubits::Int, ::Val{0})
    return PauliString{0}(nqubits, (), ())
end

function _codes_to_pauli(codes::AbstractVector{UInt8}, nqubits::Int, ::Val{1})
    x = UInt64(0)
    z = UInt64(0)
    @inbounds for q in 1:nqubits
        c = codes[q]
        bit = UInt64(1) << (q - 1)
        if c == 0x01
            x |= bit
        elseif c == 0x02
            x |= bit
            z |= bit
        elseif c == 0x03
            z |= bit
        end
    end
    return PauliString{1}(nqubits, (x,), (z,))
end

function _codes_to_pauli(codes::AbstractVector{UInt8}, nqubits::Int, ::Val{W}) where {W}
    xwords = zeros(UInt64, W)
    zwords = zeros(UInt64, W)
    @inbounds for q in 1:nqubits
        c = codes[q]
        c == 0x00 && continue
        w = ((q - 1) >>> 6) + 1
        bit = UInt64(1) << ((q - 1) & 63)
        if c == 0x01
            xwords[w] |= bit
        elseif c == 0x02
            xwords[w] |= bit
            zwords[w] |= bit
        elseif c == 0x03
            zwords[w] |= bit
        end
    end
    return PauliString{W}(nqubits, ntuple(i -> @inbounds(xwords[i]), Val(W)), ntuple(i -> @inbounds(zwords[i]), Val(W)))
end

function _fill_idle_default_z(p::PauliString{W}) where {W}
    W == 0 && return p
    xmask = p.xmask
    zmask = ntuple(Val(W)) do w
        @inbounds begin
            valid = _valid_word_mask(p.nqubits, w, Val(W))
            idle = valid & ~(p.xmask[w] | p.zmask[w])
            p.zmask[w] | idle
        end
    end
    return PauliString{W}(p.nqubits, xmask, zmask)
end

function _within_pow3_limit(num_bases::Int, nqubits::Int)
    num_bases >= 1 || return false
    limit = 1
    max_div3 = div(typemax(Int), 3)
    for _ in 1:nqubits
        limit >= num_bases && return true
        limit > max_div3 && return true
        limit *= 3
    end
    return num_bases <= limit
end

@inline function _pauli_sort_key_less(a::PauliString{W}, b::PauliString{W}) where {W}
    @inbounds for q in 1:a.nqubits
        ca = _pauli_code(a, q)
        cb = _pauli_code(b, q)
        ca != cb && return ca < cb
    end
    return false
end

"""
    fill_idle_bases(h::PauliSum{W}, bases::AbstractVector{<:PauliString}) -> Vector{PauliString{W}}

Fill idle (`'I'`) qubits in QWC measurement bases with `'X'`, `'Y'`, or `'Z'`
using deterministic greedy selection to increase cross-term coverage without
breaking compatibility with any fixed non-identity axis of each basis.

Ties favor `'Z'`. The input `bases` vector is not mutated.
"""
function fill_idle_bases(h::PauliSum{W}, bases::AbstractVector{<:PauliString}) where {W}
    nb = length(bases)
    nb == 0 && return PauliString{W}[]

    n = h.nqubits
    typed_bases = Vector{PauliString{W}}(undef, nb)
    @inbounds for g in 1:nb
        b = bases[g]
        b.nqubits == n || throw(DimensionMismatch(
            "basis $g has $(b.nqubits) qubits, expected $n",
        ))
        typed_bases[g] = b::PauliString{W}
    end

    m = length(h.terms)
    if m == 0 || n == 0
        return PauliString{W}[_fill_idle_default_z(b) for b in typed_bases]
    end

    codes = _pauli_codes_matrix(h.terms, n)
    pow3_neg = Vector{Float64}(undef, n + 1)
    pow3_neg[1] = 1.0
    @inbounds for k in 1:n
        pow3_neg[k + 1] = pow3_neg[k] / 3.0
    end

    # Initial coverage baseline counts idle positions as default Z.
    hit_counts = zeros(Int, m)
    default_filled = Vector{PauliString{W}}(undef, nb)
    @inbounds for g in 1:nb
        eff_b = _fill_idle_default_z(typed_bases[g])
        default_filled[g] = eff_b
        for i in 1:m
            if qwc_commutes(eff_b, h.terms[i])
                hit_counts[i] += 1
            end
        end
    end

    filled = Vector{PauliString{W}}(undef, nb)
    cur = Vector{UInt8}(undef, n)
    idle_qubits = Int[]
    sizehint!(idle_qubits, n)
    active = Int[]
    next_active = Int[]
    sizehint!(active, m)
    sizehint!(next_active, m)
    rem_non_id = Vector{Int}(undef, m)
    term_weight = Vector{Float64}(undef, m)

    @inbounds for g in 1:nb
        b = typed_bases[g]
        empty!(idle_qubits)
        for q in 1:n
            c = _pauli_code(b, q)
            cur[q] = c
            c == 0x00 && push!(idle_qubits, q)
        end

        if isempty(idle_qubits)
            filled[g] = b
            continue
        end

        # Remove this group's default-Z coverage before greedily refilling idle axes.
        old_eff = default_filled[g]
        for i in 1:m
            if qwc_commutes(old_eff, h.terms[i])
                hit_counts[i] -= 1
            end
            term_weight[i] = 1.0 / (1.0 + hit_counts[i])^2
        end

        # Keep terms compatible with all fixed (non-idle) axes.
        empty!(active)
        for i in 1:m
            ok = true
            for q in 1:n
                cq = cur[q]
                if cq != 0x00
                    tc = codes[i, q]
                    if tc != 0x00 && tc != cq
                        ok = false
                        break
                    end
                end
            end
            ok && push!(active, i)
        end

        # Count non-identity entries among idle qubits once per group.
        for i in active
            cnt = 0
            for q in idle_qubits
                cnt += codes[i, q] != 0x00
            end
            rem_non_id[i] = cnt
        end

        for q in idle_qubits
            if isempty(active)
                cur[q] = 0x03
                continue
            end

            score_z = 0.0
            score_x = 0.0
            score_y = 0.0
            for i in active
                tc = codes[i, q]
                if tc != 0x00
                    rem_non_id[i] -= 1
                end
                w = term_weight[i] * pow3_neg[rem_non_id[i] + 1]
                if tc == 0x00
                    score_z += w
                    score_x += w
                    score_y += w
                elseif tc == 0x03
                    score_z += w
                elseif tc == 0x01
                    score_x += w
                else
                    score_y += w
                end
            end

            # Favor Z on ties (matching derand.py).
            best_b = 0x03
            best_score = score_z
            if score_x > best_score + 1e-12
                best_score = score_x
                best_b = 0x01
            end
            if score_y > best_score + 1e-12
                best_score = score_y
                best_b = 0x02
            end

            cur[q] = best_b
            empty!(next_active)
            for i in active
                tc = codes[i, q]
                if tc == 0x00 || tc == best_b
                    push!(next_active, i)
                end
            end
            active, next_active = next_active, active
        end

        for i in active
            hit_counts[i] += 1
        end
        filled[g] = _codes_to_pauli(cur, n, Val(W))
    end

    return filled
end

"""
    derandomize_pauli(
        h::PauliSum{W},
        num_measurements::Int=100;
        eta::Real=0.9,
        ensure_full_cover::Bool=true,
    ) -> Tuple{Vector{PauliString{W}}, Vector{Int}}

Construct deterministic local Pauli (XYZ) measurement bases using the
Huang-Kueng-Preskill (PRL 2021) derandomization algorithm.

Returns `(unique_bases, weights)` where every basis is fully specified (`'X'`,
`'Y'`, or `'Z'` on every qubit) and `weights` counts how many times each basis
was selected. If `ensure_full_cover=true`, additional greedy bases are appended
until every term in `h` is covered at least once.
"""
function derandomize_pauli(
    h::PauliSum{W},
    num_measurements::Int=100;
    eta::Real=0.9,
    ensure_full_cover::Bool=true,
) where {W}
    m = length(h.terms)
    m > 0 || throw(ArgumentError("PauliSum must not be empty"))
    num_measurements > 0 || throw(ArgumentError("num_measurements must be positive, got $num_measurements"))
    eta_f = Float64(eta)
    (isfinite(eta_f) && eta_f > 0.0) || throw(ArgumentError("eta must be a positive finite real number, got $eta"))

    n = h.nqubits
    if n == 0
        return PauliString{0}[PauliString{0}(0, (), ())], Int[num_measurements]
    end

    codes = _pauli_codes_matrix(h.terms, n)
    term_weights = Vector{Int}(undef, m)
    @inbounds for i in 1:m
        term_weights[i] = weight(h.terms[i])
    end

    pow3_neg = Vector{Float64}(undef, n + 1)
    pow3_neg[1] = 1.0
    @inbounds for k in 1:n
        pow3_neg[k + 1] = pow3_neg[k] / 3.0
    end

    nu = -expm1(-0.5 * eta_f)
    log_future = Vector{Float64}(undef, m)
    @inbounds for i in 1:m
        log_future[i] = log1p(-nu * pow3_neg[term_weights[i] + 1])
    end

    hit_counts = zeros(Int, m)
    log_w = Vector{Float64}(undef, m)
    base_weight = Vector{Float64}(undef, m)
    rem_after = Vector{Int}(undef, m)
    cur = Vector{UInt8}(undef, n)
    active = Int[]
    next_active = Int[]
    sizehint!(active, m)
    sizehint!(next_active, m)

    counts = Dict{PauliString{W},Int}()
    @inbounds for step in 1:num_measurements
        rem_steps = num_measurements - step
        max_log_w = -Inf
        for i in 1:m
            lw = -0.5 * eta_f * hit_counts[i] + rem_steps * log_future[i]
            log_w[i] = lw
            if lw > max_log_w
                max_log_w = lw
            end
        end
        for i in 1:m
            base_weight[i] = exp(log_w[i] - max_log_w)
            rem_after[i] = term_weights[i]
        end

        resize!(active, m)
        for i in 1:m
            active[i] = i
        end

        for q in 1:n
            if isempty(active)
                cur[q] = 0x01
                continue
            end

            gain_x = 0.0
            gain_y = 0.0
            gain_z = 0.0
            for i in active
                tc = codes[i, q]
                if tc != 0x00
                    rem_after[i] -= 1
                end
                gw = base_weight[i] * pow3_neg[rem_after[i] + 1]
                if tc == 0x00
                    gain_x += gw
                    gain_y += gw
                    gain_z += gw
                elseif tc == 0x01
                    gain_x += gw
                elseif tc == 0x02
                    gain_y += gw
                else
                    gain_z += gw
                end
            end

            best_b = 0x01
            best_gain = gain_x
            if gain_y > best_gain
                best_gain = gain_y
                best_b = 0x02
            end
            if gain_z > best_gain
                best_gain = gain_z
                best_b = 0x03
            end

            cur[q] = best_b
            empty!(next_active)
            for i in active
                tc = codes[i, q]
                if tc == 0x00 || tc == best_b
                    push!(next_active, i)
                end
            end
            active, next_active = next_active, active
        end

        basis = _codes_to_pauli(cur, n, Val(W))
        counts[basis] = get(counts, basis, 0) + 1
        for i in active
            hit_counts[i] += 1
        end
    end

    if ensure_full_cover
        @inbounds while true
            seed_idx = 0
            for i in 1:m
                if hit_counts[i] == 0
                    seed_idx = i
                    break
                end
            end
            seed_idx == 0 && break

            for q in 1:n
                cur[q] = codes[seed_idx, q]
            end

            empty!(active)
            for i in 1:m
                ok = true
                for q in 1:n
                    cq = cur[q]
                    if cq != 0x00
                        tc = codes[i, q]
                        if tc != 0x00 && tc != cq
                            ok = false
                            break
                        end
                    end
                end
                ok && push!(active, i)
            end

            for q in 1:n
                cur[q] != 0x00 && continue
                score_x = 0.0
                score_y = 0.0
                score_z = 0.0
                for i in active
                    tc = codes[i, q]
                    s = hit_counts[i] == 0 ? 1e6 : 1.0 / (1.0 + hit_counts[i])
                    if tc == 0x00
                        score_x += s
                        score_y += s
                        score_z += s
                    elseif tc == 0x01
                        score_x += s
                    elseif tc == 0x02
                        score_y += s
                    else
                        score_z += s
                    end
                end

                best_b = 0x03
                best_score = -1.0
                if score_x > best_score
                    best_score = score_x
                    best_b = 0x01
                end
                if score_y > best_score
                    best_score = score_y
                    best_b = 0x02
                end
                if score_z > best_score
                    best_score = score_z
                    best_b = 0x03
                end

                cur[q] = best_b
                empty!(next_active)
                for i in active
                    tc = codes[i, q]
                    if tc == 0x00 || tc == best_b
                        push!(next_active, i)
                    end
                end
                active, next_active = next_active, active
            end

            basis = _codes_to_pauli(cur, n, Val(W))
            counts[basis] = get(counts, basis, 0) + 1
            for i in active
                hit_counts[i] += 1
            end
        end
    end

    unique_bases = collect(keys(counts))
    sort!(unique_bases; lt=_pauli_sort_key_less)
    weights = Int[counts[b] for b in unique_bases]
    return unique_bases, weights
end

# Non-exponential search for an unused full XYZ completion of any term.
# Uses an iterative base-3 odometer over each term's identity positions and
# stops after at most length(used) + 1 distinct candidates per term.
function _unused_completion(
    terms::Vector{PauliString{W}},
    nqubits::Int,
    used::Set{PauliString{W}},
) where {W}
    free = Int[]
    sizehint!(free, nqubits)
    cur_codes = Vector{UInt8}(undef, nqubits)
    digits = UInt8[]
    sizehint!(digits, nqubits)
    max_checks = length(used) + 1

    @inbounds for term in terms
        empty!(free)
        for q in 1:nqubits
            c = _pauli_code(term, q)
            if c == 0x00
                push!(free, q)
                cur_codes[q] = 0x01
            else
                cur_codes[q] = c
            end
        end

        basis = _codes_to_pauli(cur_codes, nqubits, Val(W))
        f = length(free)
        if f == 0
            basis in used || return basis
            continue
        end

        resize!(digits, f)
        fill!(digits, 0x01)
        for _ in 1:max_checks
            basis in used || return basis

            k = 0
            for j in 1:f
                if digits[j] < 0x03
                    k = j
                    break
                end
            end
            k == 0 && break

            for j in 1:(k - 1)
                digits[j] = 0x01
                basis = _set_pauli_axis(basis, free[j], 0x01)
            end
            digits[k] += 0x01
            basis = _set_pauli_axis(basis, free[k], digits[k])
        end
    end

    throw(ArgumentError("num_bases exceeds the number of useful XYZ settings"))
end

function _covered_term_indices(basis::PauliString{W}, terms::Vector{PauliString{W}}) where {W}
    out = Int[]
    @inbounds for i in eachindex(terms)
        if qwc_commutes(basis, terms[i])
            push!(out, i)
        end
    end
    return out
end

function _expand_bases!(
    terms::Vector{PauliString{W}},
    nqubits::Int,
    bases::Vector{PauliString{W}},
    covered_terms::Vector{Vector{Int}},
    shots::Vector{Int},
    effective::Vector{Int},
    used::Set{PauliString{W}},
    rng::AbstractRNG,
    start::Int,
    expansion_candidates::Int,
) where {W}
    m = length(terms)
    num_bases = length(bases)
    cand_codes = Vector{UInt8}(undef, nqubits)
    gain = Vector{Float64}(undef, m)
    best_covered = Int[]
    cand_covered = Int[]
    sizehint!(best_covered, m)
    sizehint!(cand_covered, m)

    half = expansion_candidates >>> 1
    @inbounds for slot in (start + 1):num_bases
        s = shots[slot]
        sf = Float64(s)
        for j in 1:m
            ej = Float64(effective[j])
            gain[j] = sf / (ej * (ej + sf))
        end

        best_score = -Inf
        found = false
        best_basis = bases[1]
        empty!(best_covered)

        for c_idx in 1:expansion_candidates
            if c_idx <= half
                for q in 1:nqubits
                    cand_codes[q] = UInt8(rand(rng, 1:3))
                end
            else
                anchor = terms[rand(rng, 1:m)]
                for q in 1:nqubits
                    tc = _pauli_code(anchor, q)
                    cand_codes[q] = tc == 0x00 ? UInt8(rand(rng, 1:3)) : tc
                end
            end

            cand = _codes_to_pauli(cand_codes, nqubits, Val(W))
            cand in used && continue

            empty!(cand_covered)
            score = 0.0
            for j in 1:m
                if qwc_commutes(cand, terms[j])
                    push!(cand_covered, j)
                    score += gain[j]
                end
            end
            isempty(cand_covered) && continue

            if !found || score > best_score
                found = true
                best_score = score
                best_basis = cand
                copy!(best_covered, cand_covered)
            end
        end

        if found
            bases[slot] = best_basis
            covered_terms[slot] = copy(best_covered)
        else
            fb = _unused_completion(terms, nqubits, used)
            bases[slot] = fb
            covered_terms[slot] = _covered_term_indices(fb, terms)
        end

        push!(used, bases[slot])
        for j in covered_terms[slot]
            effective[j] += s
        end
    end
    return nothing
end

function _axis_sweep!(
    terms::Vector{PauliString{W}},
    nqubits::Int,
    term_ptr::Vector{Int},
    term_qubits::Vector{Int},
    term_axes::Vector{UInt8},
    bases::Vector{PauliString{W}},
    covered_terms::Vector{Vector{Int}},
    shots::Vector{Int},
    effective::Vector{Int},
    used::Set{PauliString{W}},
    rng::AbstractRNG,
    tolerance::Float64,
    basis_codes::Vector{UInt8},
    lost_score::Vector{Float64},
    repaired_score::Matrix{Float64},
    scores::Matrix{Float64},
    perm::Vector{Int},
) where {W}
    m = length(terms)
    num_bases = length(bases)
    moves = 0

    for i in 1:num_bases
        @inbounds perm[i] = i
    end
    shuffle!(rng, perm)

    @inbounds for p_idx in 1:num_bases
        slot = perm[p_idx]
        basis = bases[slot]
        count = shots[slot]
        cf = Float64(count)

        for q in 1:nqubits
            basis_codes[q] = _pauli_code(basis, q)
        end
        fill!(lost_score, 0.0)
        fill!(repaired_score, 0.0)

        for j in 1:m
            lo = term_ptr[j]
            hi = term_ptr[j + 1] - 1
            mismatches = 0
            mm_q = 0
            mm_a = 0x00
            for e in lo:hi
                q = term_qubits[e]
                a = term_axes[e]
                if basis_codes[q] != a
                    mismatches += 1
                    if mismatches == 1
                        mm_q = q
                        mm_a = a
                    else
                        break
                    end
                end
            end

            if mismatches == 0
                ej = effective[j]
                rem = ej - count
                cost = rem > 0 ? cf / (Float64(rem) * Float64(ej)) : Inf
                for e in lo:hi
                    lost_score[term_qubits[e]] += cost
                end
            elseif mismatches == 1
                ej = Float64(effective[j])
                gain = cf / (ej * (ej + cf))
                repaired_score[mm_a, mm_q] += gain
            end
        end

        for q in 1:nqubits
            ls = lost_score[q]
            cur_a = basis_codes[q]
            for a in 1:3
                scores[a, q] = a == cur_a ? -Inf : (repaired_score[a, q] - ls)
            end
        end

        while true
            best_score = -Inf
            best_a = 0
            best_q = 0
            for q in 1:nqubits
                for a in 1:3
                    sc = scores[a, q]
                    if sc > best_score
                        best_score = sc
                        best_a = a
                        best_q = q
                    end
                end
            end
            best_score <= tolerance && break

            scores[best_a, best_q] = -Inf
            cand = _set_pauli_axis(basis, best_q, UInt8(best_a))
            cand in used && continue

            new_cov = _covered_term_indices(cand, terms)
            isempty(new_cov) && continue

            old_cov = covered_terms[slot]
            for j in old_cov
                effective[j] -= count
            end
            for j in new_cov
                effective[j] += count
            end

            delete!(used, basis)
            push!(used, cand)
            bases[slot] = cand
            covered_terms[slot] = new_cov
            moves += 1
            break
        end
    end

    return moves
end

function _shot_sweeps!(
    covered_terms::Vector{Vector{Int}},
    shots::Vector{Int},
    effective::Vector{Int},
    rng::AbstractRNG,
    shot_sweeps::Int,
    tolerance::Float64,
    gains::Vector{Float64},
    perm::Vector{Int},
)
    num_bases = length(shots)
    (num_bases <= 1 || shot_sweeps == 0) && return 0
    max_shots = maximum(shots)
    max_shots <= 1 && return 0

    m = length(effective)
    moves = 0
    step = prevpow(2, max(1, max_shots >>> 1))

    @inbounds while step >= 1
        max_passes = step == 1 ? shot_sweeps : 2
        sf = Float64(step)

        for _ in 1:max_passes
            sweep_moves = 0
            for i in 1:num_bases
                perm[i] = i
            end
            shuffle!(rng, perm)

            for p_idx in 1:num_bases
                donor = perm[p_idx]
                shots[donor] <= step && continue

                d_terms = covered_terms[donor]
                loss = 0.0
                for j in d_terms
                    ej = effective[j]
                    loss += sf / (Float64(ej - step) * Float64(ej))
                end
                for j in d_terms
                    effective[j] -= step
                end

                for j in 1:m
                    ej = Float64(effective[j])
                    gains[j] = sf / (ej * (ej + sf))
                end

                best_recipient = 0
                best_gain = -Inf
                for r in 1:num_bases
                    r == donor && continue
                    sc = 0.0
                    for j in covered_terms[r]
                        sc += gains[j]
                    end
                    if sc > best_gain
                        best_gain = sc
                        best_recipient = r
                    end
                end

                if best_recipient != 0 && best_gain > loss + tolerance
                    for j in covered_terms[best_recipient]
                        effective[j] += step
                    end
                    shots[donor] -= step
                    shots[best_recipient] += step
                    sweep_moves += 1
                else
                    for j in d_terms
                        effective[j] += step
                    end
                end
            end

            moves += sweep_moves
            sweep_moves == 0 && break
        end

        step >>>= 1
    end

    return moves
end

@inline function _objective_inv_effective(effective::Vector{Int})
    obj = 0.0
    @inbounds for ej in effective
        obj += 1.0 / ej
    end
    return obj
end

"""
    optimize_joint_qwc(
        h::PauliSum{W},
        bases::AbstractVector{<:PauliString},
        num_bases::Int,
        total_shots::Int;
        rng::AbstractRNG=Random.default_rng(),
        expansion_candidates::Int=96,
        max_iterations::Int=80,
        shot_sweeps::Int=4,
        tolerance::Real=1e-12,
    ) -> Tuple{Vector{PauliString{W}}, Vector{Int}, NamedTuple}

Jointly optimize a set of `num_bases` unique full-XYZ measurement bases and
their positive integer shot allocations summing to `total_shots`, minimizing
the coefficient-free variance proxy `sum(1 / N_eff)`.

Input `bases` must be fully specified XYZ settings (no `'I'`) and collectively
cover every term in `h`. Duplicate or unused seed bases are discarded before
expanding to `num_bases`. Uses alternating single-axis sweeps and multiscale
power-of-two halving integer shot transfers.
"""
function optimize_joint_qwc(
    h::PauliSum{W},
    bases::AbstractVector{<:PauliString},
    num_bases::Int,
    total_shots::Int;
    rng::AbstractRNG=Random.default_rng(),
    expansion_candidates::Int=_DESIGN_DEFAULT_EXPANSION_CANDIDATES,
    max_iterations::Int=_DESIGN_DEFAULT_MAX_ITERATIONS,
    shot_sweeps::Int=_DESIGN_DEFAULT_SHOT_SWEEPS,
    tolerance::Real=_DESIGN_DEFAULT_TOLERANCE,
) where {W}
    m = length(h.terms)
    m > 0 || throw(ArgumentError("PauliSum must not be empty"))
    n = h.nqubits
    expansion_candidates >= 1 || throw(ArgumentError("expansion_candidates must be >= 1, got $expansion_candidates"))
    max_iterations >= 0 || throw(ArgumentError("max_iterations must be >= 0, got $max_iterations"))
    shot_sweeps >= 0 || throw(ArgumentError("shot_sweeps must be >= 0, got $shot_sweeps"))
    tol = Float64(tolerance)
    (isfinite(tol) && tol >= 0.0) || throw(ArgumentError("tolerance must be finite and non-negative, got $tolerance"))

    num_bases >= 1 || throw(ArgumentError("expected 1 <= num_bases <= min(total_shots, 3^nqubits), got num_bases=$num_bases"))
    total_shots >= num_bases || throw(ArgumentError("expected num_bases <= total_shots, got num_bases=$num_bases, total_shots=$total_shots"))
    _within_pow3_limit(num_bases, n) || throw(ArgumentError("num_bases=$num_bases exceeds 3^$n"))

    nb_in = length(bases)
    nb_in > 0 || throw(ArgumentError("initial bases do not cover every term"))

    typed_in = Vector{PauliString{W}}(undef, nb_in)
    @inbounds for g in 1:nb_in
        b = bases[g]
        b.nqubits == n || throw(DimensionMismatch(
            "initial basis $g has $(b.nqubits) qubits, expected $n",
        ))
        bt = b::PauliString{W}
        _is_full_xyz(bt) || throw(ArgumentError("initial bases must be fully specified XYZ settings (no 'I')"))
        typed_in[g] = bt
    end

    terms = h.terms
    term_covered = falses(m)
    init_covered = Vector{Vector{Int}}(undef, nb_in)
    @inbounds for g in 1:nb_in
        cov = _covered_term_indices(typed_in[g], terms)
        init_covered[g] = cov
        for j in cov
            term_covered[j] = true
        end
    end
    all(term_covered) || throw(ArgumentError("initial bases do not cover every term"))

    out_bases = Vector{PauliString{W}}(undef, num_bases)
    covered_terms = Vector{Vector{Int}}(undef, num_bases)
    used = Set{PauliString{W}}()
    sizehint!(used, num_bases)

    start = 0
    @inbounds for g in 1:nb_in
        b = typed_in[g]
        cov = init_covered[g]
        (b in used || isempty(cov)) && continue
        start += 1
        start > num_bases && throw(ArgumentError("num_bases is smaller than the number of useful unique seed bases"))
        out_bases[start] = b
        covered_terms[start] = cov
        push!(used, b)
    end

    if n == 0
        out_bases[1] = PauliString{0}(0, (), ())
        shots = Int[total_shots]
        obj = Float64(m) / Float64(total_shots)
        history = NamedTuple{
            (:iteration, :axis_moves, :shot_moves, :objective),
            Tuple{Int,Int,Int,Float64},
        }[]
        info = (
            seed_bases = 1,
            added_bases = 0,
            initial_objective = obj,
            objective = obj,
            iterations = 0,
            history = history,
            converged = true,
            parameters = (
                expansion_candidates = expansion_candidates,
                max_iterations = max_iterations,
                shot_sweeps = shot_sweeps,
                tolerance = tol,
            ),
        )
        return out_bases, shots, info
    end

    quotient, remainder = divrem(total_shots, num_bases)
    shots = fill(quotient, num_bases)
    @inbounds for i in 1:remainder
        shots[i] += 1
    end

    effective = zeros(Int, m)
    @inbounds for slot in 1:start
        s = shots[slot]
        for j in covered_terms[slot]
            effective[j] += s
        end
    end

    _expand_bases!(
        terms, n, out_bases, covered_terms, shots, effective,
        used, rng, start, expansion_candidates,
    )

    initial_objective = _objective_inv_effective(effective)

    # CSR support representation for fast single-axis mismatch scanning.
    term_ptr = Vector{Int}(undef, m + 1)
    term_ptr[1] = 1
    total_edges = 0
    @inbounds for j in 1:m
        total_edges += weight(terms[j])
        term_ptr[j + 1] = total_edges + 1
    end
    term_qubits = Vector{Int}(undef, total_edges)
    term_axes = Vector{UInt8}(undef, total_edges)
    pos = 0
    @inbounds for j in 1:m
        t = terms[j]
        for w in 1:W
            mask = t.xmask[w] | t.zmask[w]
            base = (w - 1) << 6
            while mask != 0
                b = trailing_zeros(mask)
                q = base + b + 1
                pos += 1
                term_qubits[pos] = q
                xbit = (t.xmask[w] >>> b) & UInt64(1)
                zbit = (t.zmask[w] >>> b) & UInt64(1)
                term_axes[pos] = xbit == 0 ? 0x03 : (zbit == 0 ? 0x01 : 0x02)
                mask &= mask - UInt64(1)
            end
        end
    end

    basis_codes = Vector{UInt8}(undef, n)
    lost_score = Vector{Float64}(undef, n)
    repaired_score = Matrix{Float64}(undef, 3, n)
    scores = Matrix{Float64}(undef, 3, n)
    gains = Vector{Float64}(undef, m)
    perm = Vector{Int}(undef, num_bases)

    history = NamedTuple{
        (:iteration, :axis_moves, :shot_moves, :objective),
        Tuple{Int,Int,Int,Float64},
    }[]
    converged = false
    final_objective = initial_objective

    for iter in 1:max_iterations
        axis_moves = _axis_sweep!(
            terms, n, term_ptr, term_qubits, term_axes,
            out_bases, covered_terms, shots, effective,
            used, rng, tol,
            basis_codes, lost_score, repaired_score, scores, perm,
        )
        shot_moves = _shot_sweeps!(
            covered_terms, shots, effective,
            rng, shot_sweeps, tol, gains, perm,
        )
        final_objective = _objective_inv_effective(effective)
        push!(history, (
            iteration = iter,
            axis_moves = axis_moves,
            shot_moves = shot_moves,
            objective = final_objective,
        ))
        if axis_moves == 0 && shot_moves == 0
            converged = true
            break
        end
    end

    info = (
        seed_bases = start,
        added_bases = num_bases - start,
        initial_objective = initial_objective,
        objective = final_objective,
        iterations = length(history),
        history = history,
        converged = converged,
        parameters = (
            expansion_candidates = expansion_candidates,
            max_iterations = max_iterations,
            shot_sweeps = shot_sweeps,
            tolerance = tol,
        ),
    )
    return out_bases, shots, info
end
