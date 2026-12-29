# Initial-state preparation circuits matching qmeas.models.xxz.get_initial_state.

export xxz_initial_state

"""
    xxz_initial_state(n::Integer; pidx::Integer=1) -> Circuit

Construct the 1-based `QuKitCore.Circuit` preparing the reference initial state
used in the XXZ SPT randomized-measurement protocol (`qmeas.models.xxz.get_initial_state`):
- `pidx == 1` (trivial phase `|ψ_Tri⟩`): `X` on all sites, `H` on odd sites,
  intra-cell `CX(2i-1, 2i)` pairs.
- `pidx == -1` (topological phase `|ψ_Top⟩`): `X` on interior sites `2:(n-1)`,
  `H` on even interior sites `2:2:(n-2)`, inter-cell `CX(2i, 2i+1)` pairs, edge sites idle.
- `pidx == 0` (AFM / Néel GHZ `|ψ_Néel⟩`): `H` on `mid = n ÷ 2 + 1`, outward `CX` ladder
  to both ends, then `X` on even sites.
"""
function xxz_initial_state(n::Integer; pidx::Integer=1)::Circuit
    nb = Int(n)
    @assert nb >= 2 && iseven(nb) "xxz_initial_state requires an even number of qubits n >= 2"
    c = Circuit(nb)
    if pidx == 1
        for q in 1:nb
            add!(c, X(), q)
        end
        for q in 1:2:(nb - 1)
            add!(c, H(), q)
        end
        for q in 1:2:(nb - 1)
            add!(c, CX(), q, q + 1)
        end
    elseif pidx == -1
        for q in 2:(nb - 1)
            add!(c, X(), q)
        end
        for q in 2:2:(nb - 2)
            add!(c, H(), q)
        end
        for q in 2:2:(nb - 2)
            add!(c, CX(), q, q + 1)
        end
    elseif pidx == 0
        mid = nb ÷ 2 + 1
        add!(c, H(), mid)
        for q in mid:-1:2
            add!(c, CX(), q, q - 1)
        end
        for q in mid:(nb - 1)
            add!(c, CX(), q, q + 1)
        end
        for q in 2:2:nb
            add!(c, X(), q)
        end
    else
        throw(ArgumentError("pidx must be -1 (topological), 0 (AFM/Néel), or 1 (trivial); got $pidx"))
    end
    return c
end
