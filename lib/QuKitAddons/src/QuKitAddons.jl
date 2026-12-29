module QuKitAddons
using QuKitCore
export group_qwc

"""Greedy first-fit partition in input order. Each output group contains term indices."""
function group_qwc(h::PauliSum)
    groups = Vector{Int}[]
    for i in eachindex(h.terms)
        j = findfirst(g -> all(k -> qwc_commutes(h.terms[i],h.terms[k]), g), groups)
        if isnothing(j)
            push!(groups,[i])
        else
            push!(groups[j],i)
        end
    end
    groups
end
end
