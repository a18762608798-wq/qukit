module MeasurementAerExt
using QuKitAer, QuKitAddons
import QuKitAddons: _prepared, _run_plan, _shadow_sample

function _prepared(b::AerBackend,c)
    if b.method===:matrix_product_state || (b.method===:automatic && c.nqubits>24)
        return evolve(b,c)
    end
    nothing
end

function _run_plan(b::AerBackend{F},c,p,m::RightCanonicalMPS,rng) where F
    # Pack equal-duration settings together, sharing state preparation and upload.
    out = Vector{Vector{UInt64}}(undef,length(p.shots))
    for shots in unique(p.shots)
        group = findall(==(shots),p.shots)
        th = zeros(F,length(group),c.nqubits)
        ph = similar(th)
        for (i,j) in enumerate(group), q in 1:c.nqubits
            axis = p.bases[j][q]
            th[i,q] = axis=='Z' ? 0 : F(pi/2)
            ph[i,q] = axis=='Y' ? F(pi/2) : 0
        end
        words = sample_rotated(b,m,th,ph;shots,rng)
        for (i,j) in enumerate(group)
            out[j] = words[i,:]
        end
    end
    out
end
_shadow_sample(b::AerBackend,c,m::RightCanonicalMPS,th,ph,shots,rng) =
    sample_rotated(b,m,th,ph;shots,rng)
end
