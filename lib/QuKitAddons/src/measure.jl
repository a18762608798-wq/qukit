export measure_estimate, recover_measurements, effective_shots, measurement_circuits

function _check_inputs(c,h)
    c.nqubits == h.nqubits || throw(DimensionMismatch("state width"))
    1 <= c.nqubits <= 64 || throw(ArgumentError("packed measurements require 1:64 qubits"))
    any(op -> op.gate isa Measure,c.ops) && throw(ArgumentError("provide an unmeasured preparation"))
end

function _measured(c,r)
    out = Circuit(c.nqubits;nclbits=c.nqubits)
    append!(out.ops,c.ops)
    append!(out.ops,r.ops)
    for q in 1:c.nqubits
        measure!(out,q)
    end
    out
end

function measurement_circuits(c::Circuit,plan::MeasurementPlan)
    c.nqubits == first(plan.rotations).nqubits || throw(DimensionMismatch("plan width"))
    any(op -> op.gate isa Measure,c.ops) && throw(ArgumentError("preparation contains measurements"))
    [_measured(c,r) for r in plan.rotations]
end

function effective_shots(plan; reuse_shots=true)
    n = zeros(Int,length(plan.terms))
    for (j,hits) in enumerate(plan.hits), (i,_,_) in hits
        if reuse_shots || plan.assigned[i]==j
            n[i] += plan.shots[j]
        end
    end
    n
end

_words(r::SampleResult) = r.bits
_words(r::AbstractVector{UInt64}) = r
function _accumulate!(sums,words,plan,j,reuse)
    for (i,sign,mask) in plan.hits[j]
        !reuse && plan.assigned[i] != j && continue
        odds = count(x -> isodd(count_ones(x & mask)),words)
        sums[i] += sign * (length(words)-2odds)
    end
end

"""Reuse compatible readouts, weighting each by the number of actual shots."""
function recover_measurements(h, plan, results; reuse_shots=true)
    h.terms == plan.terms || throw(ArgumentError("observable and measurement plan disagree"))
    length(results)==length(plan.shots) || throw(DimensionMismatch("setting count"))
    sums = zeros(Int,length(h))
    for (j,r) in enumerate(results)
        words = _words(r)
        length(words)==plan.shots[j] || throw(DimensionMismatch("shot count for setting $j"))
        r isa SampleResult && r.nbits != h.nqubits && throw(DimensionMismatch("output register"))
        all(x -> iszero(x >> h.nqubits), words) || throw(ArgumentError("out-of-range bitstring"))
        _accumulate!(sums,words,plan,j,reuse_shots)
    end
    effective = effective_shots(plan;reuse_shots)
    terms = sums ./ effective
    (;value=sum(terms .* h.coeffs),terms,effective)
end

_prepared(b,c) = nothing
function _run_plan(b,c,plan,::Nothing,rng)
    [sample(b,r;shots=n,rng) for (r,n) in zip(measurement_circuits(c,plan),plan.shots)]
end

"""Execute one plan. With details=true return the value, per-term estimates and effective counts."""
function measure_estimate(b::AbstractBackend,c::Circuit,h::PauliSum,plan::MeasurementPlan;
                          reuse_shots=true, details=false, rng=Random.default_rng())
    _check_inputs(c,h)
    h.terms==plan.terms || throw(ArgumentError("observable and measurement plan disagree"))
    m = isnothing(plan.bases) ? nothing : _prepared(b,c)
    results = _run_plan(b,c,plan,m,rng)
    info = recover_measurements(h,plan,results;reuse_shots)
    details ? info : info.value
end
