module QuKitAerQuantumCliffordExt

using QuKitCore
import QuKitAer: expectation
import QuantumClifford as QC
using LinearAlgebra: kron

function evolve_tableau(c)
    # QuantumClifford's convenience constructor assumes at least one qubit.
    c.nqubits == 0 && return QC.MixedDestabilizer(zero(QC.Tableau,0,0),0)
    state = one(QC.MixedDestabilizer,c.nqubits)
    for op in c.ops
        _apply_gate!(state,op.gate,op.qubits)
    end
    state
end

_apply_gate!(state, ::Id, qs) = state

for (gate, symbolic) in ((X,QC.sX),(Y,QC.sY),(Z,QC.sZ),(H,QC.sHadamard),
                         (S,QC.sPhase),(Sdg,QC.sInvPhase),(SX,QC.sSQRTX),
                         (CX,QC.sCNOT),(CY,QC.sZCY),(CZ,QC.sCPHASE),(SWAP,QC.sSWAP))
    @eval _apply_gate!(state, ::$gate, qs) = QC.apply!(state,$symbolic(qs...))
end

# A local unitary is Clifford exactly when it sends each X and Z generator
# to a signed Pauli. Operand 1 is the leftmost tensor factor (big-endian).
const _PAULIS = map(gate_matrix,(Id(),X(),Y(),Z()))

function _pauli_image(u, generator, candidates, n)
    image = u*generator*u'
    for (i,p) in enumerate(candidates)
        sign = real(sum(conj.(p).*image)) < 0 ? -1 : 1
        if isapprox(image,sign*p; rtol=0,atol=1e-7)
            labels = digits(i-1; base=4,pad=n)
            return QC.PauliOperator(sign < 0 ? 0x02 : 0x00,
                                    map(x -> x in (1,2),labels),
                                    map(z -> z in (2,3),labels))
        end
    end
    throw(ArgumentError(":stabilizer requires a Clifford gate"))
end

function _apply_gate!(state, gate, qs)
    n = length(qs)
    n in (1,2) || throw(ArgumentError(":stabilizer supports one- and two-qubit gates"))
    u = gate_matrix(gate)
    candidates = n == 1 ? _PAULIS : [kron(a,b) for b in _PAULIS for a in _PAULIS]
    generators = [_pauli_image(u,candidates[1 + (p << (2q))],candidates,n)
                  for p in (1,3) for q in 0:n-1]
    QC.apply!(state,qs,QC.CliffordOperator(generators))
end

function expectation(state::QC.MixedDestabilizer, p::PauliString)
    QC.nqubits(state) == p.nqubits || throw(DimensionMismatch("observable width"))
    p.nqubits == 0 && return 1
    letters = [p[q] for q in eachindex(p)]
    op = QC.PauliOperator(0x00,map(c -> c in ('X','Y'),letters),map(c -> c in ('Y','Z'),letters))
    QC.expect(op,state)
end

function sample_tableau(state, qubits, shots, rng)
    n = QC.nqubits(state)
    words = zeros(UInt64,shots)
    for i in eachindex(words)
        shot = copy(state)
        for q in qubits
            _, row, phase = QC.projectZ!(shot,q)
            if isnothing(phase)
                # The projection returns the row whose phase is still undetermined.
                phase = rand(rng,Bool) ? 0x02 : 0x00
                QC.phases(shot)[row] = phase
            end
            words[i] |= UInt64(phase == 0x02) << (n - q)
        end
    end
    words
end

end
