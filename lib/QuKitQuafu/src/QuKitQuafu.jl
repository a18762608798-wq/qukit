module QuKitQuafu
using QuKitCore
export quafu_qasm

"""Export a measured circuit for offline inspection. No credentials or network access."""
function quafu_qasm(c::Circuit)
    any(op -> op.gate isa Measure,c.ops) || throw(ArgumentError("add terminal measurements first"))
    to_qasm2(c)
end
end
