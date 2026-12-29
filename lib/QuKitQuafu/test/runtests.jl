using Test, QuKitCore, QuKitQuafu
c = Circuit(2;nclbits=2)
@test_throws ArgumentError quafu_qasm(c)
measure!(c,1,2)
@test occursin("measure q[0] -> c[1];",quafu_qasm(c))
