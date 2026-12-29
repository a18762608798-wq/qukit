using QuKitCore, QuKitAer, QuKitAddons, QuKitQuafu, Random

function bell_demo()
    c = Circuit(2; nclbits=2)
    add!(c, H(), 1)
    add!(c, CX(), 1, 2)
    h = PauliSum(["XX", "YY", "ZZ"], ones(3))
    backend = AerBackend()
    energy = estimate(backend, c, h)
    @assert energy ≈ 1
    println("⟨XX + YY + ZZ⟩ = ", energy)
    println("QWC groups (term indices) = ", group_qwc(h))

    # This histogram measures Z only. The energy above is an analytic contraction.
    measure!(c, 1)
    measure!(c, 2)
    hist = counts(sample(backend, c; shots=1024, rng=Xoshiro(42)))
    @assert Set(keys(hist)) == Set(["00", "11"])
    println("Z counts = ", hist)
    println(quafu_qasm(c))
end

bell_demo()
