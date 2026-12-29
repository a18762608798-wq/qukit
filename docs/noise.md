# Aer 噪声模拟

`AerBackend(method=:density_matrix, noise=model)` 从全零态出发，在 CPU 上演化密度矩阵。该方法支持 `Float32` 和 `Float64`，对每个一、二量子位门先施加酉变换，再依次施加匹配的量子信道。带有 `noise` 的 `method=:automatic` 选择密度矩阵方法。省略 `noise` 可进行无噪声密度矩阵模拟。

```julia
using QuKitCore, QuKitAer, Random

noise = NoiseModel()
add_quantum_error!(noise, depolarizing_error(0.02, 2), CX)
add_quantum_error!(noise, amplitude_damping_error(0.04), H, 1)
add_readout_error!(noise, ReadoutError([0.98 0.02; 0.05 0.95]), 2)

backend = AerBackend(method=:density_matrix, noise=noise)
circuit = Circuit(2; nclbits=2)
add!(circuit, H(), 1)
add!(circuit, CX(), 1, 2)

rho = evolve(backend, circuit)
zz = estimate(backend, circuit, PauliString("ZZ"))

measure!(circuit, 1)
measure!(circuit, 2)
histogram = counts(sample(backend, circuit; shots=4096, rng=Xoshiro(42)))
```

## 量子信道

| 构造函数 | 参数含义 |
| --- | --- |
| `depolarizing_error(p, nqubits=1)` | 退极化信道 `ρ ↦ (1-p)ρ + p I/d`，其中 `d = 2^nqubits`。支持一、二量子位，`p ∈ [0, d²/(d²-1)]`。 |
| `amplitude_damping_error(γ)` | 单量子位激发态以概率 `γ` 衰减至基态，`γ ∈ [0,1]`。 |
| `phase_damping_error(γ)` | 单量子位非对角元乘以 `√(1-γ)`，`γ ∈ [0,1]`。 |
| `thermal_relaxation_error(T1, T2, duration; excited_state_population=0)` | 布居以时间常数 `T1` 向平衡激发态概率弛豫，相干以时间常数 `T2` 衰减。时间使用相同单位，要求 `0 < T2 ≤ 2T1`、`duration ≥ 0`。 |

`add_quantum_error!(model, error, GateType)` 匹配指定类型的门。末尾传入物理量子位编号可以限定到一组有序操作数。例如，给 `CX, 3, 1` 注册的信道仅匹配控制位为 3、目标位为 1 的 CX。操作数专用信道优先于同一门的通用信道。同一作用域内的多个信道按注册顺序组合。

密度矩阵使用正序（大端序 / big-endian），量子位 1 对应最高有效位（最左张量积因子）。存储量随量子位数增长为 `O(4^n)`。带有量子信道的模拟需要额外的矩阵工作空间。

## 测量与期望值

读出混淆矩阵的行对应真实结果 `0, 1`，列对应报告结果 `0, 1`。使用 `add_readout_error!(model, error)` 注册默认矩阵，或传入物理量子位编号覆盖该量子位的矩阵。

`sample` 依据密度矩阵对角元抽取量子位结果，并在写入经典位时应用读出混淆。无显式测量时，按量子位顺序隐式测量全寄存器。对同一量子位的重复终端测量使用同一个真实结果，每次写入独立应用读出混淆。多个测量写入同一经典位时采用最后一次写入。`evolve` 和 `estimate` 处理无测量电路，分别返回含量子噪声的状态和该状态的 Pauli 期望值。

## 可选稳定子后端

从项目根目录运行以下命令可安装独立环境并验证扩展。

```sh
julia --project=stabilizer -e 'using Pkg; Pkg.instantiate()'
julia --project=stabilizer stabilizer/runtests.jl
```

在同一会话加载 `QuKitAer` 和 `QuantumClifford` 后，可使用 `AerBackend(method=:stabilizer)`。该 CPU 后端支持一、二量子位 Clifford 门，包括数值矩阵可识别为 Clifford 的角度门和 `UnitaryGate`。`evolve` 返回 QuantumClifford 的 `MixedDestabilizer`，`estimate` 计算精确的 Pauli 期望值，`sample` 执行终端 Z 基测量。采样沿用 QuKit 的 64 位打包格式。该方法支持读出混淆，门上的量子信道使用密度矩阵方法。

可使用带 `qiskit-aer` 的 Python 解释器运行独立对照测试。

```sh
QUKIT_QISKIT_PYTHON=/path/to/python julia --project=. test/aer_qiskit.jl
```
