# QuKit.jl

用原生 Julia 架构实现的量子计算多包工作区，涵盖电路构造、OpenQASM 2/3、轻量转译、本地高性能模拟（态矢、密度矩阵+噪声、右正交 MPS 批采样、稳定子）、Quafu/QuarkStudio 云端真机对接以及 Pauli 分组测量与硬件基准扩展。四个独立包共用 Julia 1.12 Workspace，CPU 核心环境无需 Python、CUDA 或云平台账号。

## 快速开始

在仓库根目录执行：

```bash
export OPENBLAS_NUM_THREADS=1
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/bell.jl
```

[完整示例](examples/bell.jl) 制备 Bell 态，计算海森堡相互作用期望值，再测量两个比特并导出 OpenQASM 2：

```julia
using QuKitCore, QuKitAer, Random

c = Circuit(2; nclbits=2)
add!(c, H(), 1)
add!(c, CX(), 1, 2)
h = PauliSum(["XX", "YY", "ZZ"], ones(3))
b = AerBackend()
estimate(b, c, h)  # 1 − 1 + 1 = 1

measure!(c, 1)
measure!(c, 2)
counts(sample(b, c; shots=1024, rng=Xoshiro(42)))
```

## 平级包架构

| 包 | 核心能力 | 详细文档 |
| --- | --- | --- |
| [QuKitCore](lib/QuKitCore) | 1-based `Circuit`、参数绑定、常用 1/2 比特门（含 `RXX`/`RYY`/`RZZ`）与 `UnitaryGate`、多字 2-bit 位打包 `PauliString`/`PauliSum`、OpenQASM 2/3 子集、轻量门融合与转译（支持目标门集如 `[:rx, :ry, :rz, :cz]` 及 `[:rx, :ry, :rz, :cx]`）、后端与拓扑抽象接口 | — |
| [QuKitAer](lib/QuKitAer) | 无噪声态矢、含噪密度矩阵（退极化/振幅阻尼/相位阻尼/热弛豫/读出混淆）、右正交 MPS 与批量局域旋转条件采样、CPU/GPU 伴随微分与参数平移梯度（`expectation_and_gradient`，无矩阵 `PauliSum`）及纯 Julia 双 pass L-BFGS（`optimize_vqe`）；弱依赖 `CUDA` 扩展（GPU 态矢、GPU 伴随梯度与 50q MPS 批采样）和 `QuantumClifford` 稳定子扩展 | [噪声与稳定子](docs/noise.md) |
| [QuKitQuafu](lib/QuKitQuafu) | 纯 Julia（`HTTP.jl` + `JSON3.jl`）Quafu / QuarkStudio `/task/*` 客户端、异步限流批量提交与回收、`ManifestStore` 原子落盘、跨进程 `flock` 文件锁（`with_manifest_lock` / `file_lock=true`）与断点续传、芯片拓扑缓存与节流 | [Quafu 后端说明](docs/quafu.md) |
| [QuKitAddons](lib/QuKitAddons) | 测量算法（QWC、GC 对易分组与 Clifford 对角化、去随机化、联合 QWC 基与采样分配优化、空闲比特补齐、Pauli/Haar Classical Shadow、跨组测量复用，含 Aer/CUDA 弱依赖快路径）、随机测量标定与拓扑不变量（纯 Julia 稠密 `Shadow`、hist-v1 I/O、Robust Hamming 标定核、纯度/$Z_R$/$Z_T$ 与联合参考态 jackknife 偏差校正/SEM、无矩阵流式因式分解 Pauli/哈密顿量估计、`xxz_initial_state`）与芯片拓扑选链/GHZ/稳定子基准打分 | [拓扑与基准](docs/topology.md) |

配套的多体/变分/无矩阵 ED 扩展见独立仓库 [QuantumToolboxAddons.jl](../QuantumToolboxAddons.jl)。

## 约定与限制

- **索引与位序**：比特、经典位、参数槽统一采用 **1-based** 编号，全栈采用物理**正序（大端序 / big-endian）**：比特 1 为最高位（最左端），对应 Pauli 字符串最左端、张量积最左因子 `kron(op_1, ..., op_n)` 与 `counts` 字符串最左位（`PauliString("XI")[1] == 'X'`）；仅在 OpenQASM 边界将 `qubit q` 映射为 `q[q-1]`，在 `QuKitQuafu` 收回云端 counts 时自动把 Quafu 小端序反转为正序。双比特门 `CX()` 第一操作数为控制位，矩阵按正序 `op_1 ⊗ op_2` 排列。
- **参数化与转译**：`add!(c, RY(Parameter(1)), 1)` 声明参数，`bind_parameters(c, vals)` 返回绑定后的新电路；`transpile(c; basis_gates=..., ...)` 执行单比特 ZYZ/U3 融合、相邻消除与门集分解。
- **采样宽度**：单次比特串采样打包进 `UInt64`（1–64 比特）；`PauliString`/`PauliSum` 与 `estimate` 支持跨多字 `>64` 比特。
- **模拟器选择**：`AerBackend()` 默认 `device=:auto`、`Float64`；`:automatic` 在含噪时自动选择 `:density_matrix`，无噪且 `n ≤ 24` 选 `:statevector`，其余选 `:matrix_product_state`。`device=:auto` 在 `:density_matrix` / `:stabilizer` 或未加载/不可用 `CUDA` 时自动回退 `:cpu`；加载且可用 `CUDA` 后仅在达到正收益阈值时走 `:gpu`（态矢与 `:adjoint` 梯度 `n ≥ 14`，`:parameter_shift` 梯度 `n ≥ 12`，`sample_rotated` 轨迹数 `B × shots ≥ 512`，`QuKitAddons.shadow_estimate` 需 `n_samples ≥ 256`、`n_terms ≥ 16` 且 `n_samples × n_terms ≥ 200_000`）。显式 `device=:gpu` 强制走 GPU，显式 `device=:cpu` 强制走 CPU。加载 `QuantumClifford` 后可选 `method=:stabilizer`。
- **扩展触发**：`QuKitAerCUDAExt` 仅依赖 `CUDA`；`QuKitAddons` 的 `MeasurementCUDAExt` 仅依赖 `CUDA`（无需同时加载 `QuKitAer`）。

## 50 比特 MPS 批量采样与多环境验证

```bash
export OPENBLAS_NUM_THREADS=1

# 1. 工作区全量测试 & 4 包独立隔离测试
julia --project=. -t 4 --check-bounds=yes test/runtests.jl
julia --project=. -t 4 -e 'using Pkg; Pkg.test(["QuKitCore","QuKitAer","QuKitQuafu","QuKitAddons"]; allow_reresolve=false)'

# 2. 稳定子扩展测试（QuantumClifford）
julia --project=stabilizer -t 4 stabilizer/runtests.jl

# 3. CUDA 扩展测试（态矢 + 50 比特 MPS 批量采样）
julia --project=gpu -t 4 gpu/runtests.jl

# 4. 跨 Qiskit / Qiskit Aer 精确对照（需指定带 qiskit 与 qiskit-aer 的 Python）
PYTHON=/path/to/python julia --project=. -t 4 test/interop.jl
QUKIT_QISKIT_PYTHON=/path/to/python julia --project=. -t 4 test/aer_qiskit.jl
```

完整验收记录、Qiskit 对照数据与 GPU 吞吐基准见 [验证报告](docs/validation.md)。
