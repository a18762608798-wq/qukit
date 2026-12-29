# QuKit 全阶段验证报告（Phase 0 – Phase 4）

以下命令均从仓库根目录执行。验证环境为 Julia 1.12.7、CUDA.jl 6.6.0 和 NVIDIA RTX PRO 4000 Blackwell 24 GB。CPU、GPU 与稳定子依赖分别由根目录、`gpu/` 和 `stabilizer/` 下的 Manifest 锁定。基准使用 4 个 Julia 计算线程和 1 个 BLAS 线程。

## 工作区与独立包（Phase 0 – Phase 4 全量汇总）

```bash
export OPENBLAS_NUM_THREADS=1
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -t 4 --check-bounds=yes test/runtests.jl
julia --project=. -t 4 -e 'using Pkg; Pkg.test(["QuKitCore","QuKitAer","QuKitQuafu","QuKitAddons"]; allow_reresolve=false)'
julia --project=stabilizer -t 4 stabilizer/runtests.jl
julia --project=gpu -t 4 gpu/runtests.jl
```

最新回归验收结果：

| 套件 | 通过数 | 覆盖范围 |
| --- | ---: | --- |
| Workspace 统一测试（`test/runtests.jl`） | **3,065 / 3,065** | `QuKitCore` (2,257) + `QuKitAer` (161) + `QuKitAddons` (492) + `QuKitQuafu` (155)，验证跨包导出零冲突 |
| 隔离包测试（`Pkg.test` 逐包） | **4 / 4 包全部通过** | 独立隔离环境校验各包依赖声明与测试完整性 |
| 稳定子扩展（`stabilizer/runtests.jl`） | **154 / 154** | `QuantumClifford` 扩展、Clifford 识别、读出混淆与 70 比特稳定子电路 |
| CUDA 扩展（`gpu/runtests.jl`） | **12 / 12** | FP32/FP64 态矢 GPU 演化、50 比特 297 矩 MPS 批采样分布校验与 64 比特 Bell 态 |
| Qiskit Aer 噪声对照（`test/aer_qiskit.jl`） | **6 / 6** | 退极化/振幅阻尼/相位阻尼/热弛豫/读出混淆密度矩阵对照 Qiskit Aer（`atol=1e-12`） |
| 10 比特 Qiskit 对照（`test/interop.jl`） | **全通过** | 态矢误差 `7.47e-17`、MPS 误差 `2.65e-16`、OpenQASM 2 误差 `0.0` |

## Phase 2 – Phase 4 专项验证

- **测量与硬件基准（`QuKitAddons`，492 项断言）**：覆盖 `fill_idle_bases`、`derandomize_pauli`、`optimize_joint_qwc`（10q/50q 均严格收敛并显著降低目标函数）、GC 一般对易分组与 Clifford 对角化、Pauli/Local Haar Classical Shadow、跨组测量复用，以及拓扑解析/过滤/链环搜索/GHZ 与稳定子保真度打分。
- **Quafu 云端后端（`QuKitQuafu`，155 项 mock 断言 + 真机验收）**：
  - 本地 155 项断言通过 `127.0.0.1` 回环 mock 服务器覆盖 `/task/*` 全协议、瞬态退避、确定性错止损、空 `{}` 探测策略、`ManifestStore` 原子落盘与防重复提交、以及拓扑缓存与节流；
  - 真机单次验收在 `Shenglian` 芯片提交 2 比特 Bell 态（1,024 shots），返回 `00` 499 次、`11` 416 次（Z 基同位概率 89.36%，全程仅提交一次）。
- **OpenQASM 3 与轻量转译（`QuKitCore`，103 + 648 项断言）**：验证 OpenQASM 3 子集往返解析，以及单比特 ZYZ/U3 融合、相邻消除与目标门集（如 `[:rx, :ry, :rz, :cz]`）分解的酉等价性。
- **噪声密度矩阵与稳定子（`QuKitAer` + `QuantumClifford` 扩展）**：通过 `QUKIT_QISKIT_PYTHON=... julia --project=. test/aer_qiskit.jl` 与 Qiskit Aer 精确对照密度矩阵与含噪读出分布。

## 10 比特对照

[对照脚本](../test/interop.jl) 调用独立的 [Qiskit 电路](../test/qiskit_reference.py)。可用环境变量 `PYTHON` 指定解释器，默认使用 python3。本次对照使用 Qiskit 2.6.3 和 NumPy 2.5.5。

```bash
julia --project=. -t 4 test/interop.jl
```

对相同的[两层交错 CX 电路](../examples/brickwall.jl)，直接比较 1,024 个复振幅，未校正整体相位。CPU FP64 态矢与 Qiskit 的最大绝对误差为 7.47 × 10⁻¹⁷，MPS 收缩回态矢后为 2.65 × 10⁻¹⁶，均小于 10⁻¹⁴。将同一电路导出为 OpenQASM 2 后交给 Qiskit，结果与独立构造的参考态完全一致。另有含 SX 的四比特电路按整体相位等价性检验。

## 50 比特采样正确性

```bash
julia --project=gpu -e 'using Pkg; Pkg.instantiate()'
julia --project=gpu -t 4 gpu/runtests.jl
```

[CUDA 测试](../gpu/runtests.jl) 在最大键维为 2 的 FP64 右正交 MPS 上，分别沿全 X、全 Y、全 Z 轴各采样 60,000 次。每组样本同时估计 50 个单比特和 49 个相邻双比特期望值，共 297 项。180,000 条轨迹跨越分块边界，检查了各组与输出行的对应关系。

与直接 FP64 张量收缩相比，最大绝对偏差为 FP32 采样 0.01012、FP64 采样 0.01156，均通过预设的 0.025 容差。这些偏差包含有限采样波动，不能用来判定哪种浮点精度更准确。测试还覆盖随机角度下相同随机输入的 CPU 和 GPU 对照，以及跨越第 1 和第 64 位的 Bell 态。

## 50 比特 GPU 采样吞吐

[基准程序](../benchmark/compare.jl) 调用 [Python 参考程序](../benchmark/reference.py)。除上述 Python 依赖外，需安装 CuPy 和带有 `qmeas.qiskit_ext.mps_gpu` 的 qmeas。本次使用 CuPy 14.3.0，参考模块的 SHA-256 为 `0b1793d41ea623a2863e56fd5e86a1b36b3be88ad543c3bc2644650fa863603f`。

```bash
julia --project=gpu -t 4 benchmark/compare.jl
```

两端从同一电路各自制备 FP64 MPS，最大键维均为 2。两端接收同一份 20,000 × 50 的随机局域测量角度，按 FP32 每组采样一发。每次计时包括创建随机数生成器、生成随机数、数据传输、条件采样和返回主机上的 UInt64 比特串。QuKit 在主机生成随机数，qmeas 使用 CuPy 在设备生成，两者采用各自的随机数流。计时排除进程启动、JIT、角度生成、MPS 制备和后续观测量计算。

每轮先运行 qmeas，再运行 QuKit，各预热 3 次并取之后 15 次调用的中位耗时。下表保留五轮的原始中位数。每轮吞吐比为该轮 qmeas 耗时除以 QuKit 耗时。

| 轮次 | qmeas / ms | QuKit / ms | 吞吐比 |
| --- | ---: | ---: | ---: |
| 1 | 14.291 | 2.781 | 5.14 |
| 2 | 14.312 | 1.380 | 10.37 |
| 3 | 14.869 | 2.797 | 5.32 |
| 4 | 14.999 | 1.447 | 10.37 |
| 5 | 14.371 | 1.429 | 10.06 |
| 中位数 | 14.371 | 1.447 | 10.06 |

五轮吞吐比介于 5.14 和 10.37 之间。各列独立取中位数，因此最后一列与前两列中位数之比略有不同。该结果只适用于这组硬件、键维和批量设置，未验证大键维、深电路或完整测量流程的加速比。
