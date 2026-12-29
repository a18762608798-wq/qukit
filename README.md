# QuKit.jl

用 Julia 构造量子电路、模拟态矢或矩阵乘积态（MPS），并在多组局域测量基下批量采样。四个独立包共用 Julia 1.12 工作区。CPU 环境无需 Python、CUDA 或云平台账号。

## 运行第一个电路

在仓库根目录执行以下命令。

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/bell.jl
```

[完整示例](examples/bell.jl) 制备 Bell 态，计算海森堡相互作用的期望值，再测量两个比特并导出 OpenQASM 2。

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

`estimate` 在无测量电路上直接计算期望值。末尾的 Z 基采样只会得到 00 和 11，频数各约占一半。单独这批样本不能恢复 XX 和 YY。

## 按需加载

| 包 | 当前功能 |
| --- | --- |
| [QuKitCore](lib/QuKitCore) | 电路、参数绑定、常用一比特和二比特门、多字 Pauli 代数、OpenQASM 2 子集及后端接口 |
| [QuKitAer](lib/QuKitAer) | 无噪声态矢、右正交 MPS、期望值和批量采样，可选 CUDA 扩展 |
| [QuKitAddons](lib/QuKitAddons) | `group_qwc(h)` 按输入顺序贪心分组，返回合并同类项后的项索引，不保证组数最少 |
| [QuKitQuafu](lib/QuKitQuafu) | `quafu_qasm(c)` 离线导出含末端测量的电路，不联网 |

工作区根项目集中指定各包的相对路径。包间通过 `QuKitCore` 的类型和函数交互。完整的 GC 分组、去随机化、经典影子和跨组复用留给下一阶段。真机提交和噪声模拟尚未实现。

## 约定和限制

- 比特、经典位、参数槽从 1 编号。比特 1 是最低位，对应 Pauli 字符串最右端和 OpenQASM 的 `q[0]`。`PauliString("IX")[1] == 'X'`。双比特矩阵的第一个操作数是局部低位，`CX()` 的第一个操作数是控制位。
- `add!(c, RY(Parameter(1)), 1)` 声明参数。`bind_parameters(c, [0.2])` 返回新电路，传矩阵则每行绑定一次。自定义酉门可用 `UnitaryGate(matrix)`，当前模拟器支持一、二比特门。
- `to_qasm2` 和 `from_qasm2` 支持常用门、数值表达式、多寄存器和末端测量。导出会分解 SWAP、SX 和 RZZ，SX 允许整体相位差。自定义矩阵、控制流、reset 和 barrier 超出该子集。
- 未指定测量时，`sample` 默认测量全部比特。指定测量时按经典位映射写入，后写覆盖先写。采样的输入和输出各限 64 位，Pauli 代数可跨多个 UInt64。
- `AerBackend()` 默认 CPU、Float64。自动模式在 24 比特以内使用态矢，其余使用 MPS。可显式指定 `method=:statevector` 或 `method=:matrix_product_state`。态矢占用随比特数指数增长，MPS 开销取决于纠缠程度。默认奇异值绝对阈值为 `cutoff=1e-12`，不设固定键维上限。设置 `max_bond_dim` 可能引入截断误差。

## 50 比特批量采样

[示例](examples/mps.jl) 对同一 MPS 分别测量 X、Y、Z，比较前两个比特的奇偶均值与直接收缩值。

```bash
julia --project=. -t 4 examples/mps.jl

# 有 NVIDIA GPU 时可选
julia --project=gpu -e 'using Pkg; Pkg.instantiate()'
julia --project=gpu examples/mps.jl --gpu
```

`sample_rotated(b, m, theta, phi; shots, rng)` 接收两个 B × n 的弧度矩阵。第 j 行第 q 列指定第 j 组测量中比特 q 的换基门 `U3(-theta[j,q], 0, -phi[j,q])`。返回 B × shots 的 UInt64 矩阵，每个元素是一条完整比特串。

在 GPU 环境加载 `using CUDA` 后选择 `device=:gpu`。态矢的门演化、MPS 的批量条件采样在 GPU 上执行。MPS 电路演化、QR/SVD、随机数生成、态矢的末端抽样与期望收缩在 CPU 上执行。返回值位于主机内存。

[测试、Qiskit 对照和 GPU 基准](docs/validation.md)
