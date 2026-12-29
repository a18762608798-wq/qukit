# 拓扑选比特与基准测试（`QuKitAddons`）

`QuKitAddons/src/benchmark.jl` 以纯 Julia（仅依赖 `QuKitCore` 与 `Random`）实现硬件拓扑快照解析、阈值过滤、候选链/环去重排序、GHZ 与 cluster 稳定子基准线路生成，以及基于测量 `counts` 的保真度打分。设计参考 `qmeas.benchmark`，不执行任何网络或真机请求。

## 编号约定：内部 1-based ↔ 物理编号

硬件快照（如 `qubits_info` / `couplers_info` / `priority_qubits`）通常使用 0-based 或稀疏物理比特编号。`parse_topology(info)` 将其规范化为 `TopologySnapshot`：

- 内部一律采用 **1-based** 连续编号 `1:length(topo.qubits)`，按物理编号升序排列以保证确定性；
- 原始物理编号保存在 `topo.index_to_physical` 与 `topo.physical_to_index`；
- 边界转换显式通过 `to_internal(topo, phys_or_chain)` 与 `to_physical(topo, idx_or_chain)` 完成；
- `ChainBenchmarkResult` 同时记录 `chain`（1-based 内部编号）和 `physical_chain`（物理编号）。

## 快照输入与阈值过滤

`parse_topology(info::AbstractDict)` 支持 `String` 或 `Symbol` 键：

- `qubits_info`：读取 `label`、`index`（缺失时从 `label` 末尾数字推断）、`T1`、`T2`、`fidelity`、`readout_fidelity`（或 `readout g_fidelity` / `readout e_fidelity` 均值）及 `coordinate`；
- `couplers_info`：读取 `qubits_index` 与 `fidelity`，忽略自环、端点未知或非正保真度边；同一无向边重复出现时取最大保真度以消除字典迭代顺序依赖；
- `priority_qubits` / `calibration_time`：可选字段。

死比特（`T1`、`T2`、`fidelity` 全为 0 或缺失）始终被 `is_dead_qubit` 排除。`TopologyFilter` 支持额外阈值（`min_edge_fidelity`、`min_qubit_fidelity`、`min_t1`、`min_t2`、`min_readout_fidelity`），可通过 `filter=` 或关键字参数传入 `usable_qubits`、`usable_edges`、`filter_topology`、`chain_is_valid`、`ring_is_valid`、`build_chains`、`find_rings`。

## 候选链与环搜索

- `build_chains(topo, len, max_chains; expansion=:conservative, shape=:chain, ...)` 返回 `(candidates, dropped)`：
  - `:conservative`：围绕有效种子做单点一跳替换；
  - `:slide`：等长 BFS 沿图滑动；
  - `:multi_seed`（或 `"multi-seed"`）：汇总等长种子、长链切片与 `len - 1` 链一跳延拓后扩展；
  - `:sample`：按坐标四象限轮换起点的随机游走采样（`rng` / `seed` 可复现），按边保真度和降序、字典序打破平局；
  - 无有效种子时自动记录 `dropped` 并回退到最高保真度边贪心延伸；
  - 可选 `dedup_reverse=true` 将正反链视为同一候选，`rank_by_fidelity=true` 对非采样策略按边保真度和排序。
- `find_rings(topo, len; rank_by=:lex, ...)` 枚举偶数长度（`len >= 4`）简单环，以最小节点为起点、正反向取字典序小者去重；`rank_by=:fidelity` 按环边保真度和降序排序。`build_chains(..., shape=:ring)` 仅允许偶数长度与 `expansion=:sample`。

## 基准线路与比特序约定

与 `QuKitCore` 保持一致：**字符串最左位为 qubit 1，最右位为 qubit `n`（正序 / 大端序）**，测量旋转为 `X → RY(-π/2)`、`Y → RX(+π/2)`、`Z/I → 恒等`。

- **Cluster 稳定子**：`stabilizer_labels(n; ring=false)`、`stabilizer_paulis(n; ring=false)`、`build_stabilizer_circuits(n; ring=false)`（别名 `build_circuits`）生成 4 条基准线路：`:stab_g0`、`:stab_g1`（QWC 自动分成奇偶两组）、`:allzero`、`:allone`。
- **GHZ 基准**：`build_ghz_circuit(n; meas_basis=:z, phi=0.0, layout=:linear, measure=true)` 支持 `:linear`（近邻 CX 链）与 `:star` 布局，以及 `RZ(phi)` 奇偶振荡相位；`build_ghz_circuits(n; layout=:linear, readout=true, parity_angles=Float64[])` 生成 `:z_basis`、`:x_basis`、可选 `:allzero`/`:allone` 及 `:parity_k`。

## 基于 `counts` 的保真度打分

- `expectation_from_counts(p, hist; shots=nothing)` 与 `recover_group(group, hist; shots=nothing)`：按正序（大端序）做奇偶校验恢复期望（兼容 `> 64` 比特）；
- `readout_fidelity(counts_allzero, counts_allone; shots=nothing)`：`(p(0^n) + p(1^n)) / 2`；
- `score_stabilizer(counts_map, cset; shots=nothing, w_stab=0.8, w_ro=0.2)` / `score_chain(counts_map, stab_groups; ...)`：返回 `StabilizerScore`，综合分为 `w_stab * mean(<S_i>) + w_ro * readout_fid`（接受 `Symbol` 或 `String` 键）；
- `score_ghz(counts_z, counts_x; ...)` / `score_ghz(counts_map, cset; ...)`：返回 `GHZScore`，`fidelity = (P + C) / 2`，其中 `P = p(0^n) + p(1^n)`，`C` 在仅有 `:x_basis` 时为 `⟨X^⊗n⟩`，提供 `parity_angles` 与 `:parity_k` 时通过最小二乘拟合 `A cos(nφ) + B sin(nφ)` 取振幅 `√(A² + B²)`；若同时提供读出校准计数则按 `w_ghz * fidelity + w_ro * readout_fid` 计算 `score`；
- `rank_chains(results)`：按 `(-score, chip, chain)` 确定性排序。
