# QuKitQuafu 云端后端说明

`QuKitQuafu` 使用纯 Julia（`HTTP.jl` + `JSON3.jl`，以及标准库 `Dates`、`Random`、`SHA`）实现 Quafu / QuarkStudio（`/task/*`）HTTP 协议，无需 Python 或 `quarkstudio` 运行时。

> 所有本地测试仅使用 `127.0.0.1` 回环 mock 服务器与注入式 `transport`，不会访问真机、凭据或任何外部服务。

## 额度、排队与真机使用说明

- **免费额度**：Quafu / QuarkStudio 平台对当前工作站账号提供免费真机额度，常规小规模真机验收无需反复确认费用。
- **比特序边界转换**：Quafu 云端返回的 `count` 键默认为小端序（`c[0]` 在最右），`counts_to_sample_result` 默认（`bit_order=:little`）将其反转为 QuKit 内部正序（`clbit 1` 在最左 / MSB），确保与 `QuKitAer` 本地结果一致；若输入已是正序可传 `bit_order=:big`。
- **排队耗时与断点恢复**：真机芯片队列可能等待较长时间，提交任务前建议先通过 `queue_status(backend)` 选择队列较短的在线芯片，并在批量或长任务中开启 `ManifestStore` 持久化。若轮询超时或进程中断，重启后直接复用 manifest 中记录的 `tid` 继续查询结果，切勿重复提交同一电路。

## 依赖

`lib/QuKitQuafu/Project.toml` 声明的依赖：

- `QuKitCore` (`0.1`)
- `HTTP` (`1, 2`)
- `JSON3` (`1`)
- stdlibs：`Dates`、`Random`、`SHA`
- 测试依赖（`[targets].test`）：`Test`、`Sockets`

## 协议映射（对照 `quarkstudio 7.3.9` 与 `qmeas/random/quark_client.py`）

所有请求在 HTTP Header 中携带 `token: <token>`，并显式关闭 `HTTP.jl` 内置重试（`retry=false, status_exception=false`），由 `QuKitQuafu` 统一做错误分类与指数退避重试。构造 `QuafuBackend` 不发起任何网络请求，需显式调用 `verify(b)`；`show(io, b)` 对 `token` 自动脱敏。

| API | HTTP 请求 | 说明 |
| --- | --- | --- |
| `verify(b)` | `GET /task/verify` | 返回 JSON dict 视为鉴权失败（抛 `QuafuAuthError`），瞬时失败退避重试 |
| `queue_status(b)` | `GET /task/status/0` | 返回各芯片排队数或状态（如 `{"Dongling": 0, "Miaofeng": "Offline"}`） |
| `task_status(b, tid)` | `GET /task/status/{tid}` | 单次查询任务状态；`extract_status` 兼容字符串、`{"status": ...}`、`{tid: ...}` |
| `submit(b, c; shots, ...)` | `POST /task/run/?name=...&chip=...&shots=...` | URL 参数编码；JSON body 含 `circuit`（OpenQASM 2）、`compile`、`options`（`compiler`、`correct`、`open_dd`、`target_qubits`） |
| `result(b, tid; timeout=0.0)` | `GET /task/result/{tid}` | `timeout=0` 单次拉取；`timeout>0` 轮询直至含 `count`、报错或超时 |
| `query(b; ...)` | `GET /task/query/?...` | 历史/活跃任务查询；`list_active_tids` 自动分页拉取 `Submitted,Running` |
| `cancel(b, tid)` | `GET /task/cancel/{tid}` | 取消任务 |
| `delete_task(b, tid)` | `GET /task/delete/{tid}` | 删除任务 |
| `abandon_task(b, tid)` | `cancel` + `delete` | 尽力清理旧 `tid`，吞掉异常（用于重提前清理） |

## 比特序约定

Quafu/Qiskit 返回的 `count` 位串为 little-endian（最右字符为最低位经典比特 `c[0]`，对应 `QuKitCore.SampleResult` 的 bit 0 / classical bit 1）。`counts_to_sample_result` 校验位串字符、register 宽度和总 shots 数后打包为 `Vector{UInt64}`，并用传入的 `rng` 随机打乱顺序。

## 错误分类与重试策略

所有异常继承自 `QuafuError`：

- `QuafuAuthError`：缺少 token、HTTP 401/403、`/task/verify` 返回 dict；不重试。
- `QuafuTransientError`：超时、连接/EOF/IO 错误、空响应、非法 JSON、HTTP `408/425/429/5xx`、以及 `/task/run/` 返回含限流关键词（`RETRYABLE_SUBMIT_KEYWORDS`）的 dict；按指数退避 + 抖动重试。
- `QuafuRejectedError`：其他 HTTP 4xx 或非限流类 `/task/run/` dict；不重试。
- `QuafuDeterministicError`：平台 `error` 含 `mismatch`（`DETERMINISTIC_ERROR_KEYWORDS`）；不消耗 `max_resubmits`，直接 fail-fast。
- `QuafuTaskError`：非确定性平台 `error`、终态无 `count`、或空 `{}` 经 `task_status` 确认处于 `TERMINAL_TASK_STATUSES`（`Finished`/`Failed`/`Cancelled`/`Canceled`）；后台异步尽力 `abandon_task` 后按原 QASM 重提，最多 `max_resubmits` 次。
- `QuafuTimeoutError`：单任务 `result(...; timeout>0)` 或批量 `collect_tasks` 超过 `poll_timeout`。
- `QuafuProtocolError`：响应结构不符合预期（如非整型 `tid`、非法位串、shots 不一致）。
- `QuafuManifestError`：manifest `meta` 不一致（`on_mismatch=:error`）、损坏、任务处于歧义 `"submitting"` 状态、或同一 `task_key` 下 QASM/shots 冲突。
- `QuafuThrottleError`：无本地缓存且距上次拓扑拉取不足 `throttle_interval`。

空 `{}` 探测策略：连续 `empty_status_check_every`（默认 `3`）轮空 `{}` 才调用一次 `task_status(b, tid)`，仅确认终态才触发重提，排队中（`Submitted`/`Running`）绝不误杀。

## 批量异步限流与无队头阻塞回收

- `submit_sem` 与 `poll_sem`（默认并发 `10` / `20`）仅包裹单次 HTTP 调用，绝不在 `sleep` 或重提退避期间占用槽位。
- `collect_tasks` 开启 `use_query=true` 时按芯片分页查询活跃集合 `Submitted,Running`，仅探测已离开活跃集合的任务；`/task/query/` 瞬时失败时跳过本轮，避免误杀。
- 重提在独立 `@async` 任务中执行，且退避睡眠可被 `abort_flag` 中断，避免阻塞已完成任务的回收或拖慢 fail-fast 退出。
- `sample_batch(b, circuits; shots, ...)` 并发提交（带 manifest 去重）并批量回收为 `Vector{SampleResult}`。

## Manifest 持久化与防重复提交

`ManifestStore` 采用唯一临时文件 + `mv` 原子落盘，并通过 `ReentrantLock` 串行化更新。每条任务记录 `tid`、`history`、`status`（`submitting`/`submitted`/`done`/`failed`）、`shots`、`qasm_sha256`、`counts`、`error`、`updated_at`：

- `done`：重启后直接读取本地 `counts`，零网络请求。
- `submitted`：重启后跳过 `POST /task/run/`，复用已存 `tid` 继续轮询，避免重复提交。
- `submitting`：若上次提交在响应返回前中断且结果不确定，拒绝盲目重提并抛 `QuafuManifestError`，需人工确认云端状态后再处理。
- `meta` 不一致：`on_mismatch=:error`（默认）报错；`on_mismatch=:backup` 将旧文件改名备份为 `*.bak_<timestamp>.json` 后新建。
- `pending_tids(path_or_store)` 返回所有 `"submitted"` 状态的 `(task_key, tid)` 列表。

## 拓扑缓存与节流

`quarkstudio` 的 `Task.backend(chip)` 委托给外部可选包 `quarkcircuit` 而非 `/task/*` HTTP 接口，因此 `QuafuBackend` 通过显式配置支持 `topology_fetcher(chip)`、`topology_path`（含 `{chip}` 占位符）或预置 `topology_cache_dir` 缓存。

- 缓存文件命名：`<cache_dir>/<chip>_<safe_calibration_time>.json`。
- 非 `force=true` 且命中内存或磁盘缓存时零网络请求。
- 无缓存且距上次抓取不足 `topology_throttle_interval`（默认 `60.0` 秒）时抛 `QuafuThrottleError`。
- 辅助函数：`is_dead_qubit`、`usable_edges`、`priority_seed`。

## 测试

在仓库根目录运行：

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. -t 4 -e 'using Pkg; Pkg.test("QuKitQuafu"; allow_reresolve=false)'
```
