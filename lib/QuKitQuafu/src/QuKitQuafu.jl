module QuKitQuafu

using Dates
using HTTP
using JSON3
using QuKitCore
using Random
using SHA

import QuKitCore: sample, is_dead_qubit, usable_edges, priority_seed

export quafu_qasm,
       # Backend & options
       QuafuBackend, QuafuOptions,
       # Errors
       QuafuError, QuafuAuthError, QuafuTransientError, QuafuRejectedError,
       QuafuDeterministicError, QuafuTaskError, QuafuTimeoutError,
       QuafuProtocolError, QuafuManifestError, QuafuThrottleError,
       # Cloud operations
       verify, queue_status, task_status, submit, result, query,
       list_active_tids, cancel, delete_task, abandon_task,
       collect_tasks, sample, sample_batch,
       # Topology cache & helpers
       TopologyCache, fetch_topology, is_dead_qubit, usable_edges, priority_seed,
       # Manifest persistence & recovery
       ManifestStore, load_manifest, atomic_save_manifest, backup_incompatible,
       manifest_meta, is_manifest_compatible, manifest_entry, pending_tids,
       with_manifest_lock,
       # Protocol helpers
       DEFAULT_BASE_URL, RETRYABLE_SUBMIT_KEYWORDS, DETERMINISTIC_ERROR_KEYWORDS,
       TERMINAL_TASK_STATUSES, TRANSIENT_HTTP_STATUSES,
       backoff_delay, looks_retryable_submit, is_deterministic_error,
       extract_status, parse_tid_timestamp, query_window_for_tids,
       counts_to_sample_result, build_run_payload, qasm_digest

"""Export a measured circuit for offline inspection. No credentials or network access."""
function quafu_qasm(c::Circuit)
    any(op -> op.gate isa Measure, c.ops) || throw(ArgumentError("add terminal measurements first"))
    to_qasm2(c)
end

include("errors.jl")
include("protocol.jl")
include("manifest.jl")
include("topology.jl")
include("client.jl")
include("batch.jl")

end
