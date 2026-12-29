abstract type QuafuError <: Exception end

"""Authentication or authorization error (missing token, HTTP 401/403, dict from /task/verify)."""
struct QuafuAuthError <: QuafuError
    message::String
end

"""Transient transport, HTTP, JSON, or rate-limit error eligible for retry."""
struct QuafuTransientError <: QuafuError
    message::String
    status::Union{Int,Nothing}
    cause::Any
end
QuafuTransientError(msg::AbstractString; status=nothing, cause=nothing) =
    QuafuTransientError(String(msg), status, cause)

"""Non-retryable client or server rejection (e.g. non-limit dict from /task/run, HTTP 4xx)."""
struct QuafuRejectedError <: QuafuError
    message::String
    status::Union{Int,Nothing}
    payload::Any
end
QuafuRejectedError(msg::AbstractString; status=nothing, payload=nothing) =
    QuafuRejectedError(String(msg), status, payload)

"""Deterministic task failure (e.g. qubit mismatch) that must not be resubmitted."""
struct QuafuDeterministicError <: QuafuError
    message::String
    tid::Any
    payload::Any
end
QuafuDeterministicError(msg::AbstractString; tid=nothing, payload=nothing) =
    QuafuDeterministicError(String(msg), tid, payload)

"""Retryable task failure (platform error or terminal status without counts)."""
struct QuafuTaskError <: QuafuError
    message::String
    tid::Any
    payload::Any
end
QuafuTaskError(msg::AbstractString; tid=nothing, payload=nothing) =
    QuafuTaskError(String(msg), tid, payload)

"""Timeout waiting for a task result or batch completion."""
struct QuafuTimeoutError <: QuafuError
    message::String
    tids::Vector{String}
end
QuafuTimeoutError(msg::AbstractString; tids=String[]) =
    QuafuTimeoutError(String(msg), tids)

"""Malformed or unexpected response payload."""
struct QuafuProtocolError <: QuafuError
    message::String
    payload::Any
end
QuafuProtocolError(msg::AbstractString; payload=nothing) =
    QuafuProtocolError(String(msg), payload)

"""Manifest incompatibility, corruption, or duplicate/conflicting task state."""
struct QuafuManifestError <: QuafuError
    message::String
end

"""Topology fetch rejected by local throttle with no cached snapshot available."""
struct QuafuThrottleError <: QuafuError
    message::String
    chip::String
end

Base.showerror(io::IO, e::QuafuError) = print(io, typeof(e), ": ", e.message)
