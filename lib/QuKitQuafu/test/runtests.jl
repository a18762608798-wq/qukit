using Dates
using HTTP
using JSON3
using QuKitCore
using QuKitQuafu
using Random
using Sockets
using Test

# Start a local loopback HTTP server on an ephemeral free port (127.0.0.1).
# Never contacts any external host.
function with_mock_server(f::Function, handler::Function)
    # Find an ephemeral port and hand it to HTTP.serve!
    sock = Sockets.listen(Sockets.IPv4("127.0.0.1"), 0)
    _, port_num = Sockets.getsockname(sock)
    close(sock)
    server = HTTP.serve!(handler, "127.0.0.1", Int(port_num))
    base_url = "http://127.0.0.1:$(Int(port_num))"
    try
        f(base_url)
    finally
        close(server)
    end
end

json_resp(status::Int, obj) = HTTP.Response(status, ["Content-Type" => "application/json"], JSON3.write(obj))
text_resp(status::Int, s::AbstractString) = HTTP.Response(status, ["Content-Type" => "text/plain"], s)

function parse_query(target::AbstractString)
    q = Dict{String,String}()
    idx = findfirst('?', target)
    idx === nothing && return q
    qs = target[(idx + 1):end]
    for pair in split(qs, '&')
        isempty(pair) && continue
        kv = split(pair, '='; limit=2)
        k = HTTP.URIs.unescapeuri(kv[1])
        v = length(kv) == 2 ? HTTP.URIs.unescapeuri(kv[2]) : ""
        q[k] = v
    end
    q
end

function fast_opts(; kwargs...)
    QuafuOptions(;
        connect_timeout=2.0,
        read_timeout=2.0,
        submit_retries=2,
        poll_retries=2,
        verify_retries=2,
        max_resubmits=1,
        poll_interval=0.005,
        poll_timeout=5.0,
        sweep_interval=0.005,
        backoff_base=0.005,
        backoff_cap=0.02,
        poll_backoff_base=0.005,
        poll_backoff_cap=0.02,
        resubmit_backoff_base=0.005,
        resubmit_backoff_cap=0.02,
        backoff_jitter=0.0,
        poll_jitter=0.0,
        request_interval=0.0,
        kwargs...,
    )
end

@testset "QuKitQuafu" begin
    @testset "offline qasm export" begin
        c = Circuit(2; nclbits=2)
        @test_throws ArgumentError quafu_qasm(c)
        measure!(c, 1, 2)
        @test occursin("measure q[0] -> c[1];", quafu_qasm(c))
    end

    @testset "backend construction and token redaction" begin
        withenv("QPU_API_TOKEN" => nothing, "QUARK_TOKEN" => nothing) do
            @test_throws QuafuAuthError QuafuBackend()
            b_off = QuafuBackend(; require_token=false)
            @test occursin("unset", sprint(show, b_off))
            @test_throws QuafuAuthError verify(b_off)
        end
        secret = "super-secret-token-12345"
        b = QuafuBackend(; token=secret, chip="Dongling", base_url="http://127.0.0.1:9999/")
        @test b.base_url == "http://127.0.0.1:9999"
        shown = sprint(show, b)
        @test !occursin(secret, shown)
        @test occursin("redacted", shown)
        @test_throws ArgumentError QuafuOptions(; compiler="bad")
        @test_throws ArgumentError QuafuOptions(; open_dd="BAD")
        @test_throws ArgumentError QuafuOptions(; target_qubits=[-1])
        @test_throws ArgumentError QuafuOptions(; poll_jitter=1.0)
        @test_throws ArgumentError QuafuOptions(; submit_concurrency=0)
        @test_throws ArgumentError QuafuBackend(; token=secret, manifest_path="a.json",
                                                  manifest=ManifestStore(tempname(), Dict("a" => 1)))
    end

    @testset "protocol helpers and bitstring order" begin
        rng = MersenneTwister(42)
        @test backoff_delay(0; base=2.0, cap=10.0, jitter=0.0) == 2.0
        @test backoff_delay(5; base=2.0, cap=10.0, jitter=0.0) == 10.0
        @test 2.0 <= backoff_delay(0; base=2.0, cap=10.0, jitter=1.0, rng=rng) < 3.0

        @test looks_retryable_submit(Dict("error" => "rate limit exceeded"))
        @test looks_retryable_submit(Dict("msg" => "HTTP 503 busy"))
        @test !looks_retryable_submit(Dict("error" => "invalid circuit syntax"))

        @test is_deterministic_error("Qubit mismatch in mapping")
        @test is_deterministic_error("Invalid QASM syntax at line 3")
        @test is_deterministic_error("Unsupported gate foo")
        @test !is_deterministic_error("Transpiler overload")
        @test !is_deterministic_error("empty result dict while status=\"Failed\"")

        @test extract_status("Submitted") == "Submitted"
        @test extract_status(Dict("status" => " Running ")) == "Running"
        @test extract_status(Dict("123" => Dict("status" => "Finished")); tid=123) == "Finished"
        @test extract_status(Dict(123 => "Failed"); tid=123) == "Failed"
        @test extract_status(Dict("other" => 1); tid=123) === nothing

        dt = parse_tid_timestamp(26092310391400001)
        @test dt == DateTime(2026, 9, 23, 10, 39, 14)
        @test parse_tid_timestamp("bad") === nothing
        @test parse_tid_timestamp(123) === nothing
        w_start, w_end = query_window_for_tids([26092310391400001]; now_dt=DateTime(2026, 9, 25, 12, 0, 0))
        @test w_start == "2026-09-22-10-39-14"
        @test w_end == "2026-09-26-12-00-00"

        body = build_run_payload("OPENQASM 2.0;", QuafuOptions(; compiler="qiskit", correct=true, open_dd="XY4", target_qubits=[0, 2]))
        @test body["compile"] === true
        @test body["options"]["compiler"] == "qiskit"
        @test body["options"]["correct"] === true
        @test body["options"]["open_dd"] == "XY4"
        @test body["options"]["target_qubits"] == [0, 2]
        @test !haskey(body["options"], "clientip")

        # Qiskit/Quafu little-endian: "10" => clbit 2 is 1, clbit 1 is 0 => big-endian "01" (UInt64(1))
        sr1 = counts_to_sample_result(Dict("10" => 3, "01" => 1), 2; expected_shots=4, rng=MersenneTwister(1))
        sr2 = counts_to_sample_result(Dict("10" => 3, "01" => 1), 2; expected_shots=4, rng=MersenneTwister(1))
        @test sr1.nbits == 2
        @test length(sr1.bits) == 4
        @test sr1.bits == sr2.bits
        @test counts(sr1) == Dict("01" => 3, "10" => 1)
        # Explicit big-endian passthrough
        sr_big = counts_to_sample_result(Dict("10" => 3, "01" => 1), 2; expected_shots=4, bit_order=:big, rng=MersenneTwister(1))
        @test counts(sr_big) == Dict("10" => 3, "01" => 1)
        @test_throws QuafuProtocolError counts_to_sample_result(Dict("10" => 2), 2; expected_shots=4)
        @test_throws QuafuProtocolError counts_to_sample_result(Dict("100" => 1), 2)
        @test_throws QuafuProtocolError counts_to_sample_result(Dict("0a" => 1), 2)
        @test_throws QuafuProtocolError counts_to_sample_result(Dict("00" => -1), 2)
    end

    @testset "loopback mock HTTP protocol & error classification" begin
        lock_srv = ReentrantLock()
        seen = Any[]
        verify_calls = Ref(0)
        submit_calls = Ref(0)
        query_calls = Ref(0)

        handler = function (req::HTTP.Request)
            target = req.target
            path = split(target, '?'; limit=2)[1]
            q = parse_query(target)
            tok = HTTP.header(req, "token", "")
            lock(lock_srv) do
                push!(seen, (method=req.method, path=path, query=q, token=tok, body=String(copy(req.body))))
            end

            if tok == "bad-token"
                return json_resp(401, Dict("error" => "unauthorized"))
            elseif tok == "forbidden"
                return json_resp(403, Dict("error" => "forbidden"))
            end

            if path == "/task/verify"
                n = lock(lock_srv) do
                    verify_calls[] += 1
                end
                if tok == "dict-verify"
                    return json_resp(200, Dict("error" => "invalid token"))
                elseif tok == "flaky-verify" && n == 1
                    return json_resp(503, Dict("error" => "overloaded"))
                elseif tok == "slow-verify"
                    sleep(0.5)
                    return json_resp(200, true)
                end
                return json_resp(200, true)
            elseif path == "/task/status/0"
                return json_resp(200, Dict("Dongling" => 0, "Baihua" => 10, "Miaofeng" => "Offline"))
            elseif path == "/task/status/101"
                return json_resp(200, "Submitted")
            elseif path == "/task/status/102"
                return json_resp(200, Dict("status" => "Finished"))
            elseif path == "/task/run/"
                n = lock(lock_srv) do
                    submit_calls[] += 1
                end
                nm = get(q, "name", "")
                if nm == "retry-limit" && n == 1
                    return json_resp(200, Dict("error" => "request too frequent, rate limit"))
                elseif nm == "reject-syntax"
                    return json_resp(200, Dict("error" => "invalid QASM syntax"))
                elseif nm == "bool-tid"
                    return json_resp(200, true)
                elseif nm == "http-400"
                    return json_resp(400, Dict("error" => "bad request"))
                elseif nm == "http-429" && n <= 2
                    return json_resp(429, Dict("error" => "too many requests"))
                elseif nm == "bad-json" && n == 1
                    return text_resp(200, "<html>502 gateway</html>")
                elseif nm == "empty-body" && n == 1
                    return text_resp(200, "")
                elseif nm == "bell job & test"
                    return json_resp(200, 26092310391400100)
                else
                    return json_resp(200, 26092310391400200 + n)
                end
            elseif path == "/task/result/26092310391400100"
                return json_resp(200, Dict("status" => "Finished", "count" => Dict("00" => 50, "11" => 50)))
            elseif path == "/task/result/101"
                return json_resp(200, Dict{String,Any}())
            elseif path == "/task/result/102"
                return json_resp(200, Dict{String,Any}())
            elseif path == "/task/result/103"
                return json_resp(200, Dict("status" => "Failed", "error" => "Qubit mismatch"))
            elseif path == "/task/result/104"
                return json_resp(200, Dict("status" => "Finished"))
            elseif path == "/task/query/"
                qn = lock(lock_srv) do
                    query_calls[] += 1
                end
                off = parse(Int, get(q, "offset", "0"))
                lim = parse(Int, get(q, "limit", "10"))
                if get(q, "chips", "") == "BrokenChip"
                    return text_resp(200, "not-json")
                end
                all_items = [Dict("taskId" => 1001), Dict("taskId" => 1002), Dict("taskId" => 1003)]
                slice = off < length(all_items) ? all_items[(off + 1):min(end, off + lim)] : Any[]
                return json_resp(200, Dict("items" => slice))
            elseif startswith(path, "/task/cancel/")
                tid_s = split(path, '/')[end]
                return tid_s == "999" ? json_resp(500, Dict("error" => "boom")) : json_resp(200, Dict("ok" => true))
            elseif startswith(path, "/task/delete/")
                tid_s = split(path, '/')[end]
                return tid_s == "999" ? json_resp(500, Dict("error" => "boom")) : json_resp(200, Dict("ok" => true))
            elseif path == "/api/topo/Baihua"
                return json_resp(200, Dict(
                    "calibration_time" => "2026-09-23 10:39:14",
                    "priority_qubits" => [[0, 1], [1, 2, 3]],
                    "qubits_info" => Dict(
                        "Q0" => Dict("index" => 0, "T1" => 69.4, "T2" => 12.3, "fidelity" => 0.998),
                        "Q1" => Dict("index" => 1, "T1" => 0.0, "T2" => 0.0, "fidelity" => 0.0),
                    ),
                    "couplers_info" => Dict(
                        "C0" => Dict("qubits_index" => [0, 1], "fidelity" => 0.987),
                        "C1" => Dict("qubits_index" => [1, 2], "fidelity" => 0.0),
                    ),
                ))
            else
                return json_resp(404, Dict("error" => "not found: $path"))
            end
        end

        with_mock_server(handler) do base_url
            opts = fast_opts(; compiler="qiskit", correct=false, target_qubits=[0, 1])
            b = QuafuBackend(; token="tok-ok", chip="Baihua", base_url=base_url,
                             options=opts, topology_path="/api/topo/{chip}")

            # verify
            @test verify(b) === true
            @test_throws QuafuAuthError verify(QuafuBackend(; token="bad-token", base_url=base_url, options=opts))
            @test_throws QuafuAuthError verify(QuafuBackend(; token="forbidden", base_url=base_url, options=opts))
            @test_throws QuafuAuthError verify(QuafuBackend(; token="dict-verify", base_url=base_url, options=opts))

            verify_calls[] = 0
            @test verify(QuafuBackend(; token="flaky-verify", base_url=base_url, options=opts)) === true
            @test verify_calls[] == 2

            # readtimeout classified as QuafuTransientError and retried
            verify_calls[] = 0
            slow_opts = fast_opts(; read_timeout=0.08, verify_retries=1)
            @test_throws QuafuTransientError verify(QuafuBackend(; token="slow-verify", base_url=base_url, options=slow_opts))
            @test verify_calls[] == 2

            # queue_status & task_status
            qs = queue_status(b)
            @test qs["Dongling"] == 0 && qs["Baihua"] == 10 && qs["Miaofeng"] == "Offline"
            @test extract_status(task_status(b, 101)) == "Submitted"
            @test extract_status(task_status(b, 102); tid=102) == "Finished"

            # submit with URL encoding & full payload verification
            c = Circuit(2; nclbits=2)
            add!(c, H(), 1)
            add!(c, CX(), 1, 2)
            measure!(c, 1, 1)
            measure!(c, 2, 2)
            empty!(seen)
            tid = submit(b, c; shots=100, name="bell job & test")
            @test tid == 26092310391400100
            req_rec = only(seen)
            @test req_rec.method == "POST"
            @test req_rec.path == "/task/run/"
            @test req_rec.token == "tok-ok"
            @test req_rec.query["name"] == "bell job & test"
            @test req_rec.query["chip"] == "Baihua"
            @test req_rec.query["shots"] == "100"
            parsed_body = JSON3.read(req_rec.body)
            @test occursin("OPENQASM 2.0;", parsed_body.circuit)
            @test parsed_body.compile === true
            @test parsed_body.options.compiler == "qiskit"
            @test collect(parsed_body.options.target_qubits) == [0, 1]

            # sample end-to-end
            sr = sample(b, c; shots=100, name="bell job & test", rng=MersenneTwister(7))
            @test sr.nbits == 2
            @test length(sr.bits) == 100
            @test counts(sr) == Dict("00" => 50, "11" => 50)

            # submit retries & rejections
            submit_calls[] = 0
            @test submit(b, c; shots=100, name="retry-limit") > 0
            @test submit_calls[] == 2

            submit_calls[] = 0
            @test submit(b, c; shots=100, name="http-429") > 0
            @test submit_calls[] == 3

            submit_calls[] = 0
            @test submit(b, c; shots=100, name="bad-json") > 0
            @test submit_calls[] == 2

            submit_calls[] = 0
            @test submit(b, c; shots=100, name="empty-body") > 0
            @test submit_calls[] == 2

            submit_calls[] = 0
            @test_throws QuafuRejectedError submit(b, c; shots=100, name="reject-syntax")
            @test submit_calls[] == 1

            submit_calls[] = 0
            @test_throws QuafuRejectedError submit(b, c; shots=100, name="bool-tid")
            @test submit_calls[] == 1

            submit_calls[] = 0
            @test_throws QuafuRejectedError submit(b, c; shots=100, name="http-400")
            @test submit_calls[] == 1

            # result classifications
            @test isempty(result(b, 101))
            @test_throws QuafuTimeoutError result(b, 101; timeout=0.04, poll_interval=0.005)
            @test_throws QuafuTaskError result(b, 102; timeout=0.5, poll_interval=0.005)
            @test_throws QuafuDeterministicError result(b, 103; timeout=0.5, poll_interval=0.005)
            @test_throws QuafuTaskError result(b, 104; timeout=0.5, poll_interval=0.005)

            # query & pagination
            @test_throws ArgumentError query(b; sort="invalid")
            @test_throws ArgumentError query(b; order="sideways")
            active = list_active_tids(b; start="2024-04-01-00-00-00", end_time="2026-12-31-00-00-00", limit=2)
            @test active == Set(["1001", "1002", "1003"])
            @test_throws QuafuTransientError list_active_tids(b; chip="BrokenChip",
                                                              start="2024-04-01-00-00-00",
                                                              end_time="2026-12-31-00-00-00")

            # cancel / delete / abandon
            @test cancel(b, 101)["ok"] === true
            @test delete_task(b, 101)["ok"] === true
            @test abandon_task(b, 999) === nothing

            # topology over HTTP + helpers
            topo = fetch_topology(b)
            @test topo["calibration_time"] == "2026-09-23 10:39:14"
            @test !is_dead_qubit(topo["qubits_info"]["Q0"])
            @test is_dead_qubit(topo["qubits_info"]["Q1"])
            @test usable_edges(topo) == Dict((0, 1) => 0.987)
            @test priority_seed(topo, 3) == [1, 2, 3]
            @test priority_seed(topo, 5) === nothing
        end
    end

    @testset "batch async, rate limiting, empty-dict probing & resubmit" begin
        # 1. Submitted empty {} x10 never kills task; probes status exactly 3 times
        polls = Dict{Int,Int}()
        status_calls = Ref(0)
        run_calls = Ref(0)
        tr_submitted = function (method, url, headers, body, opts)
            if occursin("/task/run/", url)
                run_calls[] += 1
                return (status=200, body=string(10 + run_calls[]))
            elseif occursin("/task/result/1", url)
                polls[1] = get(polls, 1, 0) + 1
                payload = polls[1] <= 10 ? Dict() : Dict("count" => Dict("00" => 1024))
                return (status=200, body=JSON3.write(payload))
            elseif occursin("/task/status/1", url)
                status_calls[] += 1
                payload = isodd(status_calls[]) ? "Submitted" : Dict("status" => "Submitted")
                return (status=200, body=JSON3.write(payload))
            end
            (status=404, body="{}")
        end
        b1 = QuafuBackend(; token="t", base_url="http://mock", options=fast_opts(; max_resubmits=1), transport=tr_submitted)
        got1 = collect_tasks(b1, [(key="j1", tid=1, qasm="OPENQASM 2.0;", shots=1024, name="j1")]; use_query=false)
        @test got1["j1"] == Dict("00" => 1024)
        @test run_calls[] == 0
        @test status_calls[] == 3

        # 2. Finished empty {} resubmits once (abandons old tid), succeeds on new tid
        polls2 = Dict{Int,Int}()
        runs2 = Ref(0)
        abandoned = String[]
        tr_finished_empty = function (method, url, headers, body, opts)
            if occursin("/task/run/", url)
                runs2[] += 1
                return (status=200, body="2")
            elseif occursin("/task/cancel/", url) || occursin("/task/delete/", url)
                push!(abandoned, url)
                return (status=200, body=JSON3.write(Dict("ok" => true)))
            elseif occursin("/task/result/1", url)
                polls2[1] = get(polls2, 1, 0) + 1
                return (status=200, body="{}")
            elseif occursin("/task/result/2", url)
                return (status=200, body=JSON3.write(Dict("count" => Dict("11" => 1024))))
            elseif occursin("/task/status/1", url)
                return (status=200, body=JSON3.write("Finished"))
            end
            (status=404, body="{}")
        end
        b2 = QuafuBackend(; token="t", base_url="http://mock", options=fast_opts(; max_resubmits=1), transport=tr_finished_empty)
        resub_seen = Tuple{String,Int64}[]
        done_seen = Tuple{String,Dict{String,Int}}[]
        got2 = collect_tasks(b2, [(key="j2", tid=1, qasm="OPENQASM 2.0;", shots=1024, name="j2",
                                   on_resubmit=(k, t) -> push!(resub_seen, (k, t)),
                                   on_done=(k, c) -> push!(done_seen, (k, c)))]; use_query=false)
        @test got2["j2"] == Dict("11" => 1024)
        @test runs2[] == 1
        @test polls2[1] == 3
        @test resub_seen == [("j2", Int64(2))]
        @test length(done_seen) == 1
        @test any(u -> occursin("/task/cancel/1", u), abandoned)
        @test any(u -> occursin("/task/delete/1", u), abandoned)

        # 3. Exhausted max_resubmits fails fast
        runs3 = Ref(0)
        tr_exhaust = function (method, url, headers, body, opts)
            if occursin("/task/run/", url)
                runs3[] += 1
                return (status=200, body=string(10 + runs3[]))
            elseif occursin("/task/result/", url)
                return (status=200, body="{}")
            elseif occursin("/task/status/", url)
                return (status=200, body=JSON3.write("Finished"))
            end
            (status=200, body="{}")
        end
        b3 = QuafuBackend(; token="t", base_url="http://mock", options=fast_opts(; max_resubmits=2), transport=tr_exhaust)
        @test_throws QuafuTaskError collect_tasks(b3, [(key="j3", tid=1, qasm="OPENQASM 2.0;", shots=1024, name="j3")]; use_query=false)
        @test runs3[] == 2

        # 4. Deterministic mismatch error never resubmits
        runs4 = Ref(0)
        tr_det = function (method, url, headers, body, opts)
            if occursin("/task/run/", url)
                runs4[] += 1
                return (status=200, body="99")
            elseif occursin("/task/result/1", url)
                return (status=200, body=JSON3.write(Dict("error" => "Register mismatch")))
            end
            (status=200, body="{}")
        end
        b4 = QuafuBackend(; token="t", base_url="http://mock", options=fast_opts(; max_resubmits=3), transport=tr_det)
        @test_throws QuafuDeterministicError collect_tasks(b4, [(key="j4", tid=1, qasm="OPENQASM 2.0;", shots=1024, name="j4")]; use_query=false)
        @test runs4[] == 0

        # 5. use_query skips active tasks and survives transient query glitch
        q_round = Ref(0)
        probed_before_ready = Ref(0)
        tr_query = function (method, url, headers, body, opts)
            if occursin("/task/query/", url)
                q_round[] += 1
                if q_round[] == 1
                    return (status=503, body="busy")
                elseif q_round[] == 2
                    return (status=200, body=JSON3.write(Dict("items" => [Dict("taskId" => 201), Dict("taskId" => 202)])))
                elseif q_round[] == 3
                    return (status=200, body=JSON3.write(Dict("items" => [Dict("taskId" => 202)])))
                else
                    return (status=200, body=JSON3.write(Dict("items" => Any[])))
                end
            elseif occursin("/task/result/201", url)
                if q_round[] < 3
                    probed_before_ready[] += 1
                end
                return (status=200, body=JSON3.write(Dict("count" => Dict("0" => 8))))
            elseif occursin("/task/result/202", url)
                if q_round[] < 4
                    probed_before_ready[] += 1
                end
                return (status=200, body=JSON3.write(Dict("count" => Dict("1" => 8))))
            end
            (status=404, body="{}")
        end
        b5 = QuafuBackend(; token="t", base_url="http://mock", options=fast_opts(), transport=tr_query)
        got5 = collect_tasks(b5, [(key="a", tid=201), (key="b", tid=202)]; use_query=true, sweep_interval=0.005)
        @test got5["a"] == Dict("0" => 8)
        @test got5["b"] == Dict("1" => 8)
        @test probed_before_ready[] == 0

        # 6. Concurrency limits strictly enforced on submit_sem and poll_sem
        conc_lock = ReentrantLock()
        in_sub, max_sub = Ref(0), Ref(0)
        in_poll, max_poll = Ref(0), Ref(0)
        next_tid = Ref(500)
        tr_conc = function (method, url, headers, body, opts)
            if occursin("/task/run/", url)
                tid_assigned = lock(conc_lock) do
                    in_sub[] += 1
                    max_sub[] = max(max_sub[], in_sub[])
                    next_tid[] += 1
                end
                sleep(0.02)
                lock(conc_lock) do
                    in_sub[] -= 1
                end
                return (status=200, body=string(tid_assigned))
            elseif occursin("/task/result/", url)
                lock(conc_lock) do
                    in_poll[] += 1
                    max_poll[] = max(max_poll[], in_poll[])
                end
                sleep(0.02)
                lock(conc_lock) do
                    in_poll[] -= 1
                end
                return (status=200, body=JSON3.write(Dict("count" => Dict("0" => 4))))
            end
            (status=404, body="{}")
        end
        opts6 = fast_opts(; submit_concurrency=2, poll_concurrency=3)
        b6 = QuafuBackend(; token="t", base_url="http://mock", options=opts6, transport=tr_conc)
        circs = [begin
            cc = Circuit(1; nclbits=1)
            measure!(cc, 1, 1)
            cc
        end for _ in 1:8]
        srs = sample_batch(b6, circs; shots=4, use_query=false, sweep_interval=0.005, rng=MersenneTwister(1))
        @test length(srs) == 8
        @test all(sr -> counts(sr) == Dict("0" => 4), srs)
        @test max_sub[] <= 2
        @test max_poll[] <= 3
    end

    @testset "manifest persistence, recovery & anti-duplicate" begin
        mktempdir() do dir
            mpath = joinpath(dir, "run.quark_manifest.json")
            run_calls = Ref(0)
            res_calls = Ref(0)
            tr = function (method, url, headers, body, opts)
                if occursin("/task/run/", url)
                    run_calls[] += 1
                    return (status=200, body=string(900 + run_calls[]))
                elseif occursin("/task/result/901", url)
                    res_calls[] += 1
                    return (status=200, body=JSON3.write(Dict("count" => Dict("0" => 10))))
                end
                (status=404, body="{}")
            end
            opts = fast_opts()
            b = QuafuBackend(; token="t", base_url="http://mock", chip="Dongling",
                             options=opts, manifest_path=mpath, manifest_name="exp1", transport=tr)
            c1 = Circuit(1; nclbits=1)
            measure!(c1, 1, 1)

            # First run submits once & persists done counts
            sr = sample(b, c1; shots=10, name="job1", rng=MersenneTwister(1))
            @test counts(sr) == Dict("0" => 10)
            @test run_calls[] == 1
            @test res_calls[] == 1
            @test isempty(pending_tids(mpath))

            # Restart backend on same manifest: zero HTTP calls for done task
            b_reload = QuafuBackend(; token="t", base_url="http://mock", chip="Dongling",
                                    options=opts, manifest_path=mpath, manifest_name="exp1", transport=tr)
            sr_cached = sample(b_reload, c1; shots=10, name="job1", rng=MersenneTwister(1))
            @test counts(sr_cached) == Dict("0" => 10)
            @test run_calls[] == 1
            @test res_calls[] == 1

            # Conflicting circuit/shots under same key rejected
            c2 = Circuit(1; nclbits=1)
            add!(c2, X(), 1)
            measure!(c2, 1, 1)
            @test_throws QuafuManifestError sample(b_reload, c2; shots=10, name="job1")
            @test_throws QuafuManifestError sample(b_reload, c1; shots=20, name="job1")

            # Simulated crash after submit (status="submitted", counts=null): resumes polling WITHOUT resubmitting
            mpath2 = joinpath(dir, "recover.quark_manifest.json")
            run_calls[] = 0
            res_calls[] = 0
            b_rec = QuafuBackend(; token="t", base_url="http://mock", chip="Dongling",
                                 options=opts, manifest_path=mpath2, manifest_name="exp2", transport=tr)
            tid_saved = submit(b_rec, c1; shots=10, name="job_rec")
            @test tid_saved == 901
            @test run_calls[] == 1
            @test pending_tids(mpath2) == [("job_rec", Int64(901))]

            # Reload fresh backend and call sample: MUST NOT call /task/run/ again!
            b_rec2 = QuafuBackend(; token="t", base_url="http://mock", chip="Dongling",
                                  options=opts, manifest_path=mpath2, manifest_name="exp2", transport=tr)
            sr_rec = sample(b_rec2, c1; shots=10, name="job_rec")
            @test counts(sr_rec) == Dict("0" => 10)
            @test run_calls[] == 1
            @test res_calls[] == 1
            @test isempty(pending_tids(mpath2))

            # Ambiguous "submitting" state refuses blind resubmit
            mpath3 = joinpath(dir, "ambig.quark_manifest.json")
            meta3 = manifest_meta(; name="exp3", chip="Dongling", base_url="http://mock", options=opts)
            store3 = ManifestStore(mpath3, meta3)
            QuKitQuafu.manifest_begin_submit!(store3, "k1", qasm_digest(quafu_qasm(c1)), 10)
            b_amb = QuafuBackend(; token="t", base_url="http://mock", chip="Dongling",
                                 options=opts, manifest_path=mpath3, manifest_name="exp3", transport=tr)
            @test_throws QuafuManifestError submit(b_amb, c1; shots=10, name="k1")

            # Meta mismatch: :error vs :backup
            @test_throws QuafuManifestError QuafuBackend(; token="t", base_url="http://mock", chip="Baihua",
                                                          options=opts, manifest_path=mpath, manifest_name="exp1")
            b_bak = QuafuBackend(; token="t", base_url="http://mock", chip="Baihua",
                                 options=opts, manifest_path=mpath, manifest_name="exp1",
                                 manifest_on_mismatch=:backup, transport=tr)
            @test b_bak.manifest.backup_path !== nothing
            @test isfile(b_bak.manifest.backup_path)
            @test load_manifest(mpath) === nothing
            QuKitQuafu.manifest_record_done!(b_bak.manifest, "new_job", Dict("0" => 10))
            @test is_manifest_compatible(load_manifest(mpath), b_bak.manifest.meta)
        end
    end

    @testset "topology caching & throttling" begin
        mktempdir() do dir
            fetch_calls = Ref(0)
            fetcher = function (chip)
                fetch_calls[] += 1
                Dict(
                    "calibration_time" => "2026-09-23 10:39:14",
                    "priority_qubits" => [[128, 129]],
                    "qubits_info" => Dict(
                        "Q0" => Dict("index" => 0, "T1" => 50.0, "T2" => 10.0, "fidelity" => 0.99),
                        "Q66" => Dict("index" => 66, "T1" => 0, "T2" => 0, "fidelity" => 0),
                    ),
                    "couplers_info" => Dict(
                        "C0" => Dict("qubits_index" => [129, 128], "fidelity" => 0.98),
                        "C1" => Dict("qubits_index" => [0, 66], "fidelity" => 0.0),
                    ),
                )
            end
            b = QuafuBackend(; token="t", chip="Baihua", base_url="http://mock",
                             topology_cache_dir=dir, topology_throttle_interval=60.0,
                             topology_fetcher=fetcher)
            t1 = fetch_topology(b)
            @test fetch_calls[] == 1
            @test usable_edges(t1) == Dict((128, 129) => 0.98)
            @test is_dead_qubit(t1["qubits_info"]["Q66"])
            @test priority_seed(t1, 2) == [128, 129]

            # Cache hit on fresh backend -> zero fetcher calls
            b2 = QuafuBackend(; token="t", chip="Baihua", base_url="http://mock",
                              topology_cache_dir=dir, topology_throttle_interval=60.0,
                              topology_fetcher=fetcher)
            t2 = fetch_topology(b2)
            @test fetch_calls[] == 1
            @test t2["calibration_time"] == t1["calibration_time"]

            # Force fetch bypasses cache
            fetch_topology(b2; force=true)
            @test fetch_calls[] == 2

            # Throttle rejects uncached fetch inside throttle_interval
            b3 = QuafuBackend(; token="t", chip="Dongling", base_url="http://mock",
                              topology_throttle_interval=60.0, topology_fetcher=fetcher)
            fetch_topology(b3)
            empty!(b3.topology.memory)
            @test_throws QuafuThrottleError fetch_topology(b3)
            # Missing topology source throws ArgumentError
            b4 = QuafuBackend(; token="t", chip="Miaofeng", base_url="http://mock")
            @test_throws ArgumentError fetch_topology(b4)
        end
    end

    @testset "collect_tasks fail_fast=false isolates failures and classifies errors" begin
        mktempdir() do dir
            mpath = joinpath(dir, "batch_fail_safe.json")
            run_calls = Ref(0)
            tr = function (method, url, headers, body, opts)
                if occursin("/task/run/", url)
                    run_calls[] += 1
                    return (status=200, body=JSON3.write(Dict("task_id" => 999)))
                elseif occursin("/task/result/1", url)
                    return (status=200, body=JSON3.write(Dict("count" => Dict("00" => 1024))))
                elseif occursin("/task/result/2", url)
                    return (status=200, body=JSON3.write(Dict("error" => "Invalid QASM syntax")))
                elseif occursin("/task/result/3", url)
                    return (status=200, body=JSON3.write(Dict("error" => "Backend execution failed")))
                elseif occursin("/task/result/4", url)
                    return (status=200, body=JSON3.write(Dict("count" => Dict("11" => 1024))))
                end
                (status=200, body="{}")
            end
            b = QuafuBackend(; token="t", base_url="http://mock",
                             options=fast_opts(; max_resubmits=0),
                             manifest_path=mpath, transport=tr)
            QuKitQuafu.manifest_record_submitted!(b.manifest, "ok1", 1, "h1", 1024)
            QuKitQuafu.manifest_record_submitted!(b.manifest, "det", 2, "h2", 1024)
            QuKitQuafu.manifest_record_submitted!(b.manifest, "retryable", 3, "h3", 1024)
            QuKitQuafu.manifest_record_submitted!(b.manifest, "ok2", 4, "h4", 1024)

            cb_failed = Tuple{String,Exception}[]
            failures = Dict{String,Exception}()
            got = collect_tasks(
                b,
                [
                    (key="ok1", tid=1, qasm="OPENQASM 2.0;", shots=1024),
                    (key="det", tid=2, qasm="OPENQASM 2.0;", shots=1024),
                    (key="retryable", tid=3, qasm="OPENQASM 2.0;", shots=1024),
                    (key="ok2", tid=4, qasm="OPENQASM 2.0;", shots=1024),
                ];
                use_query=false,
                fail_fast=false,
                on_failed=(k, e) -> push!(cb_failed, (k, e)),
                failures=failures,
            )

            @test run_calls[] == 0
            @test got == Dict("ok1" => Dict("00" => 1024), "ok2" => Dict("11" => 1024))
            @test Set(keys(failures)) == Set(["det", "retryable"])
            @test failures["det"] isa QuafuDeterministicError
            @test failures["retryable"] isa QuafuTaskError
            @test length(cb_failed) == 2

            saved = load_manifest(mpath)["tasks"]
            @test saved["ok1"]["status"] == "done"
            @test saved["ok2"]["status"] == "done"
            @test saved["det"]["status"] == "failed"
            @test saved["det"]["deterministic"] == true
            @test saved["retryable"]["status"] == "failed"
            @test saved["retryable"]["deterministic"] == false
        end

        # Auth error must still fail fast even when fail_fast=false
        tr_auth = (method, url, headers, body, opts) -> (status=401, body="unauthorized")
        b_auth = QuafuBackend(; token="bad", base_url="http://mock",
                              options=fast_opts(; max_resubmits=0), transport=tr_auth)
        @test_throws QuafuAuthError collect_tasks(
            b_auth,
            [(key="a", tid=1, qasm="OPENQASM 2.0;", shots=1024)];
            use_query=false, fail_fast=false,
        )
    end

    @testset "default max_resubmits and fail_fast=false immediate retryable resubmit" begin
        @test QuafuOptions().max_resubmits == 3

        mktempdir() do dir
            mpath = joinpath(dir, "batch_live_resubmit.json")
            next_tid = Ref(100)
            resub_keys = Tuple{String,Int64}[]
            tr = function (method, url, headers, body, opts)
                if occursin("/task/run/", url)
                    tid = (next_tid[] += 1)
                    return (status=200, body=string(tid))
                elseif occursin("/task/cancel/", url) || occursin("/task/delete/", url)
                    return (status=200, body="{}")
                elseif endswith(url, "/task/result/1")
                    return (status=200, body=JSON3.write(Dict("error" => "Transpiler: Qiskit error!")))
                elseif endswith(url, "/task/result/101")
                    return (status=200, body=JSON3.write(Dict("count" => Dict("01" => 1024))))
                elseif endswith(url, "/task/result/2")
                    return (status=200, body=JSON3.write(Dict("error" => "Invalid QASM syntax")))
                elseif endswith(url, "/task/result/3")
                    return (status=200, body=JSON3.write(Dict("error" => "Transpiler: Qiskit error!")))
                elseif endswith(url, "/task/result/4")
                    return (status=200, body=JSON3.write(Dict("count" => Dict("10" => 1024))))
                end
                (status=200, body="{}")
            end

            b = QuafuBackend(; token="t", base_url="http://mock",
                             options=fast_opts(; max_resubmits=2),
                             manifest_path=mpath, transport=tr)
            qhash = QuKitQuafu.qasm_digest("OPENQASM 2.0;")
            QuKitQuafu.manifest_record_submitted!(b.manifest, "ret_ok", 1, qhash, 1024)
            QuKitQuafu.manifest_record_submitted!(b.manifest, "det_fail", 2, qhash, 1024)
            # Simulate a task that already exhausted 2 prior resubmits across restarts
            QuKitQuafu.manifest_record_submitted!(b.manifest, "ret_exhausted", 30, qhash, 1024)
            QuKitQuafu.manifest_record_submitted!(b.manifest, "ret_exhausted", 31, qhash, 1024)
            QuKitQuafu.manifest_record_submitted!(b.manifest, "ret_exhausted", 3, qhash, 1024)
            QuKitQuafu.manifest_record_submitted!(b.manifest, "normal_ok", 4, qhash, 1024)

            failures = Dict{String,Exception}()
            got = collect_tasks(
                b,
                [
                    (key="ret_ok", tid=1, qasm="OPENQASM 2.0;", shots=1024),
                    (key="det_fail", tid=2, qasm="OPENQASM 2.0;", shots=1024),
                    (key="ret_exhausted", tid=3, qasm="OPENQASM 2.0;", shots=1024),
                    (key="normal_ok", tid=4, qasm="OPENQASM 2.0;", shots=1024),
                ];
                use_query=false,
                fail_fast=false,
                on_resubmit=(k, t) -> push!(resub_keys, (k, t)),
                failures=failures,
            )

            @test resub_keys == [("ret_ok", 101)]
            @test got == Dict("ret_ok" => Dict("01" => 1024), "normal_ok" => Dict("10" => 1024))
            @test Set(keys(failures)) == Set(["det_fail", "ret_exhausted"])
            @test failures["det_fail"] isa QuafuDeterministicError
            @test failures["ret_exhausted"] isa QuafuTaskError

            saved = load_manifest(mpath)["tasks"]
            @test saved["ret_ok"]["status"] == "done"
            @test saved["ret_ok"]["history"] == [1, 101]
            @test saved["det_fail"]["status"] == "failed"
            @test saved["det_fail"]["deterministic"] == true
            @test saved["ret_exhausted"]["status"] == "failed"
            @test saved["ret_exhausted"]["deterministic"] == false
        end

        # Explicit per-item `resubmits` enforces retry cap even without ManifestStore
        run_calls = Ref(0)
        tr_cap = function (method, url, headers, body, opts)
            if occursin("/task/run/", url)
                run_calls[] += 1
                return (status=200, body="201")
            elseif occursin("/task/result/5", url)
                return (status=200, body=JSON3.write(Dict("error" => "Transpiler: Qiskit error!")))
            end
            (status=200, body="{}")
        end
        b_cap = QuafuBackend(; token="t", base_url="http://mock",
                             options=fast_opts(; max_resubmits=2), transport=tr_cap)
        failures_cap = Dict{String,Exception}()
        got_cap = collect_tasks(
            b_cap,
            [(key="capped", tid=5, qasm="OPENQASM 2.0;", shots=1024, resubmits=2)];
            use_query=false, fail_fast=false, failures=failures_cap,
        )
        @test run_calls[] == 0
        @test isempty(got_cap)
        @test failures_cap["capped"] isa QuafuTaskError
    end

    @testset "ManifestStore cross-process flock locking" begin
        mktempdir() do dir
            mpath = joinpath(dir, "manifest.json")
            meta = manifest_meta(; name="flock_test", chip="ScQ-P10", base_url="http://mock",
                                 options=QuafuOptions())
            store = ManifestStore(mpath, meta)
            @test store.file_lock === true
            @test store.lock_path == mpath * ".lock"

            # Reentrant nested locking on the same store must not deadlock
            nested_ok = with_manifest_lock(store) do
                with_manifest_lock(store; blocking=false) do
                    @test store.flock_depth == 2
                    true
                end
            end
            @test nested_ok
            @test store.flock_depth == 0
            @test store.flock_io === nothing

            # Lock is released even when body throws
            @test_throws ErrorException with_manifest_lock(store) do
                error("boom")
            end
            @test store.flock_depth == 0
            @test store.flock_io === nothing

            # Non-blocking contention rejected across distinct handles / processes
            if Sys.isunix()
                with_manifest_lock(store.lock_path) do
                    @test_throws QuafuManifestError with_manifest_lock(store.lock_path; blocking=false) do
                        nothing
                    end
                    @test_throws QuafuManifestError with_manifest_lock(store; blocking=false) do
                        nothing
                    end
                end

                # True cross-process contention check via spawned Julia subprocess
                proj = normpath(joinpath(@__DIR__, ".."))
                script = """
                using QuKitQuafu
                try
                    with_manifest_lock(ARGS[1]; blocking=false) do
                        exit(0)
                    end
                catch e
                    e isa QuafuManifestError && exit(42)
                    rethrow()
                end
                """
                cmd = `$(Base.julia_cmd()) --project=$proj --startup-file=no -e $script $(store.lock_path)`
                with_manifest_lock(store) do
                    proc = run(ignorestatus(cmd))
                    @test proc.exitcode == 42
                end
                # After release, subprocess acquires lock cleanly
                proc_ok = run(ignorestatus(cmd))
                @test proc_ok.exitcode == 0
            end

            # Normal persistence works with file_lock=true and file_lock=false
            qh = qasm_digest("OPENQASM 2.0;")
            r = QuKitQuafu.manifest_begin_submit!(store, "k1", qh, 1024)
            @test r.action == :submit
            QuKitQuafu.manifest_record_submitted!(store, "k1", 12345, qh, 1024)
            QuKitQuafu.manifest_record_done!(store, "k1", Dict("01" => 1024))
            loaded = load_manifest(mpath)
            @test loaded["tasks"]["k1"]["status"] == "done"
            @test loaded["tasks"]["k1"]["tid"] == 12345

            mpath2 = joinpath(dir, "manifest_nolock.json")
            store_nolock = ManifestStore(mpath2, meta; file_lock=false)
            @test store_nolock.file_lock === false
            with_manifest_lock(store_nolock) do
                QuKitQuafu.manifest_record_done!(store_nolock, "k2", Dict("10" => 512))
            end
            @test load_manifest(mpath2)["tasks"]["k2"]["counts"] == Dict("10" => 512)
        end
    end
end
