# HTTP generation gateway

This development gateway applies the Qwen2.5 single-user chat template,
tokenizes prompts, schedules batched prefill and decode steps in the Python
worker, and streams newline-delimited JSON snapshots to each client as tokens
arrive.

## Prerequisites

- A running Python worker reachable through a gRPC tunnel.
- Python with `transformers` installed. The tokenizer helper downloads and
  caches tokenizer files for Qwen2.5-0.5B-Instruct at startup.
- Go dependencies from the repository's `go.mod`.

Set the worker target in PowerShell:

```powershell
$env:WORKER_TARGET = "your-tunnel-host:port"
```

If the `python` command does not select the environment with `transformers`,
set `PYTHON_EXECUTABLE` to that environment's Python executable. The helper
path defaults to `cmd/gateway/tokenizer_helper.py`; override it with
`TOKENIZER_HELPER_PATH` if needed.

The gateway uses TLS for the worker connection by default. Only if the tunnel
requires plaintext, set:

```powershell
$env:WORKER_INSECURE = "true"
```

Run the gateway from the repository root:

```powershell
go run .\cmd\gateway
```

It listens on `127.0.0.1:8080` by default. Override this with `GATEWAY_ADDR`.
`GET /healthz` is a process health check; it does not verify that the worker is
reachable.

Open `http://127.0.0.1:8080/` for the embedded inference playground. Its
request metrics are measured in the browser, including network and buffering
effects; generation rate is emitted tokens divided by total request time.
Open another tab to submit a concurrent request. Stop cancels that tab's
request.

`GET /metrics` exposes Prometheus metrics for the gateway and scheduler path.
The starter dashboard in `monitoring/grafana/dashboards/gateway.json` expects
metrics such as `llm_gateway_time_to_first_token_seconds`,
`llm_gateway_inter_token_latency_seconds`, `llm_scheduler_queue_depth`,
`llm_scheduler_batch_size`, and `llm_scheduler_worker_rpc_seconds`.

## Runpod GPU Pod

Use a Runpod PyTorch GPU Pod with an NVIDIA GPU, an SSH public key, and full
SSH access over exposed TCP port 22. The template must provide CUDA-enabled
PyTorch; install Go 1.27.1 or newer as required by `go.mod`. Check the
Pod's hourly and storage charges before starting it. Keep ports 50051 and
8080 out of the Pod's exposed TCP ports. For private access, do not expose
8080 as an HTTP port either.

Clone the repository into `/workspace` and ensure it contains your current
changes, including `cmd/gateway/playground.html`. Then, in the Pod terminal:

```bash
cd /workspace/llm_inference_server
./runpod.sh
```

The script installs the Python requirements and Accelerate into a cached
virtual environment using the template's system PyTorch, verifies CUDA,
builds the Go gateway, and starts both services. It binds the worker to
`127.0.0.1:50051`, uses plaintext gRPC only over loopback, and configures
continuous batching with size 4 and wait 50ms. It binds the gateway to
`127.0.0.1:8080` by default. It waits for the worker's listening socket and
the embedded playground; this is not an inference health check. An unexpected
process exit stops both services. Press Ctrl-C to stop them.

From a second terminal on your Mac, use the IP, port, and SSH key shown under
the Pod's **SSH over exposed TCP** connection details:

```bash
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 -p <SSH_PORT> -i <SSH_KEY> root@<POD_IP>
```

Open `http://127.0.0.1:8080/` on the Mac. To verify actual inference, enter a
prompt in the playground, or run this in the Pod:

```bash
curl -N http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain a KV cache.","max_output_tokens":64}'
```

### Optional public access

Public mode exposes the gateway on all Pod interfaces without authentication.
Anyone with the URL can use the GPU and access `/metrics`. `/generate` is
limited to four active requests and 10 accepted requests per rolling minute
globally. Rejected requests receive HTTP 429; limits reset on process restart.

```bash
RUNPOD_PUBLIC=1 ./runpod.sh
```

Expose **HTTP** port 8080 in the Runpod Pod settings and use its HTTPS proxy
URL. Do not expose TCP ports 8080 or 50051, and restrict Pod networking so
untrusted clients cannot reach the gateway directly. The Pod-side HTTP
connection is not encrypted, and the proxy URL itself is not authentication.
Test streaming through the proxy before a demo; its timeout and buffering can
affect long streams.
The limits are per process, not a distributed quota or billing control.
Use public mode only for a temporary demo, and stop the Pod when finished to
avoid GPU charges; persistent storage may still incur charges.

Python packages are not pinned, so a fresh install may differ from past
benchmarks. This setup has not been validated on a Runpod GPU Pod.
The existing root `compose.yaml` is not used by this script: it references
Dockerfiles that are absent, configures gateway/worker networking
inconsistently with their defaults, and does not start Prometheus or Grafana.

## Scheduler modes

Set `SCHEDULER_MODE` to `naive`, `static`, or `continuous`. The default is
`static`. The load generator's `-scheduler` flag labels result files only; it
does not configure the gateway.

### Naive and static

The `naive` mode uses one request per worker batch with no collection wait. It
reproduces the one-request-at-a-time baseline. The `static` mode (the default)
forms fixed cohorts: requests arriving after a cohort starts wait for the next
cohort, and finished or cancelled requests are not replaced during generation.

The default maximum batch size is 4 and the gateway waits up to 50 ms for a
cohort to fill. Set `STATIC_BATCH_SIZE` and `STATIC_BATCH_WAIT` to change these
values. For example:

```powershell
$env:SCHEDULER_MODE = "static"
$env:STATIC_BATCH_SIZE = "4"
$env:STATIC_BATCH_WAIT = "50ms"
go run .\cmd\gateway
```

To reproduce the Week 2 one-request-at-a-time baseline, use batch size 1 and
zero wait:

```powershell
$env:SCHEDULER_MODE = "naive"
go run .\cmd\gateway
```

### Continuous batching

Continuous mode keeps up to `STATIC_BATCH_SIZE` requests active. At each
decode-step boundary, queued requests are prefetched and admitted into free
slots; requests already decoding continue in the next shared decode batch.
Requests that finish, reach their output limit, or are cancelled free their
slots. The worker merges each request's modern Transformers KV cache row,
left-padding cache and attention-mask rows when their prompt/cache lengths
differ. This avoids converting Qwen's cache to the legacy tuple format.

```powershell
$env:SCHEDULER_MODE = "continuous"
$env:STATIC_BATCH_SIZE = "4"
$env:STATIC_BATCH_WAIT = "50ms"
go run .\cmd\gateway
```

The collection wait applies to initial batches and to incoming requests once at
least one free slot has an arrival queued; active decoding is not delayed while
waiting for a new arrival. A newcomer is prefetched separately before joining
the following decode step. Thus this is continuous decode-batch admission, not
simultaneous prefill and decode execution.

The worker left-pads prompts in each prefill batch and supplies attention masks
and position IDs so padding is ignored. The worker retains a separate KV cache
row for every active request and batches decode steps for the requests that
remain active. Update `worker/server.py` and both generated Python protobuf
files on the GPU host before testing this version.

## Request and streamed response

Send a JSON prompt:

```powershell
curl.exe -N -H "Content-Type: application/json" `
  --data-binary '{"prompt":"What is a KV cache?"}' `
  http://127.0.0.1:8080/generate
```

The response is newline-delimited JSON (`application/x-ndjson`). Each line is
an update for one generated token. `text` is the full decoded answer so far;
clients should replace their displayed text with the latest snapshot. A final
token has `"finished": true`. Errors that happen after streaming starts are
returned as an NDJSON object with an `"error"` field.

The gateway's output cap is fixed at 512 to match the worker's current cap.
Requests can set `max_output_tokens` from 1 through 512; when omitted, the
gateway uses 512. If the HTTP client disconnects, a request reaches that
per-request output limit, or generation errors after the worker request starts,
the gateway calls the worker's `CancelGeneration` RPC to release its cache.

Regenerate both language bindings after editing `scheduler-worker.proto`. The
Colab/Kaggle worker must run a version of `worker/server.py` and generated
Python stubs that include `CancelGeneration`.
