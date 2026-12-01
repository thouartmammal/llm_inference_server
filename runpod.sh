#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")"

worker_pid=""
gateway_pid=""
gateway_binary=""
cleanup() {
  for pid in "$gateway_pid" "$worker_pid"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$gateway_pid" "$worker_pid"; do
    if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
  done
  if [[ -n "$gateway_binary" ]]; then rm -f -- "$gateway_binary"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

case "${RUNPOD_PUBLIC:-0}" in
  0)
    export GATEWAY_ADDR=127.0.0.1:8080 GATEWAY_PUBLIC_ACCESS=false
    ;;
  1)
    export GATEWAY_ADDR=0.0.0.0:8080 GATEWAY_PUBLIC_ACCESS=true
    echo "Warning: public access is unauthenticated; anyone with the URL can use the GPU." >&2
    ;;
  *)
    echo "RUNPOD_PUBLIC must be 0 or 1." >&2
    exit 1
    ;;
esac

command -v python3 >/dev/null || { echo "python3 is required." >&2; exit 1; }
command -v go >/dev/null || { echo "Go is required; see go.mod for the minimum version." >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo "NVIDIA GPU tools are unavailable." >&2; exit 1; }
nvidia-smi

venv="${HOME}/.cache/llm-inference-server/runpod-venv"
if [[ ! -x "$venv/bin/python" ]]; then python3 -m venv --system-site-packages "$venv"; fi
python="$venv/bin/python"
"$python" -m pip install --upgrade -r requirements.txt accelerate
"$python" -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch and an available GPU are required"; print("GPU:", torch.cuda.get_device_name(0))'

"$python" - <<'PY'
import socket

for port in (50051, 8080):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise SystemExit(f"Port {port} is unavailable: {exc}")
PY

gateway_binary="$(mktemp "${TMPDIR:-/tmp}/llm-gateway.XXXXXXXX")"
go build -o "$gateway_binary" ./cmd/gateway

export WORKER_LISTEN_ADDR=127.0.0.1:50051
export WORKER_TARGET=127.0.0.1:50051 WORKER_INSECURE=true
export SCHEDULER_MODE=continuous STATIC_BATCH_SIZE=4 STATIC_BATCH_WAIT=50ms
export PYTHON_EXECUTABLE="$python"
"$python" -u worker/server.py &
worker_pid=$!

worker_ready=0
for ((i = 0; i < 300; i++)); do
  if ! kill -0 "$worker_pid" 2>/dev/null; then
    echo "Worker exited before becoming ready." >&2
    exit 1
  fi
  if "$python" -c 'import socket; s = socket.socket(); s.settimeout(1); result = s.connect_ex(("127.0.0.1", 50051)); s.close(); raise SystemExit(result != 0)' 2>/dev/null; then
    worker_ready=1
    break
  fi
  sleep 1
done
if [[ "$worker_ready" != 1 ]]; then
  echo "Timed out waiting for the worker." >&2
  exit 1
fi

"$gateway_binary" &
gateway_pid=$!
gateway_ready=0
check_gateway() {
  "$python" - <<'PY'
import urllib.request

request = urllib.request.Request("http://127.0.0.1:8080/")
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(request, timeout=1) as response:
    if response.status != 200 or b"Inference Playground" not in response.read():
        raise SystemExit("Gateway did not serve the playground.")
PY
}
for ((i = 0; i < 120; i++)); do
  if ! kill -0 "$worker_pid" 2>/dev/null || ! kill -0 "$gateway_pid" 2>/dev/null; then
    echo "Worker or gateway exited during startup." >&2
    exit 1
  fi
  if check_gateway 2>/dev/null
  then
    gateway_ready=1
    break
  fi
  sleep 1
done
if [[ "$gateway_ready" != 1 ]]; then
  echo "Timed out waiting for the gateway playground." >&2
  check_gateway || true
  exit 1
fi

echo "Gateway ready on $GATEWAY_ADDR. Press Ctrl-C to stop both processes."
while kill -0 "$worker_pid" 2>/dev/null && kill -0 "$gateway_pid" 2>/dev/null; do
  sleep 1
done
if ! kill -0 "$worker_pid" 2>/dev/null; then
  exited_pid="$worker_pid"
  exited_name=Worker
else
  exited_pid="$gateway_pid"
  exited_name=Gateway
fi
if wait "$exited_pid"; then
  echo "$exited_name exited unexpectedly." >&2
else
  status=$?
  echo "$exited_name exited with status $status." >&2
fi
exit 1
