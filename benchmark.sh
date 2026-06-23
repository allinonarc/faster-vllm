#!/usr/bin/env bash
# ============================================================================
# Single-request throughput benchmark. Streams one completion and measures
# decode tokens/sec (the number the task targets: >= 75 tok/s).
#   ./benchmark.sh [max_tokens] [port]
# ============================================================================
set -euo pipefail
MAXTOK="${1:-256}"
PORT="${2:-8100}"
MODEL="${SERVED_MODEL_NAME:-qwen3.6-35b-a3b}"

python3 - "$PORT" "$MODEL" "$MAXTOK" <<'PY'
import json, sys, time, urllib.request
port, model, maxtok = sys.argv[1], sys.argv[2], int(sys.argv[3])
body = json.dumps({
    "model": model,
    "prompt": "Write a long, detailed essay about the history and future of computing.",
    "max_tokens": maxtok,
    "temperature": 0.0,
    "ignore_eos": True,
    "stream": True,
    "stream_options": {"include_usage": True},
}).encode()
req = urllib.request.Request(f"http://localhost:{port}/v1/completions",
                            data=body, headers={"Content-Type": "application/json"})
t0 = time.perf_counter(); ttft = None; n = 0; usage = None
with urllib.request.urlopen(req, timeout=600) as r:
    for raw in r:
        line = raw.decode("utf-8", "ignore").strip()
        if not line.startswith("data:"): continue
        data = line[5:].strip()
        if data == "[DONE]": break
        obj = json.loads(data)
        if obj.get("choices") and obj["choices"][0].get("text"):
            if ttft is None: ttft = time.perf_counter() - t0
            n += 1
        if obj.get("usage"): usage = obj["usage"]
t1 = time.perf_counter()
gen = usage["completion_tokens"] if usage and usage.get("completion_tokens") else n
decode_s = t1 - (t0 + (ttft or 0))
print("================ single-request benchmark ================")
print(f" generated tokens : {gen}")
print(f" time-to-first-tok: {ttft*1000:.0f} ms" if ttft else " (no tokens)")
print(f" total wall time  : {t1-t0:.2f} s")
print(f" decode time      : {decode_s:.2f} s")
print(f" DECODE THROUGHPUT: {gen/decode_s:.1f} tok/s")
print(f" end-to-end rate  : {gen/(t1-t0):.1f} tok/s")
print("=========================================================")
print(("PASS >=75 tok/s" if gen/decode_s >= 75 else "BELOW 75 tok/s") if gen else "FAIL")
PY
