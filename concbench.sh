#!/usr/bin/env bash
# Concurrency sweep: for each level, fire N identical requests at once and
# report aggregate tok/s, average per-request tok/s, and time to first token.
#   ./concbench.sh "1 2 4 16 32" [max_tokens] [port]
set -euo pipefail
LEVELS="${1:-1 2 4 16 32}"
MAXTOK="${2:-128}"
PORT="${3:-8100}"
MODEL="${SERVED_MODEL_NAME:-qwen3.6-35b-a3b}"

python3 - "$PORT" "$MODEL" "$MAXTOK" "$LEVELS" <<'PY'
import concurrent.futures as cf
import json
import math
import sys
import time
import urllib.request

port, model, maxtok, levels = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split()

def one(_):
    body=json.dumps({
        "model":model,
        "prompt":"Write a detailed essay about the history of computing and its future.",
        "max_tokens":maxtok,
        "temperature":0.0,
        "ignore_eos":True,
        "stream":True,
        "stream_options":{"include_usage":True},
    }).encode()
    req=urllib.request.Request(f"http://localhost:{port}/v1/completions",data=body,
                               headers={"Content-Type":"application/json"})
    t0=time.perf_counter()
    ttft=None
    chunks=0
    usage=None
    with urllib.request.urlopen(req,timeout=600) as r:
        for raw in r:
            line=raw.decode("utf-8","ignore").strip()
            if not line.startswith("data:"):
                continue
            data=line[5:].strip()
            if data == "[DONE]":
                break
            obj=json.loads(data)
            if obj.get("choices") and obj["choices"][0].get("text"):
                if ttft is None:
                    ttft=time.perf_counter()-t0
                chunks += 1
            if obj.get("usage"):
                usage=obj["usage"]
    elapsed=time.perf_counter()-t0
    tokens=usage["completion_tokens"] if usage and usage.get("completion_tokens") else chunks
    return tokens, ttft or elapsed, elapsed

def pct(values, percentile):
    if not values:
        return 0.0
    ordered=sorted(values)
    index=max(0, min(len(ordered)-1, math.ceil(len(ordered)*percentile)-1))
    return ordered[index]

# warm up
one(0)
print(f"{'conc':>4} | {'agg tok/s':>9} | {'avg tok/s':>9} | {'avg TTFT':>8} | {'p95 TTFT':>8} | {'wall s':>7} | {'tokens':>7}")
print("-"*82)
for c in (int(x) for x in levels):
    t0=time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=c) as ex:
        results=list(ex.map(one, range(c)))
    wall=time.perf_counter()-t0
    toks=[r[0] for r in results]
    ttfts=[r[1] for r in results]
    tot=sum(toks)
    print(f"{c:>4} | {tot/wall:>9.1f} | {tot/wall/c:>9.1f} | {sum(ttfts)/len(ttfts)*1000:>7.0f}ms | {pct(ttfts, 0.95)*1000:>7.0f}ms | {wall:>7.2f} | {tot:>7}")
PY
