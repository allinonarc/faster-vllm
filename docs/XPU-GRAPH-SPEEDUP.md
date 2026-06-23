# How the XPU graph speedup works (Qwen3.6-35B-A3B on 4× Arc B70)

This documents how single-request decode went from **~12 tok/s → ~70 tok/s**
(correct output, BF16, TP=4) on Intel Arc B70 (Battlemage), and the one bug that
made it hard.

---

## 1. The bottleneck: launch-overhead, not compute

Eager single-request decode was **~12 tok/s**. The proof that this was *overhead*
and not a hardware ceiling: aggregate throughput scaled almost linearly with
concurrency —

| concurrent | aggregate tok/s |
|---|---|
| 1 | ~12 |
| 4 | ~48 |
| 8 | ~95 |

If the GPUs were compute-bound at batch=1, adding concurrency wouldn't help. It
scaled ~linearly, which means at batch=1 the GPUs were **idle between kernels**.

Why: a 35B-A3B MoE activates only ~3B params per token (tiny compute per step),
but each decode step still fires **hundreds of kernel launches + ~80 tensor-parallel
all-reduces**. That host-side launch/sync overhead dominated the step time.

**The cure for launch overhead is graph capture**: record the whole decode step
once, then *replay* it as a single unit so the per-kernel launch cost disappears.

---

## 2. Prerequisite: an XPU stack that *has* graph capture

The stock `intel/llm-scaler-vllm:1.4` image shipped **torch 2.10+xpu**, which has
**no XPU graph API at all** (`torch.xpu.XPUGraph` doesn't exist), and its vLLM
(0.14) miscompiled this brand-new hybrid arch to garbage. vLLM gates the feature
on the torch version:

```python
# vllm/utils/torch_utils.py
def supports_xpu_graph() -> bool:
    return is_torch_equal_or_newer("2.11.0.dev")
```

So we built a custom image (`Dockerfile.vllm-graph`) on top of the Intel base —
**pip-only, no SYCL recompile, no IPEX** (vLLM-main's XPU backend dropped the IPEX
dependency):

- **`torch==2.12.0+xpu`** → brings `torch.xpu.XPUGraph` (verified: `XPUGraph`,
  `graph`, `graph_pool_handle`, `make_graphed_callables` all present, and it drives
  all 6 Battlemage GPUs).
- the prebuilt **`vllm_xpu_kernels==0.1.10`** abi3 wheel (the gdn/mamba/moe/FA
  SYCL kernels) — no need to compile kernels from source.
- **vLLM `main`** (editable at `/opt/vllm-main`) → has `supports_xpu_graph()` and
  the XPU cudagraph wiring that the April-2024 snapshot lacked.

> Note: the `vllm` console-script entrypoint is broken in the editable install
> (exits 127), so `serve.sh` launches via `python3 -m vllm.entrypoints.cli.main serve`.

---

## 3. Which graph mode: PIECEWISE, not FULL

vLLM exposes `cudagraph_mode` ∈ {NONE, PIECEWISE, FULL, FULL_DECODE_ONLY}.

- **FULL / FULL_DECODE_ONLY** (what the Reddit command used) **crash on XPU** with:
  ```
  The sycl_ext_oneapi_work_group_scratch_memory feature is not yet available
  for use with the SYCL Graph extension.
  ```
  The gdn (GatedDeltaNet), mamba, and FlashAttention kernels in
  `vllm_xpu_kernels` use that SYCL extension, and the SYCL Graph backend can't
  capture kernels that use it. Switching the attention backend to `TORCH_SDPA`
  doesn't help — gdn/mamba still use it. So FULL capture is impossible here.

- **PIECEWISE** works: it captures the compute "pieces" (RMSNorms, projections,
  MoE/MLP) **between** the ops listed in `splitting_ops`, while those listed ops
  — attention, mamba/gdn, and the **collectives** (`all_reduce`, `reduce_scatter`,
  `all_gather`) — run **eagerly**. The scratch-memory kernels stay eager, so
  capture succeeds.

Enabled with:
```
VLLM_XPU_ENABLE_XPU_GRAPH=1          # vLLM-main reads this to allow XPU cudagraph
--compilation-config '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[...],
                       "splitting_ops":[...]}'
```

This captured and ran at **~61 tok/s** — but produced **garbage** ("Paris" then
`!!!!`). Fast, but wrong.

---

## 4. The bug that mattered: a non-stable all-reduce buffer

### How a graph "replay" actually works

A captured graph records the exact **kernels and the memory addresses** they read
and write at capture time. On replay it re-runs those kernels against **the same
addresses**. So vLLM's whole cudagraph design depends on **persistent buffers**
that are updated *in place* each step — capture once, then overwrite the buffer
contents and replay.

### What broke it

In PIECEWISE mode the TP all-reduce is *eager* (it's in `splitting_ops`), and its
result is the **input to the next captured piece**. vLLM-main's XPU communicator
did this:

```python
# vllm/distributed/device_communicators/xpu_communicator.py  (stock)
def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
    output = input_.clone()              # <-- a BRAND-NEW tensor (new address) every step
    dist.all_reduce(output, group=self.device_group)
    return output
```

Because `.clone()` allocated a **fresh buffer at a new address on every step**,
the next *captured* piece kept reading from the **capture-time** address — i.e.
**stale data**. Result: prefill (eager) was fine, but every cudagraph-replayed
decode step computed on garbage → coherent first token, then degenerate
repetition.

This is why it was robust against every "input tensor" fix I tried
(combo_kernels, size/alignment asserts, the M-RoPE position-buffer stride,
`cudagraph_copy_inputs`): none of them addressed the moving all-reduce buffer.

### The fix

Make the all-reduce **in place** so the output keeps a **stable address**:

```python
# patches/xpu_communicator.py  (baked into the image via Dockerfile COPY)
def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(input_, group=self.device_group)   # reduce in place
    return input_
```

Now the reduced result lives at `input_`'s address — which is itself the prior
captured piece's persistent output buffer (also stable) — so the captured graph
reads correct, freshly-reduced data on **every** replay.

**Result: correct output at ~70 tok/s** (a hair faster than the 61 garbage run,
because it also drops the per-step clone allocation).

> This is exactly what the Reddit poster's mounted `xpu_communicator.car.py`
> ("car" = custom all-reduce) was doing. We re-derived the minimal version and
> `COPY` it into the image in `Dockerfile.vllm-graph`.

---

## 5. How it was diagnosed

1. Confirmed graph-OFF (inductor only) was **correct** but slow, and graph-ON was
   **fast but garbage** → the fault is specifically in **cudagraph replay**, not
   the compile.
2. The failure pattern — correct prefill, wrong from the first *decode* step,
   identical garbage regardless of which model input was patched — pointed to a
   buffer the captured graph reads that **moves between steps**.
3. The only such buffer crossing an eager→captured boundary every step (other
   than the model inputs, which we'd ruled out) was the **collective output**.
   Reading `xpu_communicator.all_reduce` showed the `.clone()`.

(En route, the inductor-generated subgraph in `~/.cache/vllm/.../inductor_cache`
was read directly to identify tensors like the int64 M-RoPE positions — a useful
technique, but a dead end here.)

---

## 6. Reproduce / knobs

Image build:
```
docker build -f Dockerfile.vllm-graph -t qwen36-vllm-graph:b70 .
```

Key serve flags / env (see `.env`, `serve.sh`):
```
VLLM_IMAGE=qwen36-vllm-graph:b70
ENABLE_GRAPH=1
VLLM_XPU_ENABLE_XPU_GRAPH=1
CUDAGRAPH_MODE=PIECEWISE          # FULL/FULL_DECODE_ONLY crash on XPU (scratch memory)
CG_SIZES=1,16,32,64              # decode batch sizes to capture
CG_COPY=false                    # copy_inputs is buggy on XPU; not needed with the AR fix
DTYPE=bfloat16                   # TP=4 across 4 of the 6 B70s
```

Gotchas worth remembering:
- **XPU graph capture has a resource ceiling of ~4–5 capture sizes** (level-zero
  `UR_RESULT_ERROR_OUT_OF_RESOURCES`). Spread the captures across your concurrency
  range; vLLM pads an un-captured batch *up* to the next captured size (but can't
  pad beyond the largest), so anything above the biggest captured size falls back
  to slow eager.
- `cudagraph_copy_inputs=true` is buggy on XPU (stride/size crashes) — not needed
  once the all-reduce is stable.
- The hybrid model's mamba page padding makes M-RoPE positions non-contiguous on
  purpose ("+1 dummy") — a red herring for this bug; leave it alone.

---

## 7. Results

| config | output | single-request |
|--------|--------|----------------|
| eager (stock image, torch 2.10) | correct | ~12 tok/s |
| inductor only (graph off, custom image) | correct | ~16 tok/s |
| **PIECEWISE graph + in-place all-reduce** | **correct** | **~70 tok/s** |
| PIECEWISE graph, stock `.clone()` all-reduce | garbage | (61) |

Concurrency (capture `{1,16,32,64}`, `max_num_seqs=64`):

| concurrent | total tok/s | per req |
|---|---|---|
| 1  | ~69  | ~69 |
| 32 | ~2016 | ~63 |
| 64 | ~2987 | ~47 |
