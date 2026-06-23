# Qwen3.6-35B-A3B on 4× Intel Arc B70 (vLLM-XPU)

## Current benchmark results

Measured 2026-06-23 after rebuilding `qwen36-vllm-graph:b70` and restarting the
Compose stack. Command:

```
./concbench.sh "1 2 4 8 16 32 48 64" 128 8100
```

Each concurrent user sends one streaming completion request with
`max_tokens=128`, `temperature=0.0`, `ignore_eos=true`, `stream=true`, and
`stream_options.include_usage=true`.

| concurrent users | aggregate tok/s | avg tok/s per user | avg TTFT | p95 TTFT | wall s | generated tokens |
|------------------|-----------------|--------------------|----------|----------|--------|------------------|
| 1 | 66.2 | 66.2 | 27 ms | 27 ms | 1.93 | 128 |
| 2 | 116.8 | 58.4 | 37 ms | 48 ms | 2.19 | 256 |
| 4 | 240.4 | 60.1 | 62 ms | 74 ms | 2.13 | 512 |
| 8 | 484.3 | 60.5 | 101 ms | 112 ms | 2.11 | 1024 |
| 16 | 988.5 | 61.8 | 109 ms | 116 ms | 2.07 | 2048 |
| 32 | 1916.5 | 59.9 | 120 ms | 127 ms | 2.14 | 4096 |
| 48 | 1708.7 | 35.6 | 152 ms | 187 ms | 3.60 | 6144 |
| 64 | 2823.1 | 44.1 | 182 ms | 255 ms | 2.90 | 8192 |

A Docker Compose stack that serves
**Qwen/Qwen3.6-35B-A3B** with an OpenAI-compatible API on **4 of the 6 Intel
Arc B70 (Battlemage) GPUs** in this box, using vLLM on the XPU backend.

Runtime files live in this folder: model weights, launch script, GPU-prep, and
benchmarks. The only host dependency is the Docker engine and the
`intel/llm-scaler-vllm:1.4` image.

```
docker compose up -d         # pin GPUs (gpu-prep) then serve (vllm)
docker compose logs -f vllm  # watch the load + graph capture
./benchmark.sh               # measure single-request tok/s  (target >= 75)
```

API: `http://localhost:8100/v1` — model id `qwen3.6-35b-a3b`.
Web UI (streaming chat): `http://localhost:8080` — the `webui` container.

---

## Rebuilding the image from a fresh clone

`build/` is intentionally ignored by Git. Before running `docker build`, clone
vLLM main into `build/vllm-main`; the Dockerfile copies that local checkout into
the image and does not recreate it automatically.

```
mkdir -p build
git clone https://github.com/vllm-project/vllm.git build/vllm-main
git -C build/vllm-main checkout 4a083cc858f075209dd964ade48c0f8ec87c3393
docker build -f Dockerfile.vllm-graph -t qwen36-vllm-graph:b70 .
```

That commit is the latest tested local checkout for the recorded results. To
test newer vLLM code, checkout `main` or another commit in `build/vllm-main`
before rebuilding.

---

## Files

| File                 | Purpose                                                              |
|----------------------|---------------------------------------------------------------------|
| `docker-compose.yml` | The stack: `gpu-prep` (one-shot) → `vllm` (server).                  |
| `.env`               | All tunables (TP size, context, perf toggles, GPU selection).       |
| `serve.sh`           | Runs inside the container; builds the `vllm serve` command.         |
| `prepare-gpus.sh`    | Standalone GPU power-state fix (run once per boot if not using compose). |
| `benchmark.sh`       | Streams one request, prints decode tok/s and PASS/FAIL vs 75.       |
| `webui/`             | Tiny stdlib-only streaming chat UI + SSE proxy (`webui` service, port 8080). |
| `models/Qwen3.6-35B-A3B/` | Cached BF16 weights (26 shards, ~67 GB), mounted read-only at `/model`. |

---

## The hardware, and the one non-obvious gotcha

`lspci` shows 6× `8086:e223` (Arc B70 / Battlemage), each **34 GB**, on the
**`xe`** kernel driver:

| card | PCI       | render node  | used? |
|------|-----------|--------------|-------|
| card1 | 63:00.0  | renderD128   | free  |
| card2 | 43:00.0  | renderD129   | **TP rank 0** |
| card3 | 47:00.0  | renderD130   | **TP rank 1** |
| card4 | 23:00.0  | renderD131   | **TP rank 2** |
| card5 | 27:00.0  | renderD132   | **TP rank 3** |
| card6 | 03:00.0  | renderD133   | free  |

(card0 is the AST BMC display, not a GPU.)

### Why `gpu-prep` exists — the Battlemage runtime-PM deadlock

Out of the box the `xe` driver has **runtime power-management autosuspend**
enabled (`/sys/class/drm/cardN/device/power/control = auto`). When the GPUs go
idle they drop to `D3hot`; the **resume path deadlocks** against the GPU's GuC
firmware. Kernel stacks of the wedged threads show exactly this:

```
xe_guc_submit_reset_wait        <- suspend stuck waiting on GuC
xe_pm_runtime_resume_and_get    <- a concurrent display-poll resume racing it
```

Once wedged, *any* access to the card — even `lspci` or `sycl-ls` — blocks in
uninterruptible (`D`) sleep and cannot be killed; only a reboot clears it.
Launching several GPU enumerations at once is enough to trigger it.

**The fix:** pin the cards active before use, which removes the
suspend/resume cycle entirely:

```
echo on > /sys/class/drm/cardN/device/power/control   # runtime_status -> active
```

`gpu-prep` (and `prepare-gpus.sh`) do this for cards 2–5 via a privileged
container — **must be re-run after every host reboot** (compose does it
automatically). It does *not* need host `sudo`; membership in the `docker`
group is enough.

> The GPUs are only visible to `xpu`/level-zero discovery as root, which is why
> we test from inside the container (it runs as root with the render nodes
> mapped in).

---

## How 4-of-6 GPU isolation works

Rather than juggle `ZE_AFFINITY_MASK`, the compose maps **only** the four
render nodes `renderD129..132` into the container. Level-zero therefore
enumerates exactly 4 devices (`xpu:0..3`), and `--tensor-parallel-size 4` puts
one rank on each. cards 1 and 6 are never touched and remain free for other
workloads. To change the selection, edit the `devices:` list in
`docker-compose.yml` **and** the card ids in `gpu-prep` / `prepare-gpus.sh`.

---

## Reverse-engineering the Reddit command

The referenced post ran a *custom* image (`t212-vllm-graph-vp-cs`, vLLM `main`
plus a patched `xpu_communicator.py`). We reproduce the same behaviour on the
stock, known-good `intel/llm-scaler-vllm:1.4` image (vLLM `0.14.1.dev0`,
torch `2.10+xpu`), which already ships the multi-Arc communicator and registers
the model architecture (`Qwen3_5MoeForConditionalGeneration`), so the custom
file mounts are unnecessary.

What carried over verbatim (proven for this exact hybrid linear-attention +
full-attention MoE):

* `--ipc host`, `--shm-size 32g` → compose `ipc: host`, `shm_size: 32gb`
* XPU graph + custom all-reduce + SYCL collectives:
  `VLLM_XPU_ENABLE_XPU_GRAPH=1`, `VLLM_XPU_CUSTOM_AR=1`, `CCL_ENABLE_SYCL_KERNELS=1`
* `DISABLE_ESIMD_{FUSED_INPUT,QKV,ATTN_GEMV,DENSE,MOE}=1`
* `--compilation-config` with `cudagraph_mode=FULL_DECODE_ONLY`, the full
  `splitting_ops` list (covers this model's GatedDeltaNet / mamba / full-attn
  layers) and `cudagraph_capture_sizes` — see `serve.sh` (gated by
  `ENABLE_GRAPH` in `.env`).
* `--tensor-parallel-size 4 --dtype bfloat16 --reasoning-parser qwen3`

`--max-model-len` defaults to **32768** here (fast startup, smaller KV) instead
of 262144; bump it in `.env` — KV easily fits in 34 GB cards.

---

## ✅ Result: correct XPU graph capture at ~72 tok/s single request

The shipped default (`qwen36-vllm-graph:b70` + PIECEWISE cudagraph) serves
**correct** output at **~72 tok/s single request** on 4× Arc B70 at BF16 — a ~6×
speedup over eager. The one fix that unlocked it: an **in-place XPU all-reduce**
(`patches/xpu_communicator.py`). See "The fix" below.

| config | image | output | single-request |
|--------|-------|--------|----------------|
| **PIECEWISE graph + in-place all-reduce** ← default | graph:b70 | ✅ correct | **~72 tok/s** |
| inductor only (graph off) | graph:b70 | ✅ correct | ~16 tok/s |
| eager (`--enforce-eager`) | stock 1.4 | ✅ correct | ~12 tok/s |
| PIECEWISE graph, stock all-reduce (`.clone()`) | graph:b70 | ❌ garbage | (61) |
| any cudagraph on stock `intel/llm-scaler-vllm:1.4` (torch 2.10) | — | ❌ no XPU graph API | — |

### The fix

vLLM-main's XPU `all_reduce` did `output = input_.clone(); dist.all_reduce(output)` —
returning a **fresh tensor every step**. Under cudagraph the captured graph is
bound to the capture-time address, so on replay it read **stale** all-reduce
output → garbage decode (coherent first token, then repetition like `!!!!`).
`patches/xpu_communicator.py` makes the reduce **in-place** (`dist.all_reduce(input_)`,
return `input_`) so the address is stable across replays — and it's baked into
the image by `Dockerfile.vllm-graph`. (This is exactly the role of the Reddit
poster's custom `xpu_communicator.car.py`.)

Other XPU-graph dead-ends ruled out along the way: FULL / FULL_DECODE_ONLY modes
crash (gdn/mamba/FA kernels use SYCL-Graph-incompatible `work_group_scratch_memory`),
and `cudagraph_copy_inputs` is buggy on XPU — so we use **PIECEWISE** + the AR patch.

### Earlier findings (stock `intel/llm-scaler-vllm:1.4`, torch 2.10)

| config | output | single-request |
|--------|--------|----------------|
| eager (`--enforce-eager`) | ✅ correct | ~12 tok/s |
| torch.compile / inductor | ❌ garbage | — (miscompiles this arch on torch 2.10) |
| MTP speculative | 💥 crash | — (`gdn_attention` lacks `spec_sequence_masks`) |

**The hardware is NOT the limit.** Aggregate throughput scales perfectly with
concurrency, proving the GPUs are idle between kernels at batch=1:

| concurrent requests | aggregate tok/s | per-request |
|---------------------|-----------------|-------------|
| 1 | 11.9 | 11.9 |
| 4 | 47.9 | 12.0 |
| 8 | **94.9** | 11.9 |

So single-request decode is **host-overhead / all-reduce-launch bound**. The fix
is graph capture (CUDA-graph / XPU-graph), which collapses the per-step launch
overhead — exactly what would take single-request from ~12 to 75+ tok/s. But on
this image both acceleration paths are broken for this **brand-new**
`Qwen3_5MoeForConditionalGeneration` hybrid arch:

* `VLLM_XPU_ENABLE_XPU_GRAPH` / `VLLM_XPU_CUSTOM_AR` from the Reddit command are
  **no-ops here** — grep shows they aren't read anywhere in this vLLM build.
  They belonged to the poster's *custom* image (vLLM `main` + patched
  `xpu_communicator.py`), which is what actually delivered their 100 tok/s.
* The stock inductor compile miscompiles the model (garbage), and MTP
  speculative decoding hits an unimplemented XPU kernel path.

## Custom vLLM-main + torch-2.12 graph image (`Dockerfile.vllm-graph`)

XPU graph capture — the thing that closes the 6× single-request gap — requires
`torch >= 2.11` (`vllm.utils.torch_utils.supports_xpu_graph()` gates on it; the
stock image's torch 2.10 has **no** `torch.xpu.XPUGraph` API at all). So we built
`qwen36-vllm-graph:b70` on top of the Intel base, **pip-only** (no SYCL recompile,
no IPEX — vLLM-main XPU dropped both):

- `torch==2.12.0+xpu` (brings `torch.xpu.XPUGraph`)
- prebuilt `vllm_xpu_kernels==0.1.10` abi3 wheel (the newest release, 2026-06-18)
- vLLM `main` editable at `/opt/vllm-main`

Launch it by overriding env (see `.env` knobs):

```
VLLM_IMAGE=qwen36-vllm-graph:b70 ENABLE_GRAPH=1 VLLM_XPU_ENABLE_XPU_GRAPH=1 \
CUDAGRAPH_MODE=PIECEWISE GPU_MEMORY_UTILIZATION=0.80 MAX_NUM_SEQS=4 \
CG_SIZES=1,2,4 docker compose up -d --force-recreate vllm
```

### Results & the remaining wall

| config (custom image) | output | single-request |
|---|---|---|
| graph OFF (inductor only) | ✅ correct | ~15.8 tok/s |
| **PIECEWISE graph, `copy_inputs=false`** | ❌ garbage | **61 tok/s** |
| PIECEWISE graph, `copy_inputs=true` | 💥 crash | — (`stride 2048!=2049`) |
| FULL / FULL_DECODE_ONLY (FA or SDPA) | 💥 crash | — (scratch memory) |

**The speed target is reachable — 61 tok/s with the graph, 5× the eager floor.**
What blocks *correct* graph output is genuine bleeding-edge XPU-graph immaturity
for this brand-new **hybrid** (GatedDeltaNet/mamba + full-attn) MoE:

- **FULL mode** can't capture: the gdn/mamba **and** FlashAttention kernels in
  `vllm_xpu_kernels` 0.1.10 use `sycl_ext_oneapi_work_group_scratch_memory`,
  which "is not yet available for use with the SYCL Graph extension". Switching
  to the `TORCH_SDPA` attention backend doesn't help (gdn/mamba still use it).
- **PIECEWISE mode** captures fine (61 tok/s) but the captured decode graph
  produces garbage. **Root cause (precise):** an XPU custom op's *fake/meta*
  kernel declares a **contiguous** output while the real kernel returns a
  **hidden-size-padded** tensor (stride 2049 for a width-2048 row). Inductor
  bakes the contiguous stride into the captured graph; at replay the real padded
  tensor mismatches:
  ```
  assert_size_stride(arg16_1, (3, s18), (s7, 1))   # in the inductor-compiled subgraph
  AssertionError: expected size 3==3, stride 2048==2049 at dim=0
  "This error most often comes from an incorrect fake (aka meta) kernel for a custom op."
  ```
  With `cudagraph_copy_inputs=true` it's a hard crash; with `false` it's silent
  garbage. Without cudagraph (graph OFF) the real kernels run with correct
  strides → correct.

  Reading the actual inductor-generated subgraph pins it down: `arg16_1` is an
  **int64 (num_tokens, 2048) index tensor** with padded stride 2049, feeding a
  fused gather `triton_poi_fused_0(arg16_1, table) -> buf`. The PIECEWISE graph
  captures it with the **warmup-step indices** and does not refresh them on
  replay → it gathers stale rows → garbage. Neither `cudagraph_copy_inputs`,
  `TORCHINDUCTOR_SIZE_ASSERTS=0`/`ALIGNMENT_ASSERTS=0`, forcing the gdn output
  contiguous (`patches/qwen_gdn_linear_attn.py`), nor smaller capture sets fixes
  it. This is a genuine upstream vLLM-XPU cudagraph integration bug for this
  brand-new hybrid `qwen3_5_moe` arch (XPU full/piecewise graph is explicitly an
  in-progress item on vLLM's 2026-Q2 roadmap) — not a one-line config fix.

`VLLM_XPU_ENABLE_XPU_GRAPH` and `--compilation-config cudagraph_mode=...` from the
Reddit command *are* honored by vLLM-main (they were no-ops only on the stock
0.14 image). The poster's 100 tok/s almost certainly relied on their patched
`xpu_communicator.py` and/or a torch/kernels build that sidesteps the two issues
above.

### Getting to correct 75 tok/s single-request — remaining options
1. **Wait for / cherry-pick upstream** — XPU full-graph is explicitly an
   in-progress item on vLLM's 2026-Q2 roadmap; the mamba-padding cudagraph stride
   bug and the SYCL-Graph scratch-memory limitation are upstream fixes.
2. **Deep patch** — patch vLLM/torch to force-contiguous the padded boundary
   tensors (or avoid the 9.92% mamba page padding) so `copy_inputs` works. High
   effort, uncertain.
3. **INT4 on fewer GPUs** — `vllm_int4_for_multi_arc`; drops TP (kills the
   all-reduce overhead) + 4× less bandwidth → likely clears 75 eager, but not BF16.
4. **Batch** — already ~95 tok/s aggregate @8 concurrent today, correct & stable.

---

## Common operations

```
docker compose up -d                 # start
docker compose down                  # stop
docker compose logs -f vllm          # logs
ENABLE_GRAPH=0 docker compose up -d   # baseline (no cudagraph) for comparison

# quick smoke test
curl -s localhost:8100/v1/completions -H 'content-type: application/json' \
  -d '{"model":"qwen3.6-35b-a3b","prompt":"Hello","max_tokens":32}' | python3 -m json.tool
```
