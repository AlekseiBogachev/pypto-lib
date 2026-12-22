# Kimi-Linear-48B-A3B-Base

`models/kimi_linear_48b_a3b/` will implement
[Kimi-Linear-48B-A3B-Base](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base)
(`kimi_linear`, `KimiLinearForCausalLM`) on **Ascend a2a3**: component
kernels with Torch goldens, W8A8 checkpoint staging, composed MoE entries,
chunk-capable prefill and decode forwards, and the L3 entries that PyPTO
Serving drives for resident generation. No code exists in the directory
yet; this page is the architecture contract for its development and the
Phase-1 study deliverable of the Kimi bring-up plan. It pins the checkpoint
shape, the operator and function inventory to be developed, the layer
composition and forward ABI, the deployment geometry, and the validation
gates. Every operator below must be developed bottom-up — operator,
component, layer, backbone — with its own Torch golden and bounded
validation case before it is composed.

Kimi-Linear-48B-A3B is a hybrid linear-attention MoE: 46 of its 61 backbone
layers run Kimi Delta Attention (KDA) and 15 run full GQA attention with
RoPE, three KDA layers per full-attention layer. The FFN is a routed MoE
(128 experts, 8 active) after one dense layer. The residual stream is plain
pre-norm: there are no hyper-connections, no kpool indexer, no vision tower,
and the Base checkpoint ships no MTP layer. Because
[GLM-5.3-Flash](../glm5_3_flash/index.md) already ports KDA in
`models/glm5_3_flash/kda.py`, and
[Qwen3.8-27B](../qwen3_8_27b/index.md) ports grouped-head delta-rule
operators plus a GDN/full-attention hybrid, this model is primarily a
re-composition of existing machinery rather than a from-scratch kernel
effort.

## Development priorities

- Performance target: one L3 orchestration per prefill chunk and one per
  decode step covering all 61 layers, final normalization and the
  vocabulary head, with resident W8A8 weights, stable request slots and
  communication windows reused across forwards.
- Compatibility requirements: preserve the W8A8 weight layout and
  quantization boundaries, the KDA 16-token recurrence chunk and 128-token
  checkpoint contract, the paged attention-history cache group alongside
  the rolling KDA-state group, and the TP8/EP8 and TP16/EP16 geometries
  declared in the forward ABI.
- Deferred performance work: kernel tuning, TP16 numerical validation and
  the serving performance baseline, and any MTP drafter for non-Base
  checkpoints.

## Why W8A8, and why a2a3 forces it

The a2a3 cube cannot execute FP8 or MX: `Intrinsic_mmad` in CANN's
`Ascend910_9392.ini` SoC config offers only `s32s8s8` / `u32u8u8` / `u8s8`
and the fp16/fp32 forms. INT8 is therefore the only quantized path, the
int8 cube fractal is MKN `16, 32, 16`, and every quantized K tile must be a
multiple of 32. The released Base checkpoint is BF16 safetensors, so unlike
the GLM port there is no FP8 decode step, but the production weights are
still the msmodelslim W8A8 conversion: 48B of BF16 weights is ~96 GiB, and
W8A8 halves it while matching the vLLM-Ascend A3 recipe. A BF16 build
(à la `qwen3_8_27b_bf16`) remains a viable accuracy fallback; the choice is
a Phase-1 decision recorded here once the staged checkpoint is measured.

## Checkpoint shape

Field values mirror the published `config.json` under their HuggingFace
names. They must be cross-checked against `model.safetensors.index.json`,
and the parameter-group accounting must sum to the published total, before
any kernel work starts — a misread config is the cheapest bug to catch and
the most expensive to debug later. Entries marked `(*)` are the values the
Phase-1 study must confirm first.

| Property | Value |
| --- | ---: |
| Architecture / `model_type` | `KimiLinearForCausalLM` / `kimi_linear` |
| Hidden size | 2,048 |
| Backbone layers | 61 |
| KDA layers | 46 |
| Full-attention layers | 15 (`linear_attention_layer_pattern = "3:1"`) (*) |
| KDA key heads / value heads | 16 / 32 |
| KDA key head dim / value head dim | 128 / 128 |
| KDA conv kernel | 4 (depthwise causal, SiLU) |
| Full-attention Q heads / KV heads | 32 / 4, head dim 128 (*) |
| RoPE | full attention only, `rope_theta` 5,000,000 (*) |
| Routed experts / active experts | 128 / 8, no shared experts (*) |
| Dense layers / dense intermediate | 1 / 6,144 (*) |
| MoE intermediate | 768 (*) |
| Router | sigmoid + correction bias, renormalized top-8, `routed_scaling_factor` 2.5 (*) |
| Residual | plain pre-norm, no hyper-connections |
| Vocabulary | 163,840, tied embeddings (*) |
| Maximum position | 131,072 (*) |
| MTP | none in the Base checkpoint |
| Total parameters | ~48 B — must match the checkpoint index sum |

The attention schedule repeats three KDA layers then one full-attention
layer. The exact phase — full attention at `layer_idx % 4 == 3`, or at
`layer_idx % 4 == 1` with a leading KDA layer — must be read from the
checkpoint tensor names before the layer schedule in `config.py` is frozen:
KDA layers carry `in_proj_qkvz` / conv / gate weights, full-attention layers
carry `q_proj` / `k_proj` / `v_proj` / `o_proj`, so the index file
distinguishes them without ambiguity.

### Phase-1 cross-check list

- Attention-schedule phase and layer counts (46/15).
- MoE sizing: expert count, `moe_intermediate_size`, top-k, scaling factor,
  shared-expert absence — these drive the expert slabs and the router sort
  window.
- Dense-layer count and `intermediate_size`.
- Full-attention head layout (32/4, head dim 128) and `rope_theta`;
  presence or absence of QK-RMSNorm weights (`q_norm` / `k_norm`).
- KDA gate-MLP topology: bottleneck width and the per-head decay-logit and
  beta projection widths (the GLM port uses a 128-channel bottleneck).
- Vocabulary size and whether embeddings are tied.
- `max_position_embeddings`, RMSNorm epsilon, release dtype (BF16).
- Parameter-group accounting sums to the published total, mirroring the
  GLM 321.2 G check.

## What differs from GLM-5.3-Flash, and from Qwen3.8-27B

GLM-5.3-Flash is the nearest port because its KDA is Kimi's algorithm
(chunked core and recurrent fallback). Five things do not lift:

- **The KDA head layout is grouped.** GLM runs 64 unified heads
  (`q = k = v` width). Kimi-Linear runs 16 key heads against 32 value
  heads: `q` and `k` carry 16 heads, `v` / `z` / `β` / gates / state /
  output carry 32, and value head `h` reads key head `h // 2`. The
  chunked and recurrent cores must carry this GQA-style grouping, which
  `models/qwen3_8_27b/` already implements for GDN (its 48/16 layout uses
  `h // 3`). Hidden 2048 (vs GLM 4096) resizes every projection tile.
- **Full attention is GQA with RoPE, not NoPE MLA + indexer.** Nothing from
  `glm5_3_flash/attention.py`, `indexer.py` or `vision.py` applies. Port
  paged GQA attention and the rope table machinery from
  `deepseek_v4_flash_mtp/qkv_proj_rope.py` and
  `qwen3_14b/paged_attention_pypto.py` / `rope_qkv_regen.py`. With 4 KV
  heads, TP8 and TP16 require KV-head replication, which MLA never needed.
- **The residual is plain.** No mHC streams, Sinkhorn mixing or `mhc*.py`
  files at all. Layers are standard pre-norm with a fused residual-add +
  RMSNorm, as in `qwen3_8_27b_bf16/norm_comm.py`.
- **The router fits the default sort window.** 128 experts fit the
  `SCORE_PAD = 256` window of `deepseek_v4_flash_mtp/gate.py`, so GLM's
  pad growth to 512 and the extra `pl.mrgsort` merge-tree level are not
  needed.
- **Embeddings are tied.** The vocabulary head is the transposed embedding
  table, so head shards reuse the embedding staging (one table, two
  readers), unlike GLM's separate BF16 head.

Relative to Qwen3.8-27B, the deltas are MoE (Qwen3.8 is dense-FFN), KDA's
input-dependent low-rank gates instead of GDN's static `a`/`b` projections,
and W8A8 instead of that model's mixed A8W8/BF16 split.

## Directory skeleton

```
models/kimi_linear_48b_a3b/
  config.py           # model config, layer schedule, TP/EP parsing, validators
  utils.py            # checkpoint reading, parameter-group accounting, host helpers
  weights.py          # lazy safetensors store, W8A8 slab layout, --layer N --fetch
  kda.py              # KDA projections, conv, chunked core, recurrence, output, restore
  attention.py        # GQA projections, QK norm, RoPE, paged attention, output projection
  rope.py             # rope cos/sin tables and application
  gate.py             # sigmoid router: scores, bias, TopK, renormalization, scaling
  expert_routed.py    # W8A8 routed expert slabs (grouped GEMMs, quantizer epilogues)
  dense_mlp.py        # W8A8 SwiGLU for the dense layer
  moe.py              # MoE transport: dispatch, all_to_all, combine (prefill/decode share)
  rmsnorm.py          # pre-norm, gated RMSNorm, fused residual-add + norm
  linear.py           # BF16 GEMM tiles and goldens shared by unquantized projections
  elementwise.py      # accurate sigmoid / silu / exp / rsqrt / divide primitives
  quantization.py     # per-token INT8 activation quantization shared by projections
  embedding.py        # prefill host lookup and decode NPU lookup over vocab shards
  lm_head.py          # tied, vocabulary-sharded head, FP32 widening, CPU reference
  layer.py            # chunk-capable shared layer: layouts, comm epochs, ring heaps
  decode_layer.py     # decode composition over local token rows
  prefill_fwd.py      # complete prefill backbone loop, L3 entry, CPU reference checks
  decode_fwd.py       # complete decode backbone loop, L3 entry, NPU embedding
  serving_contract.py # importable without PyPTO: scheduling and shape limits
  mtp.py              # only if a staged checkpoint ships MTP weights
```

`prefill_fwd.py` and `decode_fwd.py` own their backbone loops and must not
import each other; both compose the shared operators in `layer.py`, which
owns their tensor layouts and communication-epoch bounds.

## Operator inventory

### KDA (`kda.py`)

Adapted from `models/glm5_3_flash/kda.py`, parameterized for the grouped
16/32 head layout and hidden 2048. Keep GLM's tiling lessons: batched cube
QKV with N=64/K=256, the two-stage low-rank gate projections, the 48-worker
AIV caps, the 32,255-block launch bound, and the sequential four-tap FP32
convolution accumulation order.

| Operator / function | What it computes |
| --- | --- |
| `kda_projection` | W8A8 in-projection `q | k | v | z` (widths 2048 + 2048 + 4096 + 4096) with active-row QKV, plus the low-rank gate bottleneck, the per-value-head beta and decay-logit projections; every stage rounds to BF16 at its consumer boundary |
| `kda_conv_prefill` / `kda_conv_recurrent` / `kda_conv_decode` | depthwise causal 4-tap convolution over the 8,192 q/k/v channels with the corrected SiLU, FP32 tap accumulation, BF16 state/output boundaries, and conv-state snapshot rows |
| `kda_chunk_core` | the chunked Kimi delta rule: chunk-local gate cumsum, the gated strictly-lower-triangular key-key matrix, the `(I + A)^-1` triangular solve in FP32, the WY representation, the inter-chunk state recurrence, and the intra- plus inter-chunk output — the GLM fused core with grouped heads |
| `recurrent_kda` / `decode_kda` | the per-request serial recurrence over the 16-token chunks and single decode tokens, bounded AIV workers, empty-slot metadata checks |
| `kda_output` | output L2-normalization over head rows, the z-gated RMSNorm, and the W8A8 output projection 4,096 → 2,048 |
| `kda_restore_states` | seed / working / checkpoint state-row publication and restore for prefix hits and slot reset |
| `stack_conv_weight` | per-layer conv weight stacking for the backbone loops |
| goldens | `golden_kda_conv_*`, `golden_kda_projection`, `golden_kda_output`, `golden_decode_kda`, `golden_prefill_kda_fp32` / `_mixed_precision`, `kda_forward` / `synthetic_kda`, and the `run_*` bounded case entries under `--component` |

If the six-stage split of `models/qwen3_8_27b/`
(`chunk_cumsum`, `scaled_dot_kkt`, `solve_tril`, `wy_fast`, `chunk_h`,
`chunk_o_pipe`) is cheaper to adapt for grouped heads than GLM's fused
core, lift those operators instead — but keep one implementation, shared by
standalone validation and the composed layer.

### Full attention (`attention.py`, `rope.py`)

New composition; no MLA or indexer machinery applies.

| Operator / function | What it computes |
| --- | --- |
| `qkv_proj` | W8A8 fused QKV projection: Q width 4,096 (32 × 128), KV width 512 × 2, with KV-head replication for TP > 4 |
| `qk_rmsnorm` | per-head RMSNorm of Q and K, if the checkpoint carries `q_norm` / `k_norm` |
| `build_rope_tables` / `apply_rope` | cos/sin tables at the configured theta and the rotary application to Q/K halves |
| `prefill_kv_write` | paged K/V append for the prompt chunks, block-table updates, halo handling for chunk boundaries |
| `prefill_attention` | causal GQA scores and softmax over the paged history plus the current chunk, software-pipelined over query tiles |
| `decode_kv_append` | single-token K/V append to the paged cache |
| `decode_attention` | SplitKV streaming decode attention over the block table, one query token per active request row |
| `o_proj` | W8A8 output projection 4,096 → 2,048, row-parallel with the TP all-reduce |
| goldens | per-operator Torch references and bounded case entries for prefill, decode and mixed ragged batches |

### Router (`gate.py`)

Lifted from `models/glm5_3_flash/gate.py` at the smaller expert count;
`SCORE_PAD` stays 256 and the `pl.sort32` + `pl.mrgsort` merge tree keeps
the `deepseek_v4_flash_mtp` depth. The router scores with `sigmoid`, adds
the correction bias, takes the top-8, renormalizes and applies the routed
scaling factor. `router_forward` is the reference; `golden_gate`,
`compare_route_indices` and `compare_route_weights` are the goldens. The
router normalizes its input in BF16 and computes logits and scores in FP32;
do not change those boundaries.

### Experts (`expert_routed.py`, `dense_mlp.py`, `moe.py`)

| Operator / function | What it computes |
| --- | --- |
| `expert_routed` | W8A8 expert slabs: paired INT8 gate/up projections around a resident L1 input tile, 128-column fragments, grouped W2 output tiles, partial-row maxima published for the per-token quantizer |
| `dense_mlp` | W8A8 SwiGLU for the dense layer: column-parallel gate/up, row-parallel down |
| `moe_dispatch` / `moe_combine` | token ownership, owner-row padding to `ceil(capacity / (TP * 16)) * 16`, the `all_to_all` expert exchange and the TP token restoration |
| `prefill_ring_heap` / `prefill_layer_ring_heap` | ring-heap sizing for routed scratch, gate buffers, shared intermediates; 16 MiB reserve, power-of-two rounding, `PTO2_RING_HEAP` env budget |

Routed experts stay complete on their EP rank (full 768 intermediate); the
router and all replicated tensors stay whole. There is no shared expert
unless the cross-check finds one.

### Shared operators

| Operator / function | What it computes |
| --- | --- |
| `rms_norm` / `rms_norm_gated` / `l2norm` | pre-norm over hidden 2,048, the z-gated variant for KDA output, L2 norms for KDA q/k; FP32 partial merges, BF16 boundaries |
| `fused_residual_norm` | residual add followed by the next layer's RMSNorm in one task set |
| `bf16_matmul` / `golden_bf16_linear` | BF16 GEMM tiles for the unquantized projections and their goldens |
| `accurate_sigmoid` / `accurate_silu` / `accurate_exp` / `accurate_rsqrt` / `accurate_divide` | FP32-accurate elementwise primitives shared by KDA, router and norms |
| `quantize_activation` | per-token INT8 activation quantization with per-channel weight scales, shared by every W8A8 projection |
| `decode_embedding` | NPU token-embedding gather over BF16 vocabulary shards (20,480 rows per rank at TP8), inactive-row zeroing |
| `lm_head` | final NPU RMSNorm, tied vocabulary-sharded projection padded to a multiple of 64 rows, BF16 round then FP32 widen, host shard concatenation; `reference_lm_head_logits` for CPU validation |

### Composition (`layer.py`, `decode_layer.py`, `prefill_fwd.py`, `decode_fwd.py`)

- `config.py` resolves each layer's family — `AttentionKind.KDA` or
  `AttentionKind.FULL`, `MlpKind.DENSE` or `MlpKind.SPARSE` — through
  `layer_config(layer_id)`, plus `kda_layer_ids` / `full_attention_layer_ids`
  properties, and validates the schedule covers all 61 layers. It parses
  `--tp` / `--ep` and rejects uneven shards loudly, including the GQA
  KV-head replication factor.
- `layer.py` composes the shared chunk-capable layer for both phases:
  attention or KDA, router, MoE or dense FFN, residual adds, and the
  communication-epoch bounds. MoE transport selection at compile time.
- `decode_layer.py` composes decode over each rank's local token rows.
- `prefill_fwd.py:l3_prefill_fwd` and `decode_fwd.py:l3_decode_fwd` each
  submit one L3 orchestration for all 61 layers, final normalization and
  the vocabulary head. `prefill_fwd.py` additionally owns cache-maintenance
  kernels, CPU weight payload planning and independent CPU reference
  checks; `decode_fwd.py` owns the NPU embedding gather.
- The forward ABI starts at version 1:
  `forward_parameter_names()` for argument order (inputs, then `pl.InOut`,
  then outputs, scalars last), `forward_tensor_layouts()` for per-rank
  shapes and dtypes, `forward_geometry()` for the ABI version and
  capacities. Every contract change bumps and documents the version.
- Distributed split is manual, per the repo convention: `@pl.jit.host`
  orchestrator, `for r in pl.range(pld.world_size())`,
  `child(x[r], ..., device=r)`, `DistributedConfig`, `pld.window` buffers,
  `pld.tensor.allreduce` / `all_to_all`. No declarative device mesh.

### Cache groups and request lifecycle

Serving declares two cache groups over the shared grouped allocator:

- an **attention-history group** for the 15 full-attention layers' paged
  K/V (block size fixed in Phase 1; KV rows are the replicated 4-head
  layout per rank);
- a **rolling KDA-state group** carrying each request's convolution state
  `[3, C]` and recurrent state `[H_v_local, 128, 128]`, with the GLM row
  contract: one seed row, one private working row, and one destination row
  per 16-token recurrence chunk; checkpoints publish at completed
  128-token boundaries; a prefix hit reads checkpoint rows without
  modifying them; `reset_requests()` clears private working rows before
  slot reuse.

Nonterminal prompt chunks stay aligned to the KDA 16-token boundary; the
final prompt tail may be any length and decode appends one token. Host
sequence lengths commit only after a successful forward.

## Distributed deployment

The resident production forward targets TP8/EP8/DP1 on eight logical NPU
devices and TP16/EP16/DP1 on sixteen, TP and EP overlapping on the same
device group. Use separate compilation directories and processes per
topology; dimensions freeze at import time.

| Per-device geometry | TP8 / EP8 | TP16 / EP16 |
| --- | ---: | ---: |
| KDA value / key heads | 4 / 2 | 2 / 1 |
| KDA local conv channels (q + k + v) | 1,024 | 512 |
| Full-attention Q heads | 4 | 2 |
| Full-attention KV heads (replication) | 4 (2x) | 4 (4x) |
| Dense intermediate (column-parallel) | 768 | 384 |
| Routed experts per rank | 16 | 8 |
| Vocabulary shard rows (tied embedding + head) | 20,480 | 10,240 |
| MoE padded owner rows at packed capacity 576 | 80 | 48 |

The native per-rank resident weight plan (GiB table like GLM's
39.35 / 20.45) is a Phase-1 deliverable computed from the staged W8A8
checkpoint and recorded here before multi-card bring-up. KDA projection
tasks keep at most 512 channels and KDA output-norm tasks at most 64 head
rows; both fit the local buffers at either topology. AIV buffer budgets
stay under the 184 KiB platform limit — check tile plans before committing
a layout, as GLM's rejected 128×256 tile shows.

## Numerical boundaries

- KDA convolution: sequential four-tap FP32 accumulation before SiLU and
  BF16 conversion, identical in bulk, request-head and decode paths; do not
  reassociate without a full logits regression.
- Chunked KDA: FP32 triangular inversion and block substitution; the
  intra-chunk/inter-chunk split and BF16 rounding boundaries follow the GLM
  core; aligned internal chunks require strict agreement with the
  whole-prefix execution.
- Router: BF16 normalized inputs, FP32 logits and sigmoid scores, unchanged
  TopK ordering and correction-bias semantics.
- W8A8: per-token INT8 activations, per-channel INT8 weights; every
  projection rounds to BF16 at its consumer boundary; quantized K tiles are
  multiples of 32 (hidden 2,048 and the 768/512 intermediates already are).
- Comparator thresholds: `rtol = atol = 0.02` for KDA and MoE components,
  the existing stricter norm/router gates elsewhere. Never relax a golden
  to make a port pass.

## Validation and bring-up gates

1. Every component entry runs its bounded cases green on `--sim`.
2. Single-card NPU component goldens pass at the target TP shard geometry
   through `task-submit` (card from `$TASK_DEVICE`, never hardcoded).
3. TP8/EP8 and TP16/EP16 complete prefill + decode **codegen** outside the
   queue (`--smoke` / compile-only; never hold a card for compile work).
4. Full-model device run with random weights produces coherent greedy
   structure; weights fetch per `weights.py --layer N --fetch`.
5. Whole-model CPU reference matches NPU prefill logits within gates before
   any acceptance — component tests alone are not acceptance.
6. `PYPTO_BENCH=1` baselines captured for the KDA front-end/output, router
   and MoE; these become the pre-optimization baseline.

```bash
# component validation (sim, then device via the queue)
python models/kimi_linear_48b_a3b/kda.py --component projection --tp 8 --ep 8 \
  -p a2a3 -d 0 --tokens 128 --active-tokens 32
PYPTO_BENCH=1 python models/kimi_linear_48b_a3b/gate.py --component router -p a2a3 -d 0
python models/kimi_linear_48b_a3b/attention.py --component decode -p a2a3 -d 0

# compile-only backbone checks, no card
python models/kimi_linear_48b_a3b/prefill_fwd.py -p a2a3 --smoke --layer-graph --fwd-layers 4
python models/kimi_linear_48b_a3b/decode_fwd.py -p a2a3 --smoke --layer-graph
```

The serving contract test lands as the single allowed file
`tests/contract/test_kimi_linear_serving_contract.py`, limited to the
interface observable by serving callers; operator correctness stays in the
executable entries. Repository hygiene per `AGENTS.md`: Python 3.10, ruff
line length 110, `python tests/lint/check_headers.py`,
`python tests/lint/check_english_only.py`, `ruff check --config ruff.toml .`,
and no `build_output/` artifacts in commits.
