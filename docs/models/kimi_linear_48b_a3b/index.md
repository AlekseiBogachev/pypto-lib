# Kimi-Linear-48B-A3B-Base

`models/kimi_linear_48b_a3b/` will implement
[Kimi-Linear-48B-A3B-Base](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base)
(`kimi_linear`, `KimiLinearForCausalLM`) on **Ascend a2a3**: component
kernels with Torch goldens, W8A8 checkpoint staging, composed MoE entries,
chunk-capable prefill and decode forwards, and the L3 entries that PyPTO
Serving drives for resident generation. The directory currently carries the
porting base lifted from [GLM-5.3-Flash](../glm5_3_flash/index.md) (and one
file from [Qwen3.8-27B](../qwen3_8_27b_bf16/index.md)); every lifted file
documents its remaining adaptation in a TODO(kimi) header. This page is the
architecture contract for its development. Every operator below must be
developed bottom-up — operator, component, layer, backbone — with its own
Torch golden and bounded validation case before it is composed.

Kimi-Linear-48B-A3B is a hybrid linear-attention MoE: 20 of its 27 backbone
layers run Kimi Delta Attention (KDA) with 32 unified heads and 7 run
DeepSeek-V3-style MLA with NoPE, roughly three KDA layers per full-attention
layer with the final layer 26 also full attention. The FFN is a routed MoE
(256 experts, 8 active, plus one shared expert) after one dense layer. The
residual stream is plain pre-norm: there are no hyper-connections, no kpool
indexer, no vision tower, and the Base checkpoint ships no MTP layer.
Because GLM-5.3-Flash already ports both KDA and NoPE-MLA in
`models/glm5_3_flash/`, this model is a width and head-count retile of
existing machinery rather than a from-scratch kernel effort.

## Development priorities

- Performance target: one L3 orchestration per prefill chunk and one per
  decode step covering all 27 layers, final normalization and the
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
multiple of 32. The released Base checkpoint is BF16 safetensors (49.12 B
parameters = 98,245,528,576 bytes), so unlike the GLM port there is no FP8
decode step, but the production weights are still the msmodelslim W8A8
conversion: W8A8 halves the ~92 GiB of weights while matching the
vLLM-Ascend A3 recipe. A BF16 build (à la `qwen3_8_27b_bf16`) remains a
viable accuracy fallback; the choice is a Phase-1 decision recorded here
once the staged checkpoint is measured.

## Checkpoint shape

Field values are read from the published `config.json` and cross-checked
against `model.safetensors.index.json` (20,493 tensors; the per-layer
inventory matches the schedule below exactly). This table is **confirmed**;
the Phase-1 study that originally carried `(*)` markers is resolved, with
the remaining open items listed after it.

| Property | Value |
| --- | ---: |
| Architecture / `model_type` | `KimiLinearForCausalLM` / `kimi_linear` |
| Hidden size | 2,304 |
| Backbone layers | 27 |
| KDA layers | 20 |
| MLA layers | 7 — `{3, 7, 11, 15, 19, 23, 26}` 0-indexed (`linear_attn_config.full_attn_layers`, 1-indexed there) |
| KDA heads / head dim | 32 unified (q = k = v), 128 (`linear_num_heads`, `linear_head_dim`) |
| KDA conv | depthwise, kernel 4, SiLU, three per-tensor 4,096-channel convs (`q/k/v_conv1d`) |
| KDA decay gate | `f_a_proj` [128, 2304] → `f_b_proj` [4096, 128] with `A_log` [32] and `dt_bias` [4096] (fla `fused_kda_gate`) |
| KDA output gate | `g_a_proj` [128, 2304] → `g_b_proj` [4096, 128], `o_norm` = gated RMSNorm, sigmoid activation |
| KDA beta | `b_proj` [32, 2304], per head |
| MLA heads | 32 (`num_attention_heads = num_key_value_heads`; MQA-style shared latent) |
| MLA widths | q 6,144 = 32 × (128 nope + 64 rope); `kv_a_proj_with_mqa` 576 = 512 latent + 64 rope; `kv_b_proj` 8,192 = 32 × (128 + 128); o 4,096 → 2,304 |
| MLA positional encoding | **NoPE**: `mla_use_nope` asserted; the 64 rope channels exist in the weights but no rotary is ever applied — they pass through unrotated |
| Routed experts / active | 256 / 8, one shared expert (also `moe_intermediate_size` 1024) |
| Dense layers / dense intermediate | 1 (layer 0; `first_k_dense_replace` 1, `moe_layer_freq` 1) / 9,216 |
| MoE intermediate | 1,024, plain SiLU SwiGLU (`w1`/`w2`/`w3`) |
| Router | sigmoid + `e_score_correction_bias` for the choice only, renormalized top-8, `routed_scaling_factor` 2.446, `n_group` 1, `use_grouped_topk` true |
| Residual | plain pre-norm, no hyper-connections |
| Vocabulary | 163,840, **untied** embeddings (separate `lm_head.weight`) |
| Token ids | bos 163,584 · eos 163,586 · pad 163,839 |
| Maximum position | 1,048,576 (the checkpoint field is `model_max_length`) |
| MTP | none (`num_nextn_predict_layers` 0) |
| Total parameters | 49.12 B — confirmed: 98,245,528,576 bytes of BF16, 20,493 tensors |

The attention schedule repeats three KDA layers then one MLA layer, with
the final layer (26) also MLA. Confirmed from the tensor inventory: the 7
MLA layers carry `kv_a_proj_with_mqa` / `kv_a_layernorm` / `kv_b_proj`
weights, the other 20 carry the KDA gate and conv weights.

### Remaining open items

- The `linear_lower_bound` for the ported decay gate: confirm against fla's
  `fused_kda_gate` before tiling (the GLM port carries −5.0).
- The KDA 16-token recurrence chunk and 128-token checkpoint boundary stay
  implementation choices (GLM's contract), not checkpoint constants.
- The attention-history `BLOCK_SIZE` and the cache form (compressed 576-wide
  latent vs expanded per-head streams) — decided with the attention port.
- The per-rank resident W8A8 weight plan below is computed from the
  checkpoint index; re-measure it on the staged W8A8 slabs.

## What differs from GLM-5.3-Flash

GLM-5.3-Flash is the nearest port because its KDA is Kimi's algorithm and
its full attention is also NoPE MLA. The deltas are sizes and one deletion:

- **Sizes.** Hidden 2,304 (GLM 4,096) resizes every projection tile; KDA
  runs 32 unified heads (GLM 64), so q/k/v are 4,096 channels per tensor
  (GLM 8,192); 27 layers (GLM 45 + 1 MTP); dense intermediate 9,216 (GLM
  12,288); MoE intermediate 1,024 (GLM 2,048); vocabulary 163,840 (GLM
  154,880), also with a separate untied head.
- **No indexer.** GLM's full-attention layers carry a kpool DSA indexer
  (`indexer.py`, `INDEX_*`); Kimi's MLA layers are plain full attention.
  Nothing from `glm5_3_flash/indexer.py` applies.
- **NoPE form.** GLM's MLA has `qk_rope_head_dim = 0`; Kimi keeps 64 rope
  channels in `q_proj` and `kv_a_proj_with_mqa` but never rotates them. The
  port passes them through like GLM's NoPE-MLA at different widths.
- **The router fits the default sort window.** 256 experts fill
  `SCORE_PAD = 256` exactly, so GLM's pad growth to 512 and the extra
  `pl.mrgsort` merge-tree level are not needed.
- **Plain SiLU, not clamped.** The checkpoint's MLPs and experts are plain
  silu SwiGLU; drop GLM's `swiglu_limit` clamp -- `config.py` carries
  `swiglu_limit = inf` so the lifted clamp stages are no-ops until removed.
- **Plain residual.** No mHC streams, Sinkhorn mixing or `mhc*.py` files at
  all. Layers are standard pre-norm with a fused residual-add + RMSNorm, as
  in `qwen3_8_27b_bf16/norm_comm.py`.

Relative to Qwen3.8-27B, the deltas are MoE (Qwen3.8 is dense-FFN), KDA's
input-dependent low-rank gates (f/g MLPs) instead of GDN's static `a`/`b`
projections, and W8A8 instead of that model's mixed A8W8/BF16 split.

## Directory skeleton

```
models/kimi_linear_48b_a3b/
  config.py           # model config, layer schedule, TP/EP parsing, validators
  utils.py            # checkpoint reading, parameter-group accounting, host helpers
  weights.py          # lazy safetensors store, W8A8 slab layout, --layer N --fetch
  kda.py              # KDA projections, conv, chunked core, recurrence, output, restore
  attention.py        # MLA projections, latent cache, paged attention, output projection
  gate.py             # sigmoid router: scores, bias, TopK, renormalization, scaling
  expert_routed.py    # W8A8 routed expert slabs (grouped GEMMs, quantizer epilogues)
  expert_shared.py    # W8A8 shared expert added after the routed combine
  all_reduce.py       # tensor-parallel all-reduce
  dense_mlp.py        # W8A8 SwiGLU for the dense layer
  moe.py              # MoE transport: dispatch, all_to_all, combine (prefill/decode share)
  rmsnorm.py          # pre-norm, gated RMSNorm, fused residual-add + norm
  linear.py           # BF16 GEMM tiles and goldens shared by unquantized projections
  elementwise.py      # accurate sigmoid / silu / exp / rsqrt / divide primitives
  quantization.py     # per-token INT8 activation quantization shared by projections
  embedding.py        # prefill host lookup and decode NPU lookup over vocab shards
  lm_head.py          # untied, vocabulary-sharded head, FP32 widening, CPU reference
  layer.py            # chunk-capable shared layer: layouts, comm epochs, ring heaps
  decode_layer.py     # decode composition over local token rows
  prefill_fwd.py      # complete prefill backbone loop, L3 entry, CPU reference checks
  decode_fwd.py       # complete decode backbone loop, L3 entry, NPU embedding
  serving_contract.py # importable without PyPTO: scheduling and shape limits
  mtp.py              # only if a staged checkpoint ships MTP weights
```

`prefill_fwd.py` and `decode_fwd.py` own their backbone loops and must not
import each other; both compose the shared operators in `layer.py`, which
owns their tensor layouts and communication-epoch bounds. No `rope.py`: the
model is NoPE end to end.

## Operator inventory

### KDA (`kda.py`)

Adapted from `models/glm5_3_flash/kda.py`, at 32 unified heads and hidden
2,304 — a retile, not a redesign. Keep GLM's tiling lessons: batched cube
QKV with N=64/K=256, the two-stage low-rank gate projections, the 48-worker
AIV caps, the 32,255-block launch bound, and the sequential four-tap FP32
convolution accumulation order.

| Operator / function | What it computes |
| --- | --- |
| `kda_projection` | W8A8 in-projection `q | k | v` (4,096 each) plus the `f_a`/`f_b` decay-gate MLP (bottleneck 128), the `g_a`/`g_b` output-gate MLP, and `b_proj` beta; every stage rounds to BF16 at its consumer boundary |
| `kda_conv_prefill` / `kda_conv_recurrent` / `kda_conv_decode` | depthwise causal 4-tap convolutions over the 4,096-channel q, k and v tensors with the corrected SiLU, FP32 tap accumulation, BF16 state/output boundaries, and conv-state snapshot rows |
| `kda_chunk_core` | the chunked Kimi delta rule: chunk-local gate cumsum, the gated strictly-lower-triangular key-key matrix, the `(I + A)^-1` triangular solve in FP32, the WY representation, the inter-chunk state recurrence, and the intra- plus inter-chunk output — the GLM fused core at 32 heads |
| `recurrent_kda` / `decode_kda` | the per-request serial recurrence over the 16-token chunks and single decode tokens, bounded AIV workers, empty-slot metadata checks |
| `kda_output` | output L2-normalization over head rows, the z-gated RMSNorm (sigmoid gate from `g_b_proj`), and the W8A8 output projection 4,096 → 2,304 |
| `kda_restore_states` | seed / working / checkpoint state-row publication and restore for prefix hits and slot reset |
| `stack_conv_weight` | per-layer conv weight stacking for the backbone loops |
| goldens | `golden_kda_conv_*`, `golden_kda_projection`, `golden_kda_output`, `golden_decode_kda`, `golden_prefill_kda_fp32` / `_mixed_precision`, `kda_forward` / `synthetic_kda`, and the `run_*` bounded case entries under `--component` |

If the six-stage split of `models/qwen3_8_27b/`
(`chunk_cumsum`, `scaled_dot_kkt`, `solve_tril`, `wy_fast`, `chunk_h`,
`chunk_o_pipe`) is cheaper to adapt than GLM's fused core, lift those
operators instead — but keep one implementation, shared by standalone
validation and the composed layer.

### Full attention (`attention.py`)

New composition; the MLA projections port from
`models/glm5_3_flash/attention.py` with the kpool indexer dropped.

| Operator / function | What it computes |
| --- | --- |
| `qkv_proj` | W8A8 `q_proj` 2,304 → 6,144 and `kv_a_proj_with_mqa` 2,304 → 576 (512 latent + 64 unrotated rope channels) |
| `kv_a_norm` | RMSNorm over the 512-wide latent (`kv_a_layernorm`) |
| `kv_b_proj` | W8A8 latent widening 512 → 8,192, per head 128 + 128 |
| `prefill_kv_write` | paged latent or per-head K/V append for the prompt chunks, block-table updates, halo handling for chunk boundaries |
| `prefill_attention` | causal MLA scores and softmax over the paged history plus the current chunk, software-pipelined over query tiles; NoPE — no rotary stage |
| `decode_kv_append` | single-token latent or per-head append to the paged cache |
| `decode_attention` | SplitKV streaming decode attention over the block table, one query token per active request row |
| `o_proj` | W8A8 output projection 4,096 → 2,304, row-parallel with the TP all-reduce |
| goldens | per-operator Torch references and bounded case entries for prefill, decode and mixed ragged batches |

### Router (`gate.py`)

Lifted from `models/glm5_3_flash/gate.py`; `SCORE_PAD` stays 256 (256
experts fill it exactly) and the merge tree returns to the
`deepseek_v4_flash_mtp` depth. The router scores with `sigmoid`, adds the
correction bias for the top-8 choice only, gathers weights from the
unbiased scores, renormalizes and applies `routed_scaling_factor` 2.446.
`router_forward` is the reference; `golden_gate`, `compare_route_indices`
and `compare_route_weights` are the goldens. The router normalizes its
input in BF16 and computes logits and scores in FP32; do not change those
boundaries.

### Experts (`expert_routed.py`, `expert_shared.py`, `dense_mlp.py`, `moe.py`)

| Operator / function | What it computes |
| --- | --- |
| `expert_routed` | W8A8 expert slabs: paired INT8 w1/w3 projections around a resident L1 input tile, 128-column fragments, grouped w2 output tiles, partial-row maxima published for the per-token quantizer; plain SiLU, no clamp |
| `expert_shared` | the one shared expert per MoE layer (also 1,024 intermediate), added after the combine without routing or scaling; TP column/row-parallel like the dense MLP |
| `dense_mlp` | W8A8 SwiGLU for layer 0: column-parallel gate/up, row-parallel down, intermediate 9,216 |
| `moe_dispatch` / `moe_combine` | token ownership, owner-row padding to `ceil(capacity / (TP * 16)) * 16`, the `all_to_all` expert exchange and the TP token restoration |
| `prefill_ring_heap` / `prefill_layer_ring_heap` | ring-heap sizing for routed scratch, gate buffers, shared intermediates; 16 MiB reserve, power-of-two rounding, `PTO2_RING_HEAP` env budget |

Routed experts stay complete on their EP rank (full 1,024 intermediate);
the router, the shared expert and all replicated tensors stay whole.

### Shared operators

| Operator / function | What it computes |
| --- | --- |
| `rms_norm` / `rms_norm_gated` / `l2norm` | pre-norm over hidden 2,304, the sigmoid-gated variant for KDA output, L2 norms for KDA q/k; FP32 partial merges, BF16 boundaries |
| `fused_residual_norm` | residual add followed by the next layer's RMSNorm in one task set |
| `bf16_matmul` / `golden_bf16_linear` | BF16 GEMM tiles for the unquantized projections and their goldens |
| `accurate_sigmoid` / `accurate_silu` / `accurate_exp` / `accurate_rsqrt` / `accurate_divide` | FP32-accurate elementwise primitives shared by KDA, router and norms |
| `quantize_activation` | per-token INT8 activation quantization with per-channel weight scales, shared by every W8A8 projection |
| `decode_embedding` | NPU token-embedding gather over BF16 vocabulary shards (20,480 rows per rank at TP8), inactive-row zeroing |
| `lm_head` | final NPU RMSNorm, the separate vocabulary-sharded projection padded to a multiple of 64 rows, BF16 round then FP32 widen, host shard concatenation; `reference_lm_head_logits` for CPU validation |

### Composition (`layer.py`, `decode_layer.py`, `prefill_fwd.py`, `decode_fwd.py`)

- `config.py` resolves each layer's family — `AttentionKind.KDA` or
  `AttentionKind.MLA`, `MlpKind.DENSE` or `MlpKind.SPARSE` — through
  `layer_config(layer_id)`, plus `kda_layer_ids` / `full_attention_layer_ids`
  properties, and validates the schedule covers all 27 layers. It parses
  `--tp` / `--ep` and rejects uneven shards loudly.
- `layer.py` composes the shared chunk-capable layer for both phases:
  attention or KDA, router, MoE or dense FFN, residual adds, and the
  communication-epoch bounds. MoE transport selection at compile time.
- `decode_layer.py` composes decode over each rank's local token rows.
- `prefill_fwd.py:l3_prefill_fwd` and `decode_fwd.py:l3_decode_fwd` each
  submit one L3 orchestration for all 27 layers, final normalization and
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

- an **attention-history group** for the 7 MLA layers' paged K/V (block
  size fixed in Phase 1; the cache form — compressed 576-wide latent or
  expanded per-head 192/128 streams — is the attention port's decision);
- a **rolling KDA-state group** carrying each request's convolution state
  `[3, C]` per tensor and recurrent state `[32, 128, 128]`, with the GLM row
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
| KDA heads | 4 | 2 |
| KDA local channels per q/k/v tensor | 512 | 256 |
| MLA heads | 4 | 2 |
| MLA latent (576 wide) | replicated | replicated |
| Dense intermediate (column-parallel) | 1,152 | 576 |
| Shared-expert intermediate (column-parallel) | 128 | 64 |
| Routed experts per rank | 32 | 16 |
| Vocabulary shard rows | 20,480 | 10,240 |
| MoE padded owner rows at packed capacity 576 | 80 | 48 |

The per-rank resident weight plan, computed from the checkpoint index at
TP8/EP8: 5.89 B routed-expert parameters (32 experts × 26 layers), ~101 M
KDA, ~34 M MLA, ~23 M shared expert, ~8 M dense, ~94 M embedding + untied
head, ~15 M replicated router weights — roughly 6.2 B parameters, so
about 6.2 GB in W8A8 per rank. Re-measure on the staged W8A8 slabs before
multi-card bring-up and record the measured table here. KDA projection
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
  TopK ordering and correction-bias semantics (the bias affects the choice,
  not the gathered weights), `routed_scaling_factor` 2.446.
- W8A8: per-token INT8 activations, per-channel INT8 weights; every
  projection rounds to BF16 at its consumer boundary; quantized K tiles are
  multiples of 32 (hidden 2,304 and the 9,216/1,024 intermediates already
  are).
- Comparators: `rtol = atol = 0.02` for KDA and MoE components, the
  existing stricter norm/router gates elsewhere. Never relax a golden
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
