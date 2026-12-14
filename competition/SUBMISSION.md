# Submission

## Packed varlen offline GRPO step for Qwen3-4B: one FA3 call over the real tokens, per-batch checkpoint placement, multi-tensor AdamWBF16 on Hopper, fused q/k-norm+RoPE

**`2.5240x` (`+152.4%`)** geometric-mean throughput gain over the halo baseline — `7.18` → `18.1` samples/s/GPU on `1x NVIDIA H200` — on the `qwen3-4b-offline-grpo-1gpu` reference row, `3` repeats per side, `seed 42`, both points outside noise (HF job `halo-grpo-final-tip-ab`).

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): async-rl — the opt-hf track table's Async RL workload is `qwen3-4b-offline-grpo-1gpu`, the offline GRPO fallback it names when Halo does not serve the model on vLLM or SGLang
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: lovable, baseten, nebius
- Team lead: @vnicula
- Branch of the public fork that holds the final code: `work` on https://github.com/vnicula/halo
- Writeup: [https://halo-opt-hf-grpo-writeup.lovable.app/](https://halo-opt-hf-grpo-writeup.lovable.app/)

## What changed and why

`qwen3-4b-offline-grpo-1gpu` trains `Qwen/Qwen3-4B-Instruct-2507` full fine-tune, offline GRPO, `dapo` loss, 8 completion rows per step at 6,144 tokens, 100 steps. On stock Halo `1.3.0` its step spent time on three things it did not have to: padding it never needed to compute, recomputation the config asked for unconditionally, and per-tensor host cost in the optimizer. The row's own 100 batches (sampler replicated from `data_seed 42`, sha256-pinned) compute `2.29x` the tokens they really contain (`386,346` real against `882,904` padded), so the loss forward built a `[b, s]` plane it then masked out.

1. **One packed varlen call for the train-mode loss forward, with a scoped varlen-flash forcing on it.** `LogprobScoringMixin._packed_loss_logps` (`halo/trainers/grpo/logprob_scoring.py`) runs the trainer's training loss forward as one flattened backbone call over the batch's real tokens, and keeps stock Halo's padded path exactly wherever the pack cannot pay: a single row, a batch with no padding, a family whose attention reads a token's row position, or a malformed span table. Where the model level resolved a dense attention — Qwen3-4B resolves SDPA, which masks the whole packed call — `scoped_packed_flash_attention` (`halo/models/attention/scoped_flash.py`) forces an importable varlen flash build (FA3 on Hopper, FA4 on Blackwell) through the packed forward and through each checkpointed layer's recompute, and refuses any model a forced flash call cannot honour (attention dropout the kernels drop, logit softcaps, GptOss sinks, head dims above 256, remote-code windows, multimodal towers). `HALO_GRPO_PACK_FA4=off` is the master rollback.
2. **Per-batch checkpoint placement instead of unconditional recompute.** The row's config sets `gradient_checkpointing: true`, so every decoder layer recomputed every batch. `decide_placement` (`halo/trainers/grpo/offline/checkpoint_policy.py`) prices the batch's saved activations from the model config alone — a per-token worst case, no probe, no host read — multiplies by `HALO_GRPO_ACTIVATION_SAFETY` (`2.5`, calibrated from a measured `1.57x` under-estimate), compares that against the device's free memory, and when it fits runs the forward with the decoder layers' checkpointing flags off, restoring them after the call so nothing leaks past it. `HALO_GRPO_CHECKPOINT_POLICY=layer` is the rollback to today's behaviour.
3. **The fused `AdamWBF16` step launches its tensors together on Hopper too.** `_MULTI_TENSOR_LAUNCH_CAPABILITIES` (`halo/optimizers/adamw_bf16.py`) gains `(9, 0)` beside Blackwell's `(10, 0)` and `(10, 3)`, collapsing this row's 398 single-tensor Triton launches into 2-4 multi-tensor launches with the same per-element dataflow. At 6,144x8 those launches cost ~39 ms of host time per step against ~12 ms of device work — a queue stall, not a bandwidth bound.
4. **The packed forward is handed its varlen bounds instead of re-deriving them.** `packed_row_segment_kwargs` emits `cu_seq_lens_q/k` and `max_length_q/k` once per step, so transformers stops deriving them inside each of the 36 layers, where each derivation drained the device twice.
5. **One launch for Qwen3's q/k head-norm plus RoPE, and the SwiGLU combine on halo's GLU kernel.** `halo/kernels/qwen3_head_norm_rope.py` fuses each layer's two per-head RMSNorms, the rotate-half RoPE and the transpose into the attention's BHSD layout into one Triton launch per head tile: fp32 throughout, one bf16 rounding per store. Its backward is bitwise-equal at every measured width to the reference kernel it was probed against (credited below), and its forward differs from the liger chain it replaces on ~40% of q/k elements by one bf16 ulp — the incumbent's own eager-vs-liger class. `halo/models/families/qwen3.py` installs it over upstream's attention forward, accepting liger's `LigerRMSNorm` swap by name so it engages on the judged row, whose config runs `use_liger_kernel: true`, and routes the MLP's gate/up projections through the `GluCombine.silu` kernel halo already ships. `HALO_QWEN3_FUSED_QK_ROPE=off` is the rollback.

The same tree also carries our change in two further official categories: **data-processing** — batched raw-text tokenization, with rejection filtering folded into the same map and the intermediate mask omitted on a packed bake (`halo/data/`) — measured on `qwen3-4b-data-processing-cpu16` at `1.3769x` (baseline `3,841.9` → value `5,289.9` rows/s); and **tokenization**, the same change scored on `qwen3-4b-tokenization-cpu16` at `1.3559x` (baseline `3.539` → value `4.798` M text-tokens/s). Neither is the judged row.

## Result

I ran the full `qwen3-4b-offline-grpo-1gpu` row — both of its points, 100 steps each — on `1x NVIDIA H200` (`141 GB`) in one job, HF job `halo-grpo-final-tip-ab` (`6b1e571d83f78225c4a23fd5`), base and head interleaved, `3` repeats per side with one discarded warm-up launch per side per point, `seed 42`, against `base 2edfc96f20515d17341b90bbee25ac3186076df2` at head `169f33b2`. Kit verdict: **gain `2.5240` (geometric mean over `2` of `2` points, both outside noise), pass**. `finite_loss`, `batch_digests`, `step1_loss` and `loss_mean` passed on every repeat, and the optimizer stepped `398/398` parameters exactly as the first base repeat did.

- Geometric-mean rate over the row's points: `7.18` → `18.1` samples/s/GPU, `2.524x` (`+152.4%`).
- `seq 6k, batch 1`: `4.51` → `8.93` samples/s/GPU (`1.979x`), peak allocated `31.5 GiB` on both sides.
- `seq 6k, batch 8`: `11.4` → `36.8` samples/s/GPU (`3.219x`), peak allocated `31.6` → `45.9 GiB`: the placement trades the recompute for memory where the batch no longer fits with it.
- Batch digests are identical on both sides and the step-1 loss stays inside the kit's band, so the update is unchanged; the rate is the only thing that moved.

| Point | Base (`samples/s/GPU`) | Head (`samples/s/GPU`) | Speedup | Base GiB | Head GiB | Checks |
|---|---|---|---|---|---|---|
| `seq 6k, batch 1` | 4.51 | 8.93 | `1.979x` | 31.5 | 31.5 | all 4 ok |
| `seq 6k, batch 8` | 11.4 | 36.8 | `3.219x` | 31.6 | 45.9 | all 4 ok |

The row has these two points and no others, so nothing is left out. Our own step-level A/Bs behind that number, same host, 3 repeats per side: the pack alone `1.0575` (`1.1184x` at `6144x8`), the placement alone `1.3853` (`1.2328x` at `6144x8`, `1.5568x` at `6144x1`), the multi-tensor `AdamWBF16` launch `2.3747` and the varlen-bounds handoff `2.5495` at their own tips, and the fused q/k-norm+RoPE kernel `+1.96%` at `6144x1` against a `+-0.7%` band and a wash at `6144x8`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

Run that from the root of a checkout of **this branch**, inside the Halo image of the 1.3.0 release — `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, which `pip install whitehalo==1.3.0` and `whitehalo shell --scratch <dir>` give you — on one GPU of type `NVIDIA H200`. That is the image the judges rerun a submission whose `base_commit` is on Halo 1.3.0 in, and the one every H200 job of ours used; the two Blackwell corroboration runs below used the matching `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on an RTX PRO 6000. The checkout has to be the code under test, mounted at `/workspace` or on `PYTHONPATH`, and not the image's own Halo: every change here is in this tree's `halo/`, and the image ships an unmodified 1.3.0. About `3` minutes from an empty scratch root with the model and the row's data not yet on disk. It is this row's one-point instrument: the last line starts with `REFERENCE_RESULT`, and the `batch_digests_sha256` it prints is the same on `base_commit` and on this branch. The full judged measurement is the row's own A/B:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base 2edfc96f20515d17341b90bbee25ac3186076df2
python scripts/benchmarks/reference/compare.py report "$HALO_DATA_ROOT/results/qwen3-4b-offline-grpo-1gpu"
```

That is `12` measured launches plus `4` discarded warm-ups, `21` minutes on one H200. Rows are measured with the kit and nothing else: no config key is added, every optimisation is the shipped default of the branch, and the rollbacks above are spelled as `HALO_*` variables the base ignores.

## What it builds on

Nothing outside Halo 1.3.0 — `builds_on: []`. Everything here is Halo `1.3.0`'s own modules, `transformers`, and the Triton that ships in the Halo image; no upstream patch, fork or external package is required.

## Limits

- The pack refuses, and stock Halo's padded path runs unchanged, on: a single row per batch, a batch with no padding to remove, a family whose attention reads a token's row position, a host with no importable varlen flash build when the model resolved a dense attention, and any model a forced flash call cannot honour. `6k, batch 1` is a single row, so its `1.979x` comes from the checkpoint placement and the launch-side changes, not from the pack.
- The multi-tensor `AdamWBF16` launch is gated to Hopper `(9, 0)` and Blackwell `(10, 0)` / `(10, 3)`; every other architecture keeps the per-tensor launches, where the fused form is unmeasured.
- The checkpoint placement costs peak memory where it removes the recompute: `31.6` → `45.9 GiB` at `6k, batch 8`, unchanged at `6k, batch 1`. Where the `2.5x` estimate does not fit the free device memory the per-layer checkpointing stands, so a memory-tight host keeps today's profile and gains nothing from it.
- Measured on `Qwen/Qwen3-4B-Instruct-2507` at 6,144 tokens, batch 1 and 8, on one H200 only. Not tested: longer contexts, batch sizes above 8, other models, multi-GPU or sharded configurations (the pack, the placement and the launch fusion are model- and shard-agnostic by construction, but none of them is measured there), and online RL.
- Measured and reverted, kept out of the tree at zero cost to it, with the evidence in the writeup: a bf16 head route (`12.87` vs `12.78` samples/s/GPU, a wash), a `torch.compile` policy on the loss forward (`+112 ms/step` from 181 liger graph breaks), a scoped native body-RMSNorm swap (`0.991x` at `6144x8`, `0.990x` at `6144x1`, `+2.0 GiB` peak), and two head-scoring kernels that lost to the inherited chunked sweep on the judged host (`-2.1%` stock plane, `-2.4%` fused single-pass).

## Acknowledgment

- Rules read and accepted by: @vnicula, 2026-12-13
