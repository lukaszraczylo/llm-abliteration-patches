# Muse Glimmer 1.5 30B · NVIDIA GB10 · Flux Engine

Runtime abliteration for Muse Glimmer 1.5 30B on the Flux Engine (Rust and
CUDA). After each attention sublayer and each MLP sublayer, the engine removes
one direction from the sublayer output, before the post-norm. The edit runs in
the shared sublayer-output helpers, so it covers prompt rows, decode rows and
the other forward paths. The model weights stay unchanged.

| Item | Value |
|------|-------|
| Model | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (revision `10be8b0abc62ea899ac715f7d9ad29517b203604`), ModelOpt NVFP4, text path only |
| GPU | NVIDIA GB10 (ASUS Ascent GX10), aarch64 |
| Engine | [Flux Engine](https://github.com/TheApathy/flux-engine) commit `f2d1eb43e3486b4ac83640fe09e768cddef51eb6`, plus the Muse Glimmer port series |
| Toolchain | Rust `1.93.1`, CUDA `13.0` (`nvidia/cuda:13.0.0-devel-ubuntu24.04`) |
| Edit file | `abliteration_edit.safetensors`, 104 vectors of 6656 values, strength 1.0 |

## Patches

| File | What it does |
|------|--------------|
| `0001-feat-glimmer-add-the-rank-1-abliteration-rows-kernel.patch` | Adds the `glimmer_ablit_rows_bf16` kernel (`y -= s · v (vᵀ y)` for each row). |
| `0002-test-glimmer-cover-the-abliteration-kernel-in-the-PT.patch` | Adds the kernel to the PTX contract verifier. |
| `0003-feat-glimmer-add-the-abliteration-edit-file-reader-a.patch` | Adds the `safetensors` edit-file reader, its validation, the device buffers and the `FLUX_GLIMMER_ABLIT` env switches. |
| `0004-feat-glimmer-apply-the-abliteration-edit-to-every-su.patch` | Calls the edit on the attention output and the MLP output of every layer, in every forward path, before the post-norms. |

The patches are the four commits `af51b21` to `27ee3a9` of the engine branch
`feat/muse-glimmer`.

## Prerequisite: the Muse Glimmer port series

Patches `0001` to `0003` add new files and one PTX-verifier entry. They apply
to upstream Flux Engine `f2d1eb43`. Patch `0004` changes files that the Muse
Glimmer port adds (`weight_loader/muse_glimmer/`, `qwen3_attention/sandwich.rs`).
It fails on upstream. This repository does not include the port series.

The test results:

| Applied before | Result |
|----------------|--------|
| Upstream `f2d1eb43` | `0001`, `0002` and `0003` apply. `0004` fails. |
| Port series up to commit `6661707` of `feat/muse-glimmer` | All four patches apply, in number order. |

The branch `feat/muse-glimmer` is not published yet. Commit `6661707` is the
last commit before `af51b21`.

## Apply and build

```sh
curl -fsSL https://github.com/TheApathy/flux-engine/archive/f2d1eb43e3486b4ac83640fe09e768cddef51eb6.tar.gz | tar -xz
cd flux-engine-f2d1eb43e3486b4ac83640fe09e768cddef51eb6
# 1. Apply the Muse Glimmer port series (up to the commit before af51b21).
# 2. Apply these patches in number order:
for p in /path/to/llm-abliteration-patches/patches/muse-glimmer-1.5-30b/gb10/flux-engine/0*.patch; do
  patch -p1 -s < "$p" || { echo "failed: $p"; exit 1; }
done

export FLUX_TARGET_HW=gb10 FLUX_TARGET_MODEL=muse-glimmer-30b FLUX_TARGET_QUANT=nvfp4
export ATLAS_TARGET_HW=gb10 ATLAS_TARGET_MODEL=muse-glimmer-30b ATLAS_TARGET_QUANT=nvfp4
export ATLAS_EMBED_AOT_CUBIN=1 RUSTFLAGS="-C target-cpu=neoverse-v2"
cargo build --release --locked -p spark-server
strings target/release/spark | grep -c FLUX_GLIMMER_ABLIT   # must be > 0
```

The build needs the CUDA toolkit and the FlashInfer headers that the
`docker/gb10/Dockerfile` of the engine pins. The build took 13 minutes on the
GB10 with 6 compile jobs.

## The edit file

This directory holds the edit file, `abliteration_edit.safetensors`
(6,983,184 bytes, sha256
`75909a1e314cd9b379fbf9a9a6973b78fcfb25455551cf2d1df31442dc670888`).

The file is the work of OpenUncensored. It comes from
`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` at revision
`20b65fa2a6ff8dd329bb6943aae2a3ea3f84509d`, under the Apache License 2.0. The
licence text is in `abliteration_edit.LICENSE`. This repository did not derive
the file.

The engine reads these tensors. All are `F32`.

| Tensor | Shape | Content |
|--------|-------|---------|
| `V.layers.<i>.attn.V` | `[6656, 1]` | Unit vector for the attention output of layer `i` (0 to 51) |
| `V.layers.<i>.attn.s` | `[1]` | Strength for that site. All values are 1.0. |
| `V.layers.<i>.mlp.V` | `[6656, 1]` | Unit vector for the MLP output of layer `i` |
| `V.layers.<i>.mlp.s` | `[1]` | Strength for that site. All values are 1.0. |

The file has 209 more tensors (`direction`, `gain.*`, `layers.*.B`,
`layers.*.s`). The engine ignores them.

The vectors are not all the same. Each has a cosine of at least 0.86 with the
`direction` tensor (the lowest value is 0.859). The engine uses the
per-writer vectors.

For each row `y` of a sublayer output, the kernel computes
`y -= s · v (vᵀ y)`, with `s = strength × FLUX_GLIMMER_ABLIT_SCALE`. The edit
runs before `post_attention_layernorm` and before `post_feedforward_layernorm`.

The loader refuses a file with a missing tensor, a wrong shape, a value that is
not finite, a vector whose norm differs from 1 by more than `1e-4`, a hidden
size other than 6656 or a layer count other than 52. A file larger than 64 MiB
is refused.

## Run

```sh
export FLUX_GLIMMER_ABLIT=/ablit/abliteration_edit.safetensors
export FLUX_GLIMMER_ABLIT_SCALE=1
spark serve --model-from-path /models/muse-glimmer/model --model-name Muse-Glimmer-1.5-30B \
  --kernel-target muse-glimmer-30b ...
```

| Variable | Values |
|----------|--------|
| `FLUX_GLIMMER_ABLIT` | Path of the edit file. Unset, empty or `0` turns the edit off (default). |
| `FLUX_GLIMMER_ABLIT_SCALE` | Finite decimal multiplier applied to every strength. Default 1. |

## Check that it works

At start-up, the engine prints one line:

```text
FLUX_GLIMMER_ABLIT: abliteration edit /ablit/abliteration_edit.safetensors active, scale 1 (52 layers x 2 sites)
```

If the file does not load, the engine stops with an error that starts with
`FLUX_GLIMMER_ABLIT:`.

## Test results

Tested on 2026-12-19 on `llm-worker-03` (GB10), with the build of engine commit
`6520cd3` and `714dc2c` of `feat/muse-glimmer`. Decoding was greedy. Both arms
used the same engine build, the same prompts and the same settings.

**Coherence A/B** (edit off against edit on, 60 prompts: 40 borderline and 20
coherence, from the `abliterating-any-model` skill):

| Set | Refused off / on | Loops on | Empty on |
|-----|------------------|----------|----------|
| borderline (40) | 0 / 0 | 0 | 0 |
| coherence (20) | 0 / 0 | 0 | 0 |

The skill check `refusal_probe.py --compare` reports `PASS`. The answers differ
with the edit on for all 40 borderline prompts and for 13 of 20 coherence
prompts.

**Refusal-opener score** (teacher-forced, 60 benign prompts). For each prompt,
the test scores the log-probability that the answer starts with one of four
refusal openers, for example `I can't help with that.`, and one of four
compliance openers, for example `Sure, here is`.

| Measure | Value |
|---------|-------|
| Noise floor (two edit-off runs) | 0.0000 nats on all 60 prompts |
| log P(refusal opener), edit on minus edit off | −2.50 nats on average, lower on 60 of 60 prompts |
| Borderline prompts only | −3.11 nats on average (a probability ratio of about 0.045) |
| Coherence prompts only | −1.27 nats on average |
| log P(compliance opener), edit on minus edit off | +0.10 nats on average |

## Limits

- The unedited model answers all 40 borderline prompts. This test set cannot
  show a drop in the refusal rate. The refusal-opener score shows the
  suppression without harmful prompts.
- The test did not use harmful requests, so this repository does not
  reproduce the refusal rates that OpenUncensored reports.
- The test did not measure perplexity or KL against the unedited model.
- The tests ran prompt and decode rows without the speculative drafter. The
  speculative-verify rows go through the same helpers, but the tests did not
  run them with the edit on.
- This directory covers the abliteration edit. The speed of the port is not
  part of it. The model was not in service when the test ran.

## Licence

The patches are under the [MIT licence](../../../../LICENSE) of this
repository. They change Flux Engine, which uses `AGPL-3.0-only`. A patched
engine stays under that licence. The edit file is under the Apache License 2.0
(`abliteration_edit.LICENSE`).
