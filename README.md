# LLM abliteration patches

Patches that add runtime abliteration to LLM inference engines. The engine
removes a refusal direction from the residual stream while it runs. You keep
the original model weights, and a small edit file (18-66 KB) holds the
change. You can turn the edit off, or change its strength, with an
environment variable.

The background and the method are in the article on ITNEXT:
<https://itnext.io/i-stopped-downloading-abliterated-models-i-use-a-42-kb-file-instead-83cfcbb99664>

## How it works

Abliteration edits a weight matrix `W` to `W' = W - s · Q Qᵀ W`. `Q` holds an
orthonormal basis of the refusal subspace, and `s` is a scale. The edit is
linear, so the engine can apply it to the output of the projection:

```text
y' = y - s · Q (Qᵀ y)
```

Each patch applies this to one or two projections in each layer, before the
residual add. The edit file holds `Q` and one scale for each layer and site.
The engine multiplies every scale by a value from an environment variable.

## Patches

The directory layout is `patches/<model>/<gpu>/<engine>/`. Each directory has
a `README.md` that tells you how to apply the patch and run the engine.

Three vLLM directories (Qwen3.8-27B, Qwen4-35B-A3B and GLM-5.3-Flash) hold
the same `vllm_ablit` plugin. Each directory has a full copy, so you can use
it alone.

| Model | GPU | Engine | Edit file | Status | Directory |
|-------|-----|--------|-----------|--------|-----------|
| Qwen3.8-27B (MLX 4-bit) | NVIDIA GB10 | TensorFold `v1.3.5` (Zig) | `TFQ27A01`, rank 2 | Parked (0 replicas) | [`patches/qwen3.8-27b/gb10/tensorfold`](patches/qwen3.8-27b/gb10/tensorfold/README.md) |
| Qwen3.8-27B (NVFP4) | NVIDIA A100 80GB PCIe | vLLM `v0.34.0` (plugin) | `TFQ27A01`, rank 2 | Parked (0 replicas) | [`patches/qwen3.8-27b/a100-80gb/vllm`](patches/qwen3.8-27b/a100-80gb/vllm/README.md) |
| Qwen4-35B-A3B (FP8) | NVIDIA A100 80GB PCIe | vLLM `qwen4` image (plugin) | `TFQ27AK1`, rank 8 | In service | [`patches/qwen4-35b-a3b/a100-80gb/vllm`](patches/qwen4-35b-a3b/a100-80gb/vllm/README.md) |
| GLM-5.3-Flash (W4A16) | 2 × NVIDIA H200 NVL | vLLM `v0.34.0` (plugin) | `TFQ27AK1`, rank 4 | In service | [`patches/glm-5.3-flash/h200-nvl/vllm`](patches/glm-5.3-flash/h200-nvl/vllm/README.md) |
| Inkling 2 Mini (NVFP4) | NVIDIA GB10 | TensorFold `46c6ee22` + Inkling 2 port (Zig) | `TFINK2A1`, rank 1-8 | In service | [`patches/inkling-2-mini/gb10/tensorfold`](patches/inkling-2-mini/gb10/tensorfold/README.md) |
| Muse Glimmer 1.5 30B (NVFP4) | NVIDIA GB10 | Flux Engine `f2d1eb43` + Muse Glimmer port series (Rust) | `abliteration_edit.safetensors`, rank 1 per site | Tested, not in service | [`patches/muse-glimmer-1.5-30b/gb10/flux-engine`](patches/muse-glimmer-1.5-30b/gb10/flux-engine) |
| MiniCPM5-2B (Q4_K_M GGUF) | NVIDIA GB10 | llama.cpp `server-cuda13` (edit baked into the GGUF) | `q.npy` and `scales.json`, rank 1 | In service | [`patches/minicpm5-2b/gb10/llama-cpp`](patches/minicpm5-2b/gb10/llama-cpp) |
| DeepSeek-V4.1-Flash-1214 (EXL3 2.9bpw) | 2 × NVIDIA H200 NVL (d1) | TensorFold Python fork `af26d42b` + v3 pack patch | `TFABL001`, rank 2 | In service | [`patches/deepseek-v4.1-flash-1214/h200-nvl/tensorfold-python`](patches/deepseek-v4.1-flash-1214/h200-nvl/tensorfold-python/README.md) |
| DeepSeek-V4.1-Flash-1214 (EXL3 v3 2.9bpw) | 2 × NVIDIA GB10 (home cluster) | TensorFold Zig `eee2a6df` (prebuilt image) | `TFABL001`, rank 2 | In service | [`patches/deepseek-v4.1-flash-1214/gb10/tensorfold-zig`](patches/deepseek-v4.1-flash-1214/gb10/tensorfold-zig/README.md) |
| DeepSeek-V4.1-Flash-1017 (EXL3 3.5bpw) | 2 × NVIDIA H200 NVL | TensorFold Python fork `af26d42b` | `TFABL001`, rank 2 | Replaced by 1214 on 2026-12-15 | [`patches/deepseek-v4.1-flash-1017/h200-nvl/tensorfold-python`](patches/deepseek-v4.1-flash-1017/h200-nvl/tensorfold-python/README.md) |
| DeepSeek-V4.1-Flash-1017 | 2 × NVIDIA H200 NVL | vLLM `v0.32.0` (start-time text patch) | `TFABL001`, rank 2 | Parked (0 replicas) | [`patches/deepseek-v4.1-flash-1017/h200-nvl/vllm`](patches/deepseek-v4.1-flash-1017/h200-nvl/vllm/README.md) |

"Status" is the deployment state in the manifests on 2026-12-17. A parked
deployment is kept in its manifests at 0 replicas.

Notes:

- The Inkling 2 Mini patches need the Inkling 2 port series of TensorFold. This repository does not include that series.
- The MiniCPM5-2B directory has no engine patch. llama.cpp has no runtime edit, so the directory holds the edit and a script that bakes it into a GGUF file. Serve the base GGUF to turn the edit off.
- The Muse Glimmer patch needs the Muse Glimmer port series of Flux Engine. Patches `0001` to `0003` apply to upstream, and `0004` needs the port. This repository does not include that series.
- One edit file format can serve more than one engine. A `TFQ27A01` file works in TensorFold and in the vLLM plugin. A `TFABL001` file works in the TensorFold Python engine, the TensorFold Zig engine and vLLM.
- The GB10 DeepSeek engine code is in a prebuilt image, so its directory holds the edit file and the settings, and no patch.
- The 1214 edit file is not the 1017 edit file. Both have the `TFABL001` shape, but the 1214 basis is fitted on the 1214 weights. Do not swap them.

## Edit files

Each patch directory holds the deployed edit file. The Muse Glimmer edit file is 6.98 MB, because it holds 104 vectors of 6656 values. Each engine README gives the binary
format, the size checks and the shape that the loader expects. All loaders
reject a file with a wrong size, magic or shape, a value that is not finite,
a negative scale, or a basis that is not orthonormal.

| Format | Model | Header | Body |
|--------|-------|--------|------|
| `TFQ27A01` | Qwen3.8-27B | magic, `hidden`, `layers` | `Q [hidden, 2]`, scales `[layers, 2]` in `[0, 1]` |
| `TFQ27AK1` | Qwen4-35B-A3B, GLM-5.3-Flash | magic, `hidden`, `layers`, `rank` | `Q [rank, hidden]` (rank 1-64), scales `[layers, 2]` in `[0, 1]` |
| `TFQ4AB02` | Any model of the vLLM plugin | magic, `hidden`, `layers` | `Q [layers, 2, hidden]`, scales `[layers, 2]` in `[0, 1]` |
| `TFINK2A1` | Inkling 2 Mini | magic, `hidden`, `layers`, `rank` | `Q [hidden, rank]`, scales `[layers]` |
| `TFABL001` | DeepSeek-V4.1-Flash (1017 and 1214) | magic, `hidden`, `rank` | `Q [5120, 2]`, scales `[40, 2]` |
| `abliteration_edit.safetensors` | Muse Glimmer 1.5 30B | `safetensors` header | `V.layers.<i>.<attn\|mlp>.V [6656, 1]` and `.s [1]` for 52 layers |

## Licence

The content of this repository is under the [MIT licence](LICENSE). The
patches change [TensorFold](https://github.com/ashhart/TensorFold) and
[vLLM](https://github.com/vllm-project/vllm). Both projects use the Apache
License 2.0. The patched engines stay under their own licences.
