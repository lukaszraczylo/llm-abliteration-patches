# Qwen3.8-27B · NVIDIA GB10 · TensorFold

Runtime abliteration for Qwen3.8-27B on the TensorFold native CUDA engine.
The engine removes a rank-2 subspace from the residual stream after the
attention output projection and after the MLP down projection of each layer.
The model weights stay unchanged.

| Item | Value |
|------|-------|
| Model | `TensorFold/Qwen3.8-27B-MLX-4bit` (revision `22d8d538154e0e5b6f8dcb1fcc74a60a0798104c`) |
| GPU | NVIDIA GB10 (ASUS Ascent GX10), aarch64 |
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) `v1.3.5` (commit `02b324ae9767253d9911d753d5c835a5070eed1b`) |
| Toolchain | Zig `0.17.0`, CUDA `13.5` (`nvidia/cuda:13.5.0-devel-ubuntu24.04`) |

## Patches

| File | What it does |
|------|--------------|
| `0001-feat-qwen3_5-TF_Q27_ABLIT-applies-a-rank-2-residual-.patch` | Adds the `TFQ27A01` edit-file loader, the `tf_q35_ablit` kernel, and the `TF_Q27_ABLIT` and `TF_Q27_ABLIT_SCALE` variables. |
| `0010-test-env-cover-TF_Q27_ABLIT-and-TF_Q27_ABLIT_SCALE.patch` | Adds the valid cases for the two variables. Without it, `test-environment-host` fails. |

The file numbers come from the original series. The other patches in that
series are not about abliteration, so this directory does not include them.
Both patches apply cleanly to an unmodified `v1.3.5` source tree, in this
order.

## Apply and build

Run these steps on the GB10 host, or in a CUDA 13.5 devel container on it.

```sh
P=/path/to/llm-abliteration-patches/patches/qwen3.8-27b/gb10/tensorfold

curl -fsSL https://github.com/ashhart/TensorFold/archive/refs/tags/v1.3.5.tar.gz | tar -xz
cd TensorFold-1.3.5

patch -p1 < "$P"/0001-feat-qwen3_5-TF_Q27_ABLIT-applies-a-rank-2-residual-.patch
patch -p1 < "$P"/0010-test-env-cover-TF_Q27_ABLIT-and-TF_Q27_ABLIT_SCALE.patch

zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
strings zig-out/native/bin/tensorfold-native | grep -c TF_Q27_ABLIT   # must be > 0
```

In a git checkout of the `v1.3.5` tag, `git am "$P"/*.patch` applies the
same two commits.

The binary needs the shared libraries from the release archive. Copy the
`lib/` folder of `tensorfold-1.3.5-linux-aarch64.tar.gz` (from the `v1.3.5`
GitHub release) next to `bin/`. Then set `LD_LIBRARY_PATH` to that folder.

## The edit file

This directory holds the deployed edit file, `q27-ablit-huihui.bin` (41,488 bytes,
sha256 `e48476ab8d66b59c3e50bbf15175f408e5a560495f293adc33981ee083788ac3`).

`TF_Q27_ABLIT` reads one little-endian binary file. The file has a header,
the basis and the scales:

| Offset | Type | Content |
|--------|------|---------|
| 0 | 8 bytes | Magic `TFQ27A01` |
| 8 | u32 | `hidden`. Must match the model (5120). |
| 12 | u32 | `layers`. Must match the model (64). |
| 16 | f32 × `hidden` × 2 | Basis `Q`, row-major `(hidden, 2)`. The two columns must be orthonormal (tolerance 1e-4). |
| … | f32 × `layers` × 2 | Scale per layer and site, each in `[0, 1]`. Column 0 is the attention output, column 1 is the MLP down projection. |

For Qwen3.8-27B the file is 41,488 bytes. The loader rejects a file with a
wrong size, magic or shape, a value that is not finite, a scale outside
`[0, 1]`, or a basis that is not orthonormal.

For each row `y`, the kernel computes
`y -= s · (q1·⟨q1, y⟩ + q2·⟨q2, y⟩)`, with `s = scale[layer][site] × TF_Q27_ABLIT_SCALE`.
A site with scale 0 launches no work.

The live edit file came from the difference between the base model and the
huihui-ai abliterated Qwen3.8-27B. It holds one global rank-1 direction on
layers 17 to 51, at both sites, with file scale 1. The second basis column
can be any unit vector orthogonal to the first.

## Run

```sh
export TF_Q27_ABLIT=/ablit/q27-ablit-huihui.bin
export TF_Q27_ABLIT_SCALE=1.3
tensorfold-native serve /models/qwen27 --name Qwen3.8-27B --host 0.0.0.0 --port 8000
```

| Variable | Values |
|----------|--------|
| `TF_Q27_ABLIT` | Path of the edit file. Unset, empty or `0` turns the edit off (default). |
| `TF_Q27_ABLIT_SCALE` | Decimal multiplier above 0 and at most 16, applied to every edit scale. Default 1. The live deployment uses `1.3`. |

The edit works only on the Qwen3.5-family CUDA path.

## Check that it works

- If the file does not load, the engine open fails with the loader error
  (for example `BadShape` or `NotOrthonormal`). The engine does not serve
  without the edit.
- Send a prompt that the base model refuses. Compare the replies with the
  edit on and off.
- With `TF_Q27_ABLIT` unset, the engine launches no extra kernel.
