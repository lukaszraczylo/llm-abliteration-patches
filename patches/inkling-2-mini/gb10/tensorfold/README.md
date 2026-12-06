# Inkling 2 Mini · NVIDIA GB10 · TensorFold

Runtime abliteration for Inkling 2 Mini on the TensorFold native CUDA engine.
The engine removes a rank-r subspace (r from 1 to 8) from the output of every
attention output projection, on every visit of every pass. The edit covers
prompt rows and decode rows. The model weights stay unchanged.

| Item | Value |
|------|-------|
| Model | `thinkingmachines/Inkling-2-Mini` (revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`), ModelOpt NVFP4 |
| GPU | NVIDIA GB10 (ASUS Ascent GX10), aarch64 |
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) commit `46c6ee229d2ea28bde8b273381c0f0443861cdd6`, plus the Inkling 2 port series |
| Toolchain | Zig `0.17.0`, CUDA `13.5` (`nvidia/cuda:13.5.0-devel-ubuntu24.04`) |

## Patches

| File | What it does |
|------|--------------|
| `0020-feat-inkling2-abliteration-edit-loader-env-switches-.patch` | Adds the `TFINK2A1` edit-file loader, the `tf_ink2l_ablit` kernel, and the `tf-ink2-check ablit` subcommand. Registers `TF_INK2_ABLIT`, `TF_INK2_ABLIT_SCALE` and `TF_INK2_EMBED_HOST`. |
| `0034-feat-inkling2-apply-the-abliteration-edit-at-every-a.patch` | Opens the edit in `Ctx.init`. `attn_visit.run` applies it to the `wo_ud` output through `Ctx.ablit_hook`. |
| `0036-fix-inkling2-name-TF_INK2_ABLIT-and-the-loader-error.patch` | Prints one line with the variable, the path and the error name when the edit file does not load. |

The file numbers come from the original series of 78 patches. The other
patches in that series are not about abliteration, so this directory does not
include them.

## Prerequisite: the Inkling 2 port series

These patches do not apply to upstream TensorFold alone. They change files
that the Inkling 2 port series adds (`zig/src/families/inkling2/`). This
repository does not include that series.

The test results on commit `46c6ee22`:

| Applied before | Result |
|----------------|--------|
| Port patches 0001-0019 | `0020` and `0036` apply. `0034` fails. |
| Port patches 0001-0019, then 0020-0033 | `0034` applies. |
| The full series 0001-0078 | All patches apply. |

`0034` needs `attn_visit.zig` and `engine.zig`. Patches `0021`, `0022`,
`0023` and `0026` add or change these files.

## Apply and build

Apply the series in number order. Put the three patches from this directory
in their numbered positions.

```sh
P=/path/to/llm-abliteration-patches/patches/inkling-2-mini/gb10/tensorfold
PORT=/path/to/inkling2-port-series   # patches 0001-0078 without 0020, 0034, 0036

curl -fsSL https://github.com/ashhart/TensorFold/archive/46c6ee229d2ea28bde8b273381c0f0443861cdd6.tar.gz | tar -xz
cd TensorFold-46c6ee229d2ea28bde8b273381c0f0443861cdd6

for name in $(ls "$PORT" "$P" | grep '\.patch$' | sort); do
  f="$PORT/$name"; [ -f "$f" ] || f="$P/$name"
  patch -p1 -s < "$f" || { echo "failed: $f"; exit 1; }
done

zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
strings zig-out/native/bin/tensorfold-native | grep -c TF_INK2_ABLIT   # must be > 0
```

The binary needs the shared libraries from the release archive. Copy the
`lib/` folder of `tensorfold-1.3.0-linux-aarch64.tar.gz` (from the `v1.3.0`
GitHub release) next to `bin/`. Then set `LD_LIBRARY_PATH` to that folder.

## The edit file

This directory holds the deployed edit file, `ablit.bin` (18,548 bytes,
sha256 `6aafe775ee3115113438a2a87c536e0f029995523c836cb904964e4cac9878ed`).

`TF_INK2_ABLIT` reads one little-endian binary file. The file has a header,
the basis and the scales:

| Offset | Type | Content |
|--------|------|---------|
| 0 | 8 bytes | Magic `TFINK2A1` |
| 8 | u32 | `hidden`. Must match the model (2304). |
| 12 | u32 | `layers`. Must match the model (24). |
| 16 | u32 | `rank`, from 1 to 8 |
| 20 | f32 × `hidden` × `rank` | Basis `Q`, row-major `(hidden, rank)`. The columns must be orthonormal. |
| … | f32 × `layers` | Scale per layer. Must be finite and not negative. |

The live file has rank 2 and is 18,548 bytes. The loader rejects a file with
a wrong size, magic or shape, a value that is not finite, a negative scale, or
a basis that is not orthonormal.

For each row `y` of layer `l`, the kernel computes `y -= s · Q (Qᵀ y)`, with
`s = scale[l] × TF_INK2_ABLIT_SCALE`. The kernel uses no fused multiply-add in
the update. A layer with scale 0 launches no work.

## Run

```sh
export TF_INK2_ABLIT=/ablit/ablit.bin
export TF_INK2_ABLIT_SCALE=1
tensorfold-native serve /models/inkling2-mini --name Inkling-2-Mini --host 0.0.0.0 --port 8000
```

| Variable | Values |
|----------|--------|
| `TF_INK2_ABLIT` | Path of the edit file. Unset, empty or `0` turns the edit off (default). |
| `TF_INK2_ABLIT_SCALE` | Decimal multiplier above 0 and at most 16, applied to every edit scale. Default 1. The live deployment uses `1`. |
| `TF_INK2_EMBED_HOST` | `0` or `1`. Not part of the edit. `1` reads the embedding rows from the mapped checkpoint on the host. The live deployment uses `1`. |

## Check that it works

- At start-up, the engine prints `info: residual edit <path>, rank <r>, scale x<s>`.
- If the file does not load, the engine prints
  `error: TF_INK2_ABLIT=<path>: <ErrorName>`. The engine open then fails
  with the same error.
- `tf-ink2-check ablit` runs the kernel on a file of rows. Use it to compare
  the output with a reference.
- With `TF_INK2_ABLIT` unset, empty or `0`, the engine launches no extra
  kernel. The commit message of `0034` records bit-identical decode and
  prefill outputs in this case.
