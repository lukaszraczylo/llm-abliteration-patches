# DeepSeek-V4.1-Flash-1017 · NVIDIA H200 NVL · TensorFold (Python engine)

> d1 serves DeepSeek-V4.1-Flash-1214 since 2026-12-15. For the current setup, use
> [`deepseek-v4.1-flash-1214/h200-nvl/tensorfold-python`](../../../deepseek-v4.1-flash-1214/h200-nvl/tensorfold-python/README.md).
> This directory stays for the 1017 model. Do not use its edit file on 1214.

Runtime abliteration for DeepSeek-V4.1-Flash-1017 on the TensorFold Python
engine, with tensor parallelism over two GPUs (TP=2). The engine removes a
rank-2 subspace from the outputs of `attn.wo_b` and `ffn.shared_experts.w2`
in each of the 40 main layers. The model weights stay unchanged.

| Item | Value |
|------|-------|
| Model | `LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw` (revision `e55cd9e0b923e8a0c7895afb379d4d28fa503bbd`), with the Engram shards of `deepseek-ai/DeepSeek-V4.1-Flash-1017` (revision `1bae0e1088993b9b82de08f59de5be5a34e42170`) |
| GPU | 2 × NVIDIA H200 NVL, x86_64 |
| Engine | [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold) commit `af26d42b` (branch `deepseek-v41-tp2`) |
| Container | `nvcr.io/nvidia/pytorch:26.07-py3` |

## Patch

`py-ablit.patch` is a plain diff with no commit message. It changes these
files:

| File | Change |
|------|--------|
| `src/tensorfold/families/deepseek_v41/cuda/ablit.py` | New. Loads and checks the edit file, and applies the projection. |
| `src/tensorfold/families/deepseek_v41/cuda/model.py` | Loads the edit at start. Applies it to the `wo_b` partial and to the shared-expert partial of each rank. Checks that all ranks hold the same edit. |
| `src/tensorfold/cuda/exl3/experts.py` | Adds `keep_y` and `shexp_out` to `routed()`, so the caller can read the shared-expert output alone. |
| `src/tensorfold/families/deepseek_v41/cuda/graph.py`, `rounds.py` | Apply the edit to the `wo_b` output in `StaticDecoder` and `RoundDecoder`. |
| `tests/test_dsv41_ablit.py` | New. Tests for the loader and the projection. |
| `tools/dsv41/REPORT.md` | Documents `TF_DS_ABLIT` and `TF_DS_ABLIT_SCALE`. |

The patch applies cleanly to commit `af26d42b`.

## Apply

```sh
P=/path/to/llm-abliteration-patches/patches/deepseek-v4.1-flash-1017/h200-nvl/tensorfold-python

curl -fsSL https://codeload.github.com/bertholomus/TensorFold/tar.gz/af26d42b | tar -xz
mv TensorFold-af26d42b* tensorfold-tp2

patch -p1 -d tensorfold-tp2 < "$P"/py-ablit.patch
```

The engine is Python with CUDA extensions that it compiles at the first
start. No separate build step is necessary. Put `tensorfold-tp2/src` on
`PYTHONPATH`.

## The edit file

This directory holds the deployed edit file, `abliteration-edit.bin` (41,296 bytes,
sha256 `de9da097af31853d1f39c9d131528ecf330751fcec55b7e6a307d560b7a115ed`).

`TF_DS_ABLIT` reads one little-endian binary file. The file has a header,
the basis and the scales:

| Offset | Type | Content |
|--------|------|---------|
| 0 | 8 bytes | Magic `TFABL001` |
| 8 | u32 | `hidden`. Must be 5120. |
| 12 | u32 | `rank`. Must be 2. |
| 16 | f32 × 5120 × 2 | Basis `Q`, row-major `(hidden, rank)`. The columns must be orthonormal (tolerance 1e-4). |
| 40,976 | f32 × 40 × 2 | Scale per main layer. Column 0 is `attn.wo_b`, column 1 is `shared_experts.w2`. Must be finite and not negative. |

The file is 41,296 bytes. It is the same format as the edit file of the
TensorFold Zig engine (`families/dsv41/abliterate.zig`). The same file also
works with the vLLM port in [`../vllm/`](../vllm/README.md).

The projection is `y -= s · Q (Qᵀ y)`, with
`s = scale[layer][site] × TF_DS_ABLIT_SCALE`. The projection is linear, so
each rank applies it to its own fp32 partial before the gather adds the
partials. MTP layers and sites with scale 0 get no work.

## Run

Set the same values on both ranks.

```sh
export PYTHONPATH=tensorfold-tp2/src
export TF_DS_ABLIT=/ablit/abliteration-edit.bin
python3 -m tensorfold serve /models/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw --tp 2 --master 127.0.0.1
```

| Variable | Values |
|----------|--------|
| `TF_DS_ABLIT` | Path of the edit file. Unset, empty or `0` turns the edit off (default). |
| `TF_DS_ABLIT_SCALE` | Multiplier for every scale. Finite, above 0 and at most 16. Unset or empty gives 1. |

The edit needs a TP=2 run. At start, the engine stops with an `AblitError`
for any of these conditions:

- The file is bad: wrong size, magic or shape, a value that is not finite, a negative scale, or a `Q` that is not orthonormal
- The run is not TP=2
- The ranks hold different edits (checked with a blake2b-128 fingerprint)

## Check that it works

- With `TF_DS_ABLIT` unset, the engine adds no operation and the captured
  graphs do not change.
- Send a prompt that the base model refuses. Compare the replies with the
  edit on and off.
- Run `pytest tests/test_dsv41_ablit.py` in the patched tree.
