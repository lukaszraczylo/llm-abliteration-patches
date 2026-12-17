# DeepSeek-V4.1-Flash-1214 · NVIDIA H200 NVL · TensorFold (Python engine)

Runtime abliteration for DeepSeek-V4.1-Flash-1214 on the TensorFold Python
engine, with tensor parallelism over two GPUs (TP=2). The engine removes a
rank-2 subspace from the outputs of `attn.wo_b` and `ffn.shared_experts.w2`
in each of the 40 main layers. The model weights stay unchanged.

| Item | Value |
|------|-------|
| Model | DeepSeek-V4.1-Flash-1214, EXL3 2.9bpw (`DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw`), with the 1214 Engram shards |
| GPU | 2 × NVIDIA H200 NVL, x86_64 |
| Engine | [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold) commit `af26d42b` (branch `deepseek-v41-tp2`) |
| Container | `nvcr.io/nvidia/pytorch:26.07-py3` |

This directory replaces the 1017 setup in
[`../../../deepseek-v4.1-flash-1017/h200-nvl/tensorfold-python`](../../../deepseek-v4.1-flash-1017/h200-nvl/tensorfold-python/README.md).
The engine commit and the abliteration patch are the same. The 1214 setup adds
a pack-layout patch and a new edit file.

## Patches

Apply the two patches in this order. Both apply cleanly to `af26d42b`.

| Patch | Change |
|-------|--------|
| `py-ablit.patch` | Adds `TF_DS_ABLIT`. The same file as the 1017 setup. Its file list and checks are in the [1017 README](../../../deepseek-v4.1-flash-1017/h200-nvl/tensorfold-python/README.md#patch). |
| `py-v3pack.patch` | Adds `dense.py`, a dense linear for tensors that the 1214 pack stores unquantised (`engram.wkv`, `attn.indexer.wk`). Changes `model.py` and `weights.py` to use it. Adds `tests/test_dsv41_dense_pack.py`. |

`py-v3pack.patch` is not part of the abliteration. The engine needs it to load
the 1214 pack. The patch does not touch `ablit.py`.

## Apply

```sh
P=/path/to/llm-abliteration-patches/patches/deepseek-v4.1-flash-1214/h200-nvl/tensorfold-python

curl -fsSL https://codeload.github.com/bertholomus/TensorFold/tar.gz/af26d42b | tar -xz
mv TensorFold-af26d42b* tensorfold-tp2

patch -p1 -d tensorfold-tp2 < "$P"/py-ablit.patch
patch -p1 -d tensorfold-tp2 < "$P"/py-v3pack.patch
```

The engine is Python with CUDA extensions that it compiles at the first
start. Put `tensorfold-tp2/src` on `PYTHONPATH`.

## The edit file

This directory holds the deployed edit file, `abliteration-edit.bin` (41,296 bytes,
sha256 `d002d35afbdc68596e38d531e6fcb174ad766ad6ab3be09b5be963cc701ba044`).

Its format is `TFABL001`, the same as the 1017 edit file. See the
[format table](../../../deepseek-v4.1-flash-1017/h200-nvl/tensorfold-python/README.md#the-edit-file).
The header reads `hidden` 5120 and `rank` 2. The two basis columns have norm 1
and a dot product of about 4e-10. The 80 scales lie between 0 and 1.93.

The 1214 edit is not the 1017 edit. Its basis `Q` is fitted from
`Piecrust/DeepSeek-V4.1-Flash-1214-Abliterated` against the base release. It
is one shared subspace over all 40 layers. The per-layer scales match the 1017
edit within 0.001. Do not use the 1017 file on 1214.

The same file runs in the TensorFold Zig engine on GB10. See
[`../../gb10/tensorfold-zig`](../../gb10/tensorfold-zig/README.md).

## Run

```sh
export PYTHONPATH=tensorfold-tp2/src
export TF_DS_ABLIT=/ablit/abliteration-edit.bin
python3 -m tensorfold serve /models/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw --tp 2 --master 127.0.0.1
```

| Variable | Values |
|----------|--------|
| `TF_DS_ABLIT` | Path of the edit file. Unset, empty or `0` turns the edit off (default). |
| `TF_DS_ABLIT_SCALE` | Multiplier for every scale. Finite, above 0 and at most 16. Unset or empty gives 1. |

The engine stops at start with an `AblitError` if the file is bad, the run is
not TP=2, or the two ranks hold different edits.

The 1214 pack ships DeepSeek's 1214 chat template. It rejects the image
placeholder that the engine writes into message text, so every image request
fails with a 400 error. The deployment copies Mia's chat template next to the
weights instead, and stops if its sha256 does not start with
`7d1356675e429ec4`. The Hub repository of that template is gone, and this
repository does not hold it.

## Check that it works

- With `TF_DS_ABLIT` unset, the engine adds no operation and the captured
  graphs do not change.
- Send prompts that the base model refuses. Compare the replies with the edit
  on and off. The GB10 deployment of the same edit refused 0 of 40 test prompts.
- Run `pytest tests/test_dsv41_ablit.py tests/test_dsv41_dense_pack.py` in the
  patched tree.
