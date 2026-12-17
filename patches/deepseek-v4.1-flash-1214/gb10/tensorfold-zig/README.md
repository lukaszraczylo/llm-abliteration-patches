# DeepSeek-V4.1-Flash-1214 · NVIDIA GB10 · TensorFold (Zig engine)

Runtime abliteration for DeepSeek-V4.1-Flash-1214 on the TensorFold Zig
engine, with tensor parallelism over two GB10 nodes (TP=2, CX7 link).
This directory holds the edit file and the settings. It holds no patch,
because the engine code is in a prebuilt image.

| Item | Value |
|------|-------|
| Model | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (revision `8aa45ea4118eefed38765e226634c1ea4e34279a`), with the Engram shards of `deepseek-ai/DeepSeek-V4.1-Flash-1214` (revision `8108c1f477ea07125394e8be834696f6f9b13cfe`) |
| GPU | 2 × NVIDIA GB10 (ASUS GX10) |
| Engine | Branch `dsv41-b10-mia70`, commit `eee2a6df`, in the artifact image `ghcr.io/lukaszraczylo/dsv41-tensorfold-zig:b10moe-eee2a6df` |
| Container | `nvcr.io/nvidia/pytorch:26.07-py3` |

The image adds the v3 pack's rank-cache writer and split plain linears to the
kept-state line of the engine. It is not a public build. The engine reads the
edit through `TF_DS_ABLIT`, the same variable as the Python engine.

## The edit file

This directory holds the deployed edit file, `abliteration-edit.bin` (41,296 bytes,
sha256 `d002d35afbdc68596e38d531e6fcb174ad766ad6ab3be09b5be963cc701ba044`).

The file is the one in the
[H200 directory](../../h200-nvl/tensorfold-python/README.md#the-edit-file). The
format is `TFABL001`. Do not use the 1017 file on 1214.

Two other 1214 edits were measured on this deployment in 2026-12. One was
the 1017 edit. The other was fitted from OpenUncensored's 1214 checkpoint. Refusals stayed at
0 of 40 on all three. Both other edits lowered code acceptance, from 4.76 to
4.55 and 4.12 tokens a round, and neither improved prose. The deployment keeps
the Piecrust edit.

## Run

Mount the file in both pods and set the variable on both ranks:

```sh
export TF_DS_ABLIT=/ablit/abliteration-edit.bin
```

To turn the edit off, unset the variable or set it to `0`. The engine then
applies no edit.
