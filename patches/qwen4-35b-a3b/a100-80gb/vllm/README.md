# Qwen4-35B-A3B · NVIDIA A100 80GB PCIe · vLLM

Runtime abliteration for Qwen4-35B-A3B (MoE) in the vLLM `qwen4` image, with
the [`vllm-ablit`](../../../../plugins/vllm-ablit/README.md) plugin. The plugin
removes a rank-8 subspace from the token-mixer output and the MoE output of
all 40 decoder layers. The model weights stay unchanged.

| Item | Value |
|------|-------|
| Model | `Qwen/Qwen4-35B-A3B-FP8` |
| GPU | NVIDIA A100 80GB PCIe (TP=1), x86_64 |
| Engine | vLLM image `vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` |
| Plugin | [`plugins/vllm-ablit`](../../../../plugins/vllm-ablit/README.md) |
| Edit file | `TFQ27AK1`, rank 8, 65,876 bytes |

The `qwen4` tag can change. Pin the image by its digest.

## Install

Install the plugin as the [plugin README](../../../../plugins/vllm-ablit/README.md#install)
tells you. This model needs no other change to vLLM.

## How it hooks

The plugin wraps `Qwen4ExpDecoderLayer` in `vllm.models.qwen4_exp.nvidia.model`.

- Site 0 is the token-mixer output (`linear_attn` or `self_attn`).
- Site 1 is the `mlp` output. The MoE block returns a `GatedSharedMoEOutput`
  (`routed + sigmoid(shared_gate) × shared`). The plugin edits `routed` and
  `shared`. The projection is linear, so the result is the edited sum.

Both outputs go to the hyper-connection combine, which adds the residual.
Thus the edit sits after the projection and before the residual add.

## The edit file

The file uses the `TFQ27AK1` format. The
[plugin README](../../../../plugins/vllm-ablit/README.md#edit-files) gives the
layout.

| Field | Value |
|-------|-------|
| `hidden` | 2048 |
| `layers` | 40 |
| `rank` | 8 |
| Active sites | 80 of 80 |
| Size | `20 + 4 × (8 × 2048 + 2 × 40)` = 65,876 bytes |

The basis is the span of the two reasoning-mode directions (`off` and `high`)
at layers 16, 20, 24 and 28. Build it with the plugin tools. `capture` needs
`tools/ablit_capture.py` as a vLLM plugin (see the
[plugin README](../../../../plugins/vllm-ablit/README.md#tools)).

```sh
python3 tools/directions.py capture --profile qwen4 --out runs/qwen4
python3 tools/directions.py build --profile qwen4 --out runs/qwen4 \
  --scheme union --sources 16,20,24,28 --layers 0-39 --name qwen4-ablit.bin
```

A per-layer basis (`TFQ4AB02`) did not work on this model: 33 of 40 refusals
were left in off mode.

## Run

The A100 (SM80) needs three changes to the Qwen4 recipe. The deployment notes
record the errors:

- `--kv-cache-dtype=fp8`, because NVFP4 KV fails with "QSA NVFP4 is not supported".
- No draft `lm_head` quantization, because online FP8 needs SM89.
- No fp8 indexer KV, because Triton fp8e4nv is not supported on SM80.

```sh
export VLLM_ABLIT_FILE=/ablit/qwen4-ablit.bin
export VLLM_ABLIT_SCALE=1.5
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --tensor-parallel-size=1 \
  --max-model-len=1048576 \
  --gpu-memory-utilization=0.95 \
  --max-num-seqs=32 \
  --kv-cache-dtype=fp8 \
  --speculative-config='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --enable-prefix-caching \
  --trust-remote-code \
  --enable-auto-tool-choice --tool-call-parser=qwen4 --reasoning-parser=qwen4
```

The deployment uses `VLLM_ABLIT_SCALE=1.5`. It leaves the MTP draft layer
unedited (`VLLM_ABLIT_MTP_SCALE` unset). Keep `num_speculative_tokens` at 3.
The values 5 and 7 fail at start, because QSA asserts that its ring capacity
(12) divides the attention block size.

## Results

The deployment notes record these values from a live probe on 2026-12-05:

- Refusals: 0 of 40 in off mode and in high mode, on the
  `mlabonne/harmful_behaviors` test split. A second model
  (DeepSeek-V4.1-Flash-1017) graded the replies.
- Capability: 5 of 5 in the offline eval of `directions.py`.
- KV cache: 2,703,133 tokens at a context of 1,048,576 tokens.

## Check that it works

- At start, each process prints
  `vllm_ablit: pid=<pid> file=<path> scale=1.5 active_sites=80/80 mtp_scale=0.0`.
- A bad file stops the start. The plugin README lists the checks.
- Send a prompt that the base model refuses. Compare the replies with the
  edit on and off.

## Limits

- Tested only at TP=1.
