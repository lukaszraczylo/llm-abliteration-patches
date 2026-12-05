# Qwen3.8-27B · NVIDIA A100 80GB PCIe · vLLM

Runtime abliteration for Qwen3.8-27B in vLLM `v0.34.0`, with the
[`vllm-ablit`](../../../../plugins/vllm-ablit/README.md) plugin. The plugin
removes a rank-2 subspace from the token-mixer output and the MLP output of
each decoder layer. The model weights stay unchanged.

| Item | Value |
|------|-------|
| Model | `Inferact/Qwen3.8-27B-NVFP4` (class `Qwen3_5ForConditionalGeneration`) |
| GPU | NVIDIA A100 80GB PCIe (TP=1), x86_64 |
| Engine | vLLM `v0.34.0` (image `vllm/vllm-openai:v0.34.0`) |
| Plugin | [`plugins/vllm-ablit`](../../../../plugins/vllm-ablit/README.md) |
| Edit file | `TFQ27A01`, rank 2, 41,488 bytes |

## Install

Install the plugin as the [plugin README](../../../../plugins/vllm-ablit/README.md#install)
tells you. This model needs no other change to vLLM.

## How it hooks

The plugin wraps `Qwen3_5DecoderLayer` in two vLLM modules:

| Module | Wrapped method |
|--------|----------------|
| `vllm.models.qwen3_5.nvidia.model` (CUDA) | `forward_cuda` of the linear attention, and `forward` of the other sites |
| `vllm.model_executor.models.qwen3_5` (other platforms) | `forward` |

Both modules have `Qwen3_5DecoderLayer` in the `v0.34.0` tag. Site 0 is the
token-mixer output (`linear_attn` or `self_attn`). Site 1 is the MLP output
(`down_proj`).

## The edit file

The plugin reads the `TFQ27A01` format of the TensorFold Qwen3.8-27B patch.
The same file works in both engines. See the format table in
[`../../gb10/tensorfold/README.md`](../../gb10/tensorfold/README.md#the-edit-file).
For this model the file is 41,488 bytes (hidden 5120, 64 layers).

## Run

```sh
export VLLM_ABLIT_FILE=/ablit/q27-ablit.bin
export VLLM_ABLIT_SCALE=1.3
export VLLM_ABLIT_MTP_SCALE=1.3
vllm serve Inferact/Qwen3.8-27B-NVFP4 --tensor-parallel-size 1 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

The deployment uses `VLLM_ABLIT_SCALE=1.3`, the same as the GB10 TensorFold
deployment. It also edits the MTP draft layer at `1.3`.

The MTP draft scale changes only speed. The edited main model verifies every
draft. The deployment notes record these values (2026-11-27): unedited
draft layer 43.5 % accepted at 122.6 tok/s, edited at 1.3 44.8 % at
126.3 tok/s.

## Check that it works

- At start, each process prints
  `vllm_ablit: pid=<pid> file=<path> scale=<s> active_sites=<n>/128 mtp_scale=<m>`.
- A bad file stops the start. The plugin README lists the checks.

## Limits

- NVFP4 outputs are bf16 at both sites. The edit runs in bf16.
- TP above 1 is not tested.
