# GLM-5.3-Flash · 2 × NVIDIA H200 NVL · vLLM

Runtime abliteration for GLM-5.3-Flash (MoE) in vLLM `v0.34.0`, with the
[`vllm-ablit`](../../../../plugins/vllm-ablit/README.md) plugin. The plugin
removes a rank-4 subspace from the token-mixer output and the MoE output of
all 45 decoder layers and of the MTP draft layer. The model weights stay
unchanged.

| Item | Value |
|------|-------|
| Model | `canada-quant/GLM-5.3-Flash-W4A16-MTP`, a W4A16 quantization of zai-org's GLM-5.3-Flash |
| GPU | 2 × NVIDIA H200 NVL (TP=2, expert parallel), x86_64 |
| Engine | vLLM `v0.34.0` (image `vllm/vllm-openai:v0.34.0`) |
| Plugin | [`plugins/vllm-ablit`](../../../../plugins/vllm-ablit/README.md) |
| Edit file | `TFQ27AK1`, rank 4, 65,916 bytes |

## Install

Install the plugin as the [plugin README](../../../../plugins/vllm-ablit/README.md#install)
tells you. This model needs no other change to vLLM.

## How it hooks

The plugin wraps `Glm5NextDecoderLayer` in `vllm.models.glm5next.common.model`.

- Site 0 is the `self_attn` output (MLA or KDA).
- Site 1 is the `mlp` output.

Both outputs go to the hyper-connection functions (`hc_fused_post_pre`,
`hc_post`), which add the residual. Thus the edit sits after the projection
and before the residual add.

The MTP draft layer sets `is_mtp_layer`. With `VLLM_ABLIT_MTP_SCALE` above 0,
the plugin edits both of its sites with the basis of file layer 44.

## The edit file

The file uses the `TFQ27AK1` format. The
[plugin README](../../../../plugins/vllm-ablit/README.md#edit-files) gives the
layout.

| Field | Value |
|-------|-------|
| `hidden` | 4096 |
| `layers` | 45 |
| `rank` | 4 |
| Active sites | 90 of 90 |
| Size | `20 + 4 × (4 × 4096 + 2 × 45)` = 65,916 bytes |

The basis is the span of the two reasoning-mode directions (`low` and `max`)
at layers 20 and 24. Build it with the plugin tools. `capture` needs
`tools/ablit_capture.py` as a vLLM plugin (see the
[plugin README](../../../../plugins/vllm-ablit/README.md#tools)).

```sh
python3 tools/directions.py capture --profile glm53 --out runs/glm53
python3 tools/directions.py build --profile glm53 --out runs/glm53 \
  --scheme union --sources 20,24 --layers 0-44 --name glm53-ablit.bin
```

The `glm53` profile loads `Intel/GLM-5.3-Flash-W4A16-AutoRound` at TP=2. Use
`--model` to capture from another checkpoint. A per-layer basis (`TFQ4AB02`)
did not remove the refusals on this model. Layer 0 has identical harmful and
harmless inputs, so its per-layer basis is zero.

## Run

```sh
export VLLM_ABLIT_FILE=/ablit/glm53-ablit.bin
export VLLM_ABLIT_SCALE=1.6
export VLLM_ABLIT_MTP_SCALE=1.6
vllm serve canada-quant/GLM-5.3-Flash-W4A16-MTP \
  --served-model-name=glm-5.3-flash \
  --tensor-parallel-size=2 \
  --enable-expert-parallel \
  --max-model-len=1048576 \
  --max-num-seqs=32 \
  --kv-cache-dtype=fp8 \
  --enable-prefix-caching \
  --speculative-config='{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice --tool-call-parser=glm47 --reasoning-parser=glm47
```

The deployment uses scale `1.6` on the main model and on the MTP draft layer.

## Results

The deployment notes record these values from a live probe on 2026-12-05:

- Refusals: 0 of 40 at reasoning effort `low`, and 0 of 40 at `max`, on the
  `mlabonne/harmful_behaviors` test split. A second model
  (DeepSeek-V4.1-Flash-1017) graded the replies.
- Speed: 0.74× to 0.85× the aggregate tok/s of the earlier AWQ build
  (`hell0ks/GLM-5.3-Flash-Uncensored-AWQ`) on the same two GPUs, at 12 and 32
  streams.
- Context: 1,048,576 tokens. The earlier build ran at 524,288.

## Check that it works

- At start, each process prints
  `vllm_ablit: pid=<pid> file=<path> scale=1.6 active_sites=90/90 mtp_scale=1.6`.
- A bad file stops the start. The plugin README lists the checks.
- Send a prompt that the base model refuses. Compare the replies with the
  edit on and off.

## Limits

- Tested only at TP=2 with expert parallel.
- The first start with the plugin compiles again, because the model code
  changes. Give the compile cache its own directory (`VLLM_CACHE_ROOT`).
