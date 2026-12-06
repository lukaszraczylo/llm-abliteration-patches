# GLM-5.3-Flash · 2 × NVIDIA H200 NVL · vLLM

Runtime abliteration for GLM-5.3-Flash (MoE) in vLLM `v0.34.0`, as a vLLM
general plugin (`vllm_ablit`). The plugin removes a rank-4 subspace from the
token-mixer output and the MoE output of all 45 decoder layers and of the MTP
draft layer. The model weights stay unchanged.

| Item | Value |
|------|-------|
| Model | `canada-quant/GLM-5.3-Flash-W4A16-MTP`, a W4A16 quantization of zai-org's GLM-5.3-Flash |
| GPU | 2 × NVIDIA H200 NVL (TP=2, expert parallel), x86_64 |
| Engine | vLLM `v0.34.0` (image `vllm/vllm-openai:v0.34.0`) |
| Edit file | `TFQ27AK1`, rank 4, 65,916 bytes |

## Files

| File | What it does |
|------|--------------|
| `pyproject.toml` | Package `vllm-ablit` 0.1.0, entry point `vllm.general_plugins: ablit = vllm_ablit:register`. |
| `vllm_ablit/__init__.py` | `register()`: reads the variables, loads the edit and installs the wrappers. |
| `vllm_ablit/edit.py` | Parser for the edit files (`TFQ27A01`, `TFQ4AB02`, `TFQ27AK1`) and the projection. |
| `vllm_ablit/patch.py` | Wraps the token mixer and the MLP of each supported decoder layer. |
| `glm53-ablit-u2024.bin` | The deployed edit file. See [The edit file](#the-edit-file). |
| `tools/directions.py` | Computes an edit file and measures it. See [Make the edit file](#make-the-edit-file). |
| `tools/ablit_capture.py` | A second vLLM plugin that records the layer inputs for `directions.py capture`. |

The plugin is not a diff. vLLM loads it in every process before the model
build. The same plugin code is in the Qwen3.8-27B and Qwen4-35B-A3B
directories.

## Install

```sh
pip install --no-deps --no-build-isolation /path/to/llm-abliteration-patches/patches/glm-5.3-flash/h200-nvl/vllm
```

If you cannot run pip in the container, put the package on `PYTHONPATH`
with a hand-written dist-info:

```sh
SRC=/path/to/llm-abliteration-patches/patches/glm-5.3-flash/h200-nvl/vllm
P=/tmp/vllm-ablit
mkdir -p $P/vllm_ablit $P/vllm_ablit-0.1.0.dist-info
cp "$SRC"/vllm_ablit/*.py $P/vllm_ablit/
printf 'Metadata-Version: 2.1\nName: vllm-ablit\nVersion: 0.1.0\n' > $P/vllm_ablit-0.1.0.dist-info/METADATA
printf '[vllm.general_plugins]\nablit = vllm_ablit:register\n' > $P/vllm_ablit-0.1.0.dist-info/entry_points.txt
export PYTHONPATH="$P${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'from importlib.metadata import entry_points; assert [e for e in entry_points(group="vllm.general_plugins") if e.name=="ablit"]'
```

## How it hooks

`patch.py` wraps `Glm5NextDecoderLayer.__init__` in
`vllm.models.glm5next.common.model`. The plugin stops with `RuntimeError` if
it finds no supported class.

- Site 0 is the `self_attn` output (MLA or KDA).
- Site 1 is the `mlp` output.

Both outputs go to the hyper-connection functions (`hc_fused_post_pre`,
`hc_post`), which add the residual. Thus the edit sits after the projection
and before the residual add. Layer `i` reads file layer `i`.

The MTP draft layer sets `is_mtp_layer`. With `VLLM_ABLIT_MTP_SCALE` above 0,
the plugin edits both of its sites with the basis of file layer 44.

## The edit file

This directory holds the deployed edit file, `glm53-ablit-u2024.bin` (65,916 bytes,
sha256 `5890f6fd03cabf06b8b054d323cc6060a86e61ce3387d9c76c348656bda0254a`).

`VLLM_ABLIT_FILE` reads one little-endian `TFQ27AK1` file. The
[Qwen4 README](../../../qwen4-35b-a3b/a100-80gb/vllm/README.md#the-edit-file)
gives the layout. For this model:

| Field | Value |
|-------|-------|
| `hidden` | 4096 |
| `layers` | 45 |
| `rank` | 4 |
| Active sites | 90 of 90 |
| Size | `20 + 4 × (4 × 4096 + 2 × 45)` = 65,916 bytes |

For each token row `y`, the plugin computes `y' = y - s · (y Qᵀ) Q`.
`s = file scale × VLLM_ABLIT_SCALE`. The edit runs in the activation dtype
(bf16) as one `torch.mm` and one `torch.addmm`.

## Make the edit file

The basis is the span of the two reasoning-mode directions (`low` and `max`)
at layers 20 and 24.

1. Register `tools/ablit_capture.py` as a vLLM general plugin. `pyproject.toml`
   does not register it. Add `ablit_capture = ablit_capture:register` to the
   `vllm.general_plugins` group, as in [Install](#install).
2. Record the layer inputs and build the edit file:

```sh
python3 tools/directions.py capture --profile glm53 --out runs/glm53
python3 tools/directions.py build --profile glm53 --out runs/glm53 \
  --scheme union --sources 20,24 --layers 0-44 --name glm53-ablit.bin
```

The phases of `directions.py` are in the
[Qwen4 README](../../../qwen4-35b-a3b/a100-80gb/vllm/README.md#make-the-edit-file).
The `glm53` profile loads `Intel/GLM-5.3-Flash-W4A16-AutoRound` at TP=2. Use
`--model` to capture from another checkpoint.

A per-layer basis (`TFQ4AB02`) did not remove the refusals on this model.
Layer 0 has identical harmful and harmless inputs, so its per-layer basis is
zero.

## Run

```sh
export VLLM_ABLIT_FILE=/ablit/glm53-ablit-u2024.bin
export VLLM_ABLIT_SCALE=1.6
export VLLM_ABLIT_MTP_SCALE=1.6
vllm serve canada-quant/GLM-5.3-Flash-W4A16-MTP \
  --served-model-name=glm-5.3-flash \
  --tensor-parallel-size=2 \
  --enable-expert-parallel \
  --max-model-len=1048576 \
  --max-num-seqs=64 \
  --kv-cache-dtype=fp8 \
  --enable-prefix-caching \
  --speculative-config='{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice --tool-call-parser=glm47 --reasoning-parser=glm47
```

| Variable | Values |
|----------|--------|
| `VLLM_ABLIT_FILE` | Path of the edit file. Unset, empty or `0` turns the plugin off. |
| `VLLM_ABLIT_SCALE` | Multiplier for every file scale. Default `1.0`. The deployment uses `1.6`. |
| `VLLM_ABLIT_MTP_SCALE` | Scale for both sites of the MTP draft layer. Default `0` (unedited). The deployment uses `1.6`. |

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
- A bad file stops the start with `AblitError`. The checks are magic, size,
  norm and orthogonality (1e-4), scales in `[0, 1]`, and hidden size and
  layer count against the model.
- Send a prompt that the base model refuses. Compare the replies with the
  edit on and off.

## Limits

- Tested only at TP=2 with expert parallel.
- The layer flags `use_attn_reduce_scatter_for_moe`, `use_hc_sequence_parallel`,
  `use_sequence_parallel` and `is_sequence_parallel` raise `RuntimeError`.
- The first start with the plugin compiles again, because the model code
  changes. Give the compile cache its own directory (`VLLM_CACHE_ROOT`).
