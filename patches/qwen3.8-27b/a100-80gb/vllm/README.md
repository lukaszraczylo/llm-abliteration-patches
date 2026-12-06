# Qwen3.8-27B · NVIDIA A100 80GB PCIe · vLLM

Runtime abliteration for Qwen3.8-27B in vLLM `v0.34.0`, as a vLLM general
plugin (`vllm_ablit`). The plugin removes a rank-2 subspace from the
token-mixer output and the MLP output of each decoder layer. The model weights
stay unchanged.

| Item | Value |
|------|-------|
| Model | `Inferact/Qwen3.8-27B-NVFP4` (class `Qwen3_5ForConditionalGeneration`) |
| GPU | NVIDIA A100 80GB PCIe (TP=1), x86_64 |
| Engine | vLLM `v0.34.0` (image `vllm/vllm-openai:v0.34.0`) |
| Edit file | `TFQ27A01`, rank 2, 41,488 bytes |

## Files

| File | What it does |
|------|--------------|
| `pyproject.toml` | Package `vllm-ablit` 0.1.0, entry point `vllm.general_plugins: ablit = vllm_ablit:register`. |
| `vllm_ablit/__init__.py` | `register()`: reads the variables, loads the edit and installs the wrappers. |
| `vllm_ablit/edit.py` | Parser for the edit files (`TFQ27A01`, `TFQ4AB02`, `TFQ27AK1`) and the projection. |
| `vllm_ablit/patch.py` | Wraps the token mixer and the MLP of each supported decoder layer. |
| `q27-ablit-huihui.bin` | The deployed edit file. See [The edit file](#the-edit-file). |

The plugin is not a diff. vLLM loads it in every process before the model
build. The same plugin code is in the Qwen4 and GLM-5.3-Flash directories.

## Install

```sh
pip install --no-deps --no-build-isolation /path/to/llm-abliteration-patches/patches/qwen3.8-27b/a100-80gb/vllm
```

If you cannot run pip in the container, put the package on `PYTHONPATH`
with a hand-written dist-info:

```sh
SRC=/path/to/llm-abliteration-patches/patches/qwen3.8-27b/a100-80gb/vllm
P=/tmp/vllm-ablit
mkdir -p $P/vllm_ablit $P/vllm_ablit-0.1.0.dist-info
cp "$SRC"/vllm_ablit/*.py $P/vllm_ablit/
printf 'Metadata-Version: 2.1\nName: vllm-ablit\nVersion: 0.1.0\n' > $P/vllm_ablit-0.1.0.dist-info/METADATA
printf '[vllm.general_plugins]\nablit = vllm_ablit:register\n' > $P/vllm_ablit-0.1.0.dist-info/entry_points.txt
export PYTHONPATH="$P${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'from importlib.metadata import entry_points; assert [e for e in entry_points(group="vllm.general_plugins") if e.name=="ablit"]'
```

## How it hooks

`patch.py` wraps `Qwen3_5DecoderLayer.__init__` in two vLLM modules:

| Module | Wrapped method |
|--------|----------------|
| `vllm.models.qwen3_5.nvidia.model` (CUDA) | `forward_cuda` of the linear attention, and `forward` of the other sites |
| `vllm.model_executor.models.qwen3_5` (other platforms) | `forward` |

Both modules have `Qwen3_5DecoderLayer` in the `v0.34.0` tag. The plugin
stops with `RuntimeError` if it finds no supported class.

Site 0 is the token-mixer output (`linear_attn` or `self_attn`). Site 1 is
the MLP output (`down_proj`). Both outputs exist before the fused norm adds
the residual. Thus the edit sits after the projection and before the residual
add. Layer `i` reads file layer `i`.

## The edit file

This directory holds the deployed edit file, `q27-ablit-huihui.bin` (41,488 bytes,
sha256 `e48476ab8d66b59c3e50bbf15175f408e5a560495f293adc33981ee083788ac3`).

The plugin reads the `TFQ27A01` format of the TensorFold Qwen3.8-27B patch.
The same file works in both engines. See the format table in
[`../../gb10/tensorfold/README.md`](../../gb10/tensorfold/README.md#the-edit-file).
For this model the file is 41,488 bytes (hidden 5120, 64 layers).

For each token row `y`, the plugin computes `y' = y - s · (y Qᵀ) Q`, where
the rows of `Q` are the basis. `s = file scale × VLLM_ABLIT_SCALE`. The edit
runs in the activation dtype (bf16) as one `torch.mm` and one `torch.addmm`.
The plugin does not wrap a site with scale 0.

## Run

```sh
export VLLM_ABLIT_FILE=/ablit/q27-ablit-huihui.bin
export VLLM_ABLIT_SCALE=1.3
export VLLM_ABLIT_MTP_SCALE=1.3
vllm serve Inferact/Qwen3.8-27B-NVFP4 --tensor-parallel-size 1 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

| Variable | Values |
|----------|--------|
| `VLLM_ABLIT_FILE` | Path of the edit file. Unset, empty or `0` turns the plugin off. |
| `VLLM_ABLIT_SCALE` | Multiplier for every file scale. Default `1.0`. The deployment uses `1.3`, the same as the GB10 TensorFold deployment. |
| `VLLM_ABLIT_MTP_SCALE` | Scale for both sites of the MTP draft layer, which has no entry in the file. Default `0` (the draft layer stays unedited). The deployment uses `1.3`. |

The MTP draft scale changes only speed. The edited main model verifies every
draft. The deployment notes record these values (2026-11-27): unedited
draft layer 43.5 % accepted at 122.6 tok/s, edited at 1.3 44.8 % at
126.3 tok/s.

## Check that it works

- At start, each process prints
  `vllm_ablit: pid=<pid> file=<path> scale=<s> active_sites=<n>/128 mtp_scale=<m>`.
- A bad file stops the start with `AblitError`. The checks are magic, size,
  norm and orthogonality (1e-4), scales in `[0, 1]`, and hidden size and
  layer count against the model.

## Limits

- The layer flags `use_attn_reduce_scatter_for_moe`, `use_hc_sequence_parallel`,
  `use_sequence_parallel` and `is_sequence_parallel` raise `RuntimeError`.
- The edit runs before `layer_scale`. Qwen3.5 configs turn `layer_scale` off,
  and the plugin does not check it.
- NVFP4 outputs are bf16 at both sites. The edit runs in bf16.
- TP above 1 is not tested.
