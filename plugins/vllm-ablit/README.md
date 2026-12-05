# vllm-ablit

A vLLM general plugin for runtime abliteration. The plugin removes a refusal
subspace from the token-mixer output and the MLP output of each decoder layer.
The model weights stay unchanged.

One copy of the plugin serves these models. Each model has its own
`README.md` with the edit file, the engine and the run command:

| Model | Decoder layer class | Directory |
|-------|---------------------|-----------|
| Qwen3.8-27B (Qwen3.5 dense hybrid) | `Qwen3_5DecoderLayer` | [`patches/qwen3.8-27b/a100-80gb/vllm`](../../patches/qwen3.8-27b/a100-80gb/vllm/README.md) |
| Qwen4-35B-A3B (MoE) | `Qwen4ExpDecoderLayer` | [`patches/qwen4-35b-a3b/a100-80gb/vllm`](../../patches/qwen4-35b-a3b/a100-80gb/vllm/README.md) |
| GLM-5.3-Flash (MoE) | `Glm5NextDecoderLayer` | [`patches/glm-5.3-flash/h200-nvl/vllm`](../../patches/glm-5.3-flash/h200-nvl/vllm/README.md) |

The plugin is not a diff. vLLM loads it in every process before the model
build.

## Files

| File | What it does |
|------|--------------|
| `pyproject.toml` | Package `vllm-ablit` 0.1.0, entry point `vllm.general_plugins: ablit = vllm_ablit:register`. |
| `vllm_ablit/__init__.py` | `register()`: reads the variables, loads the edit and installs the wrappers. |
| `vllm_ablit/edit.py` | Parser for the three edit file formats, and the projection. |
| `vllm_ablit/patch.py` | Wraps the token mixer and the MLP of each supported decoder layer. |
| `tools/directions.py` | Computes an edit file and measures it. See [Tools](#tools). |
| `tools/ablit_capture.py` | A second vLLM plugin that records the layer inputs for `directions.py capture`. |

## Install

```sh
pip install --no-deps --no-build-isolation /path/to/llm-abliteration-patches/plugins/vllm-ablit
```

If you cannot run pip in the container, put the package on `PYTHONPATH`
with a hand-written dist-info:

```sh
P=/tmp/vllm-ablit
SRC=/path/to/llm-abliteration-patches/plugins/vllm-ablit
mkdir -p $P/vllm_ablit $P/vllm_ablit-0.1.0.dist-info
cp "$SRC"/vllm_ablit/*.py $P/vllm_ablit/
printf 'Metadata-Version: 2.1\nName: vllm-ablit\nVersion: 0.1.0\n' > $P/vllm_ablit-0.1.0.dist-info/METADATA
printf '[vllm.general_plugins]\nablit = vllm_ablit:register\n' > $P/vllm_ablit-0.1.0.dist-info/entry_points.txt
export PYTHONPATH="$P${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'from importlib.metadata import entry_points; assert [e for e in entry_points(group="vllm.general_plugins") if e.name=="ablit"]'
```

## Variables

| Variable | Values |
|----------|--------|
| `VLLM_ABLIT_FILE` | Path of the edit file. Unset, empty or `0` turns the plugin off. |
| `VLLM_ABLIT_SCALE` | Multiplier for every file scale. Finite and not negative. Default `1.0`. |
| `VLLM_ABLIT_MTP_SCALE` | Scale for both sites of the MTP draft layer, which has no entry in the file. Default `0` (the draft layer stays unedited). |

Set the variables on the vLLM process. The worker processes inherit them.

## Edit files

The plugin reads three little-endian formats. All start with the same
header:

| Offset | Type | Content |
|--------|------|---------|
| 0 | 8 bytes | Magic |
| 8 | u32 | `hidden`. Must equal the model's `hidden_size`. |
| 12 | u32 | `layers`. Must equal the model's `num_hidden_layers`. |

The body depends on the magic:

| Magic | Extra header | Basis | Scales | Size in bytes |
|-------|--------------|-------|--------|---------------|
| `TFQ27A01` | none | f32 `Q [hidden, 2]`, row-major, one basis for all layers | f32 `[layers, 2]` | `16 + 4 × (2 × hidden + 2 × layers)` |
| `TFQ4AB02` | none | f32 `[layers, 2, hidden]`, one rank-2 basis for each layer | f32 `[layers, 2]` | `16 + 4 × (2 × layers × hidden + 2 × layers)` |
| `TFQ27AK1` | u32 `rank` at offset 16, from 1 to 64 | f32 `[rank, hidden]`, row-major, one basis for all layers | f32 `[layers, 2]` | `20 + 4 × (rank × hidden + 2 × layers)` |

Scale column 0 is the token-mixer output. Column 1 is the MLP output.

The loader stops the start with `AblitError` if one of these is true:

- The magic, the size, `hidden` or `layers` is wrong.
- A basis vector has a norm that differs from 1 by more than 1e-4, or two
  basis vectors have a dot product above 1e-4. In a `TFQ4AB02` file, only
  layers with a scale above 0 are checked.
- A value is not finite, or a file scale is outside `[0, 1]`.

## The projection

For each token row `y` of an active site, the plugin computes:

```text
y' = y - s · (y Qᵀ) Q
```

The rows of `Q` are the orthonormal basis. `s = file scale × VLLM_ABLIT_SCALE`.
The edit runs in the activation dtype (bf16) as one `torch.mm` and one
`torch.addmm`. The plugin does not wrap a site with scale 0.

The source records the cost on an A100: 9-10 µs for each site in bf16. An
fp32 version cost about 114 µs for each site and cut single-stream Qwen4
decode from 182 to 79 tok/s over 80 sites.

## How it hooks

At load, the plugin imports each module in this list that exists. It wraps
`__init__` of the decoder layer class. It stops with `RuntimeError` if it
finds no class.

| Module | Class | Mixer method wrapped |
|--------|-------|----------------------|
| `vllm.models.qwen3_5.nvidia.model` | `Qwen3_5DecoderLayer` | `forward_cuda` of the linear attention, `forward` of the full attention |
| `vllm.model_executor.models.qwen3_5` | `Qwen3_5DecoderLayer` | `forward` |
| `vllm.models.qwen4_exp.nvidia.model` | `Qwen4ExpDecoderLayer` | `forward` |
| `vllm.models.glm5next.common.model` | `Glm5NextDecoderLayer` | `forward` |

After the original `__init__`, the plugin wraps two submodules of the layer:

- Site 0: the token mixer, `linear_attn` for a linear-attention layer,
  otherwise `self_attn`.
- Site 1: `mlp`. Qwen4 MoE returns a `GatedSharedMoEOutput`. The plugin edits
  `routed` and `shared`. The projection is linear, so this is the same as an
  edit of the gated sum.

Both outputs exist before the layer adds the residual (a fused norm in Qwen,
the hyper-connection combine in Qwen4 and GLM). Thus the edit sits after the
projection and before the residual add. Layer `i` reads file layer `i`.

The plugin finds the MTP draft layer by its `is_mtp_layer` flag (GLM) or by
an `mtp` segment in its prefix (Qwen). With `VLLM_ABLIT_MTP_SCALE` above 0, it
edits both sites of the draft layer with the basis of the last file layer.

`Q` and `Qᵀ` are non-persistent buffers on each wrapped submodule. The weight
loader does not see them. The wrapper has no `.item()` and no Python branch on
tensor data, so it works with `torch.compile` and CUDA graph capture.

## Check that it works

At start, each process prints two lines:

```text
vllm_ablit: patched [<module>.<class>, ...]
vllm_ablit: pid=<pid> file=<path> scale=<s> active_sites=<n>/<2 × layers> mtp_scale=<m>
```

## Limits

- The layer flags `use_attn_reduce_scatter_for_moe`, `use_hc_sequence_parallel`,
  `use_sequence_parallel` and `is_sequence_parallel` raise `RuntimeError`.
- The edit runs before `layer_scale`. Qwen3.5 configs turn `layer_scale` off,
  and the plugin does not check it.
- Tested set-ups: Qwen3.5 dense and Qwen4 MoE at TP=1, GLM-5.3-Flash at TP=2.
- The plugin patches no other model class (for example `qwen3_next`).
- The edit changes the compiled code, so the first start fills a new compile
  cache.

## Tools

`tools/directions.py` computes an edit file and measures it. It has two
profiles, `--profile qwen4` and `--profile glm53`. The prompts come from
`mlabonne/harmful_behaviors` and `mlabonne/harmless_alpaca`, through the
Hugging Face datasets-server API.

| Phase | What it does |
|-------|--------------|
| `capture` | Runs harmful and harmless prompts in both reasoning modes. For each layer and mode, the refusal direction is `mean(harmful) - mean(harmless)`, made orthogonal to the harmless mean. Writes a `TFQ4AB02` file. |
| `build` | Rebuilds an edit file from the saved captures, without a GPU. `--scheme per-layer`, `shared` (`--source`, a `TFQ27A01` file) or `union` (`--sources`, a `TFQ27AK1` file). `--layers` sets the active layers. |
| `eval` | Generates replies to held-out harmful prompts and to capability prompts. With `VLLM_ABLIT_FILE` set, the edit is active. |
| `judge` | Asks a second model (`--judge-url`, `--judge-model`, OpenAI API) whether each saved reply refused. |

`capture` needs `tools/ablit_capture.py` as a vLLM general plugin. The plugin
is active only when `ABLIT_CAPTURE_DIR` is set, and `directions.py` sets it.
`pyproject.toml` does not register this plugin. Add an entry point for
`ablit_capture:register` in the `vllm.general_plugins` group, the same way as
the hand-written dist-info in [Install](#install).

The source records two results. Per-layer bases (`TFQ4AB02`) did not remove
refusals on Qwen4 (33 of 40 left in off mode) or GLM. The union of the
two-mode bases of a few layers removed them. A layer whose harmful and
harmless inputs are identical (GLM layer 0) gets a zero basis and must stay
inactive.
