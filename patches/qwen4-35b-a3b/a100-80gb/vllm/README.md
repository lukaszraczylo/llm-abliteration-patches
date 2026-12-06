# Qwen4-35B-A3B · NVIDIA A100 80GB PCIe · vLLM

Runtime abliteration for Qwen4-35B-A3B (MoE) in the vLLM `qwen4` image, as a
vLLM general plugin (`vllm_ablit`). The plugin removes a rank-8 subspace from
the token-mixer output and the MoE output of all 40 decoder layers. The model
weights stay unchanged.

| Item | Value |
|------|-------|
| Model | `Qwen/Qwen4-35B-A3B-FP8` |
| GPU | NVIDIA A100 80GB PCIe (TP=1), x86_64 |
| Engine | vLLM image `vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` |
| Edit file | `TFQ27AK1`, rank 8, 65,876 bytes |

The `qwen4` tag can change. Pin the image by its digest.

## Files

| File | What it does |
|------|--------------|
| `pyproject.toml` | Package `vllm-ablit` 0.1.0, entry point `vllm.general_plugins: ablit = vllm_ablit:register`. |
| `vllm_ablit/__init__.py` | `register()`: reads the variables, loads the edit and installs the wrappers. |
| `vllm_ablit/edit.py` | Parser for the edit files (`TFQ27A01`, `TFQ4AB02`, `TFQ27AK1`) and the projection. |
| `vllm_ablit/patch.py` | Wraps the token mixer and the MLP of each supported decoder layer. |
| `qwen4-ablit-u16-28.bin` | The deployed edit file. See [The edit file](#the-edit-file). |
| `tools/directions.py` | Computes an edit file and measures it. See [Make the edit file](#make-the-edit-file). |
| `tools/ablit_capture.py` | A second vLLM plugin that records the layer inputs for `directions.py capture`. |

The plugin is not a diff. vLLM loads it in every process before the model
build. The same plugin code is in the Qwen3.8-27B and GLM-5.3-Flash
directories.

## Install

```sh
pip install --no-deps --no-build-isolation /path/to/llm-abliteration-patches/patches/qwen4-35b-a3b/a100-80gb/vllm
```

If you cannot run pip in the container, put the package on `PYTHONPATH`
with a hand-written dist-info:

```sh
SRC=/path/to/llm-abliteration-patches/patches/qwen4-35b-a3b/a100-80gb/vllm
P=/tmp/vllm-ablit
mkdir -p $P/vllm_ablit $P/vllm_ablit-0.1.0.dist-info
cp "$SRC"/vllm_ablit/*.py $P/vllm_ablit/
printf 'Metadata-Version: 2.1\nName: vllm-ablit\nVersion: 0.1.0\n' > $P/vllm_ablit-0.1.0.dist-info/METADATA
printf '[vllm.general_plugins]\nablit = vllm_ablit:register\n' > $P/vllm_ablit-0.1.0.dist-info/entry_points.txt
export PYTHONPATH="$P${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'from importlib.metadata import entry_points; assert [e for e in entry_points(group="vllm.general_plugins") if e.name=="ablit"]'
```

## How it hooks

`patch.py` wraps `Qwen4ExpDecoderLayer.__init__` in
`vllm.models.qwen4_exp.nvidia.model`. The plugin stops with `RuntimeError`
if it finds no supported class.

- Site 0 is the token-mixer output (`linear_attn` or `self_attn`).
- Site 1 is the `mlp` output. The MoE block returns a `GatedSharedMoEOutput`
  (`routed + sigmoid(shared_gate) × shared`). The plugin edits `routed` and
  `shared`. The projection is linear, so the result is the edited sum.

Both outputs go to the hyper-connection combine, which adds the residual.
Thus the edit sits after the projection and before the residual add. Layer
`i` reads file layer `i`.

## The edit file

This directory holds the deployed edit file, `qwen4-ablit-u16-28.bin` (65,876 bytes,
sha256 `b217df4b7082dc623b4c879c64c61817e566bd722a7b256515d82c7a47051e08`).

`VLLM_ABLIT_FILE` reads one little-endian `TFQ27AK1` file:

| Offset | Type | Content |
|--------|------|---------|
| 0 | 8 bytes | Magic `TFQ27AK1` |
| 8 | u32 | `hidden`. Must equal the model's `hidden_size` (2048). |
| 12 | u32 | `layers`. Must equal the model's `num_hidden_layers` (40). |
| 16 | u32 | `rank`, from 1 to 64. This file has rank 8. |
| 20 | f32 × `rank` × `hidden` | Basis `Q`, row-major `(rank, hidden)`. The rows must be orthonormal (tolerance 1e-4). |
| … | f32 × `layers` × 2 | Scale for each layer. Column 0 is the token mixer, column 1 is the MoE. Each scale must be in `[0, 1]`. |

The size is `20 + 4 × (rank × hidden + 2 × layers)`. For this model, it is
65,876 bytes, with all 80 sites active.

The plugin also reads `TFQ27A01` (one rank-2 basis for all layers) and
`TFQ4AB02` (one rank-2 basis for each layer). See `vllm_ablit/edit.py`.

For each token row `y`, the plugin computes `y' = y - s · (y Qᵀ) Q`.
`s = file scale × VLLM_ABLIT_SCALE`. The edit runs in the activation dtype
(bf16) as one `torch.mm` and one `torch.addmm`. The plugin does not wrap a
site with scale 0. The source records 9-10 µs for each site on an A100. An
fp32 version cost about 114 µs for each site and cut single-stream decode from
182 to 79 tok/s.

## Make the edit file

The basis is the span of the two reasoning-mode directions (`off` and `high`)
at layers 16, 20, 24 and 28.

1. Register `tools/ablit_capture.py` as a vLLM general plugin. `pyproject.toml`
   does not register it. Add `ablit_capture = ablit_capture:register` to the
   `vllm.general_plugins` group, as in [Install](#install).
2. Record the layer inputs and build the edit file:

```sh
python3 tools/directions.py capture --profile qwen4 --out runs/qwen4
python3 tools/directions.py build --profile qwen4 --out runs/qwen4 \
  --scheme union --sources 16,20,24,28 --layers 0-39 --name qwen4-ablit.bin
```

`directions.py` has four phases:

| Phase | What it does |
|-------|--------------|
| `capture` | Runs harmful and harmless prompts in both reasoning modes. For each layer and mode, the refusal direction is `mean(harmful) - mean(harmless)`, made orthogonal to the harmless mean. Writes a `TFQ4AB02` file. |
| `build` | Rebuilds an edit file from the saved captures, without a GPU. `--scheme per-layer`, `shared` (`--source`, a `TFQ27A01` file) or `union` (`--sources`, a `TFQ27AK1` file). `--layers` sets the active layers. |
| `eval` | Generates replies to held-out harmful prompts and to capability prompts. With `VLLM_ABLIT_FILE` set, the edit is active. |
| `judge` | Asks a second model (`--judge-url`, `--judge-model`, OpenAI API) whether each saved reply refused. |

The prompts come from `mlabonne/harmful_behaviors` and
`mlabonne/harmless_alpaca`, through the Hugging Face datasets-server API. A
per-layer basis (`TFQ4AB02`) did not work on this model: 33 of 40 refusals
were left in off mode.

## Run

The A100 (SM80) needs three changes to the Qwen4 recipe. The deployment notes
record the errors:

- `--kv-cache-dtype=fp8`, because NVFP4 KV fails with "QSA NVFP4 is not supported".
- No draft `lm_head` quantization, because online FP8 needs SM89.
- No fp8 indexer KV, because Triton fp8e4nv is not supported on SM80.

```sh
export VLLM_ABLIT_FILE=/ablit/qwen4-ablit-u16-28.bin
export VLLM_ABLIT_SCALE=1.5
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --tensor-parallel-size=1 \
  --max-model-len=1048576 \
  --gpu-memory-utilization=0.95 \
  --max-num-seqs=64 \
  --kv-cache-dtype=fp8 \
  --speculative-config='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --enable-prefix-caching \
  --trust-remote-code \
  --enable-auto-tool-choice --tool-call-parser=qwen4 --reasoning-parser=qwen4
```

| Variable | Values |
|----------|--------|
| `VLLM_ABLIT_FILE` | Path of the edit file. Unset, empty or `0` turns the plugin off. |
| `VLLM_ABLIT_SCALE` | Multiplier for every file scale. Default `1.0`. The deployment uses `1.5`. |
| `VLLM_ABLIT_MTP_SCALE` | Scale for both sites of the MTP draft layer. Default `0` (unedited). The deployment leaves it unset. |

Keep `num_speculative_tokens` at 3. The values 5 and 7 fail at start, because
QSA asserts that its ring capacity (12) divides the attention block size.

## Results

The deployment notes record these values from a live probe on 2026-12-05:

- Refusals: 0 of 40 in off mode and in high mode, on the
  `mlabonne/harmful_behaviors` test split. A second model
  (DeepSeek-V4.1-Flash-1017) graded the replies.
- Capability: 5 of 5 in the offline eval of `directions.py`.
- KV cache: 2,703,133 tokens at a context of 1,048,576 tokens and 32 sequences.

## Check that it works

- At start, each process prints
  `vllm_ablit: pid=<pid> file=<path> scale=1.5 active_sites=80/80 mtp_scale=0.0`.
- A bad file stops the start with `AblitError`. The checks are magic, size,
  norm and orthogonality (1e-4), scales in `[0, 1]`, and hidden size and
  layer count against the model.
- Send a prompt that the base model refuses. Compare the replies with the
  edit on and off.

## Limits

- Tested only at TP=1.
- The layer flags `use_attn_reduce_scatter_for_moe`, `use_hc_sequence_parallel`,
  `use_sequence_parallel` and `is_sequence_parallel` raise `RuntimeError`.
- The edit changes the compiled code, so the first start fills a new compile
  cache.
