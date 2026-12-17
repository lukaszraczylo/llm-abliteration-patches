# DeepSeek-V4.1-Flash-1017 · NVIDIA H200 NVL · vLLM

> The 1214 edit file is not this edit file. The vLLM port is untested on 1214.
> For the current d1 setup, see
> [`deepseek-v4.1-flash-1214`](../../../deepseek-v4.1-flash-1214/h200-nvl/tensorfold-python/README.md).

Runtime abliteration for DeepSeek-V4.1-Flash-1017 in stock vLLM `v0.32.0`.
This is a port of the TensorFold `TF_DS_ABLIT` edit. A start-time script
patches the installed `vllm` package. The model weights stay unchanged.

| Item | Value |
|------|-------|
| Model | `DeepSeek-V4.1-Flash-1017` |
| GPU | 2 × NVIDIA H200 NVL (TP=2), x86_64 |
| Engine | vLLM `v0.32.0` (image `vllm/vllm-openai:v0.32.0-x86_64`) |

## Files

| File | What it does |
|------|--------------|
| `vllm_ablit.py` | Text patch for the installed `vllm` package. The patch is idempotent and fails closed. Commands: `apply`, `status`, `revert`. |
| `apply.sh` | Wrapper that the start script calls. It sets `VLLM_DS_ABLIT` from `ABLIT_EDIT_FILE` and runs `vllm_ablit.py apply` on `VLLM_PKG_DIR`. |

`vllm_ablit.py apply` changes these files in the `vllm` package:

| File | Change |
|------|--------|
| `models/deepseek_v41/nvidia/model.py` | `DeepseekV4DecoderLayer` edits the output of `self.attn` (`wo_b`) in the main layers. |
| `models/deepseek_v4/nvidia/model.py` | `DeepseekV4MLP` (the shared expert) edits the `down_proj` output. |
| `ds_ablit.py` | New runtime module. It loads `VLLM_DS_ABLIT` once for each process onto the GPU. |

The patch was tested against the two model files of the vLLM `v0.32.0` tag.
`apply` changed all six anchors and `status` reported both files as patched.

## Apply

Run the patch in the container, before `vllm serve`.

```sh
P=/path/to/llm-abliteration-patches/patches/deepseek-v4.1-flash-1017/h200-nvl/vllm
VLLM_PKG_DIR=$(python3 -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')

VLLM_DS_ABLIT=/ablit/abliteration-edit.bin \
  python3 -I "$P"/vllm_ablit.py apply --vllm-dir "$VLLM_PKG_DIR"
python3 -I "$P"/vllm_ablit.py status --vllm-dir "$VLLM_PKG_DIR"
```

`apply.sh` does the same from two variables. It reads `vllm_ablit.py` from
`/ablit/`, so put both files there. Make `apply.sh` executable:

```sh
chmod +x /ablit/apply.sh
ABLIT_EDIT_FILE=/ablit/abliteration-edit.bin VLLM_PKG_DIR="$VLLM_PKG_DIR" /ablit/apply.sh
```

To remove the patch, run `vllm_ablit.py revert --vllm-dir "$VLLM_PKG_DIR"`.

## The edit file

This directory holds the deployed edit file, `abliteration-edit.bin` (41,296 bytes,
sha256 `de9da097af31853d1f39c9d131528ecf330751fcec55b7e6a307d560b7a115ed`).

The file uses the `TFABL001` format of the TensorFold Python and Zig
engines. The same 41,296-byte file works in all three. See the format table
in [`../tensorfold-python/README.md`](../tensorfold-python/README.md#the-edit-file).

The projection is `y' = y - s · Q (Qᵀ y)`, with a scale for each layer and
`Q` of shape `[5120, 2]`. The projection is linear. Thus it gives the same
result on a TP partial (before the all-reduce) as on the reduced vector.

## Run

```sh
export VLLM_DS_ABLIT=/ablit/abliteration-edit.bin
vllm serve /models/DeepSeek-V4.1-Flash-1017 --tensor-parallel-size 2
```

| Variable | Values |
|----------|--------|
| `VLLM_DS_ABLIT` | Path of the edit file. Unset, empty or `0` turns the edit off. |
| `VLLM_DS_ABLIT_SCALE` | Multiplier for every scale, above 0 and at most 16. Default 1. |
