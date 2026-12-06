"""Wrap the token-mixer and MLP submodules of Qwen3.5, Qwen4 and GLM-5.3 decoder layers.

Qwen4 (vllm/models/qwen4_exp/nvidia/model.py, Qwen4ExpDecoderLayer) feeds attn_out and
mlp_out to the hyper-connection combine, so editing those submodule outputs is the same
"after projection, before residual" point. At TP=1 the MoE block returns a deferred
GatedSharedMoEOutput (routed + sigmoid(shared_gate) * shared); the projection is linear,
so editing routed and shared gives the edited sum.

GLM-5.3-Flash (vllm/models/glm5next/common/model.py, Glm5NextDecoderLayer) passes
the self_attn output (MLA or KDA) and the mlp output to hc_fused_post_pre / hc_post,
the same point. Its MTP layer sets is_mtp_layer instead of an "mtp" prefix segment.

vLLM v0.34 has two Qwen3.5 implementations. The registry serves CUDA from
vllm/models/qwen3_5/nvidia/model.py; other platforms keep
vllm/model_executor/models/qwen3_5.py. Both decoder layers produce the mixer output
and the MLP output before the residual add, which the next fused norm takes:
  nvidia: hs = self.linear_attn.forward_cuda(hs, ...) | self.self_attn(...)
          ... post_attention_layernorm.forward_fused(hs, residual, ...)
          hs = self.mlp(...)
  legacy: hs = self.linear_attn(hs) | self.self_attn(hs, positions)
          ... post_attention_layernorm(hs, residual)
          hs = self.mlp(hs)
The nvidia layer calls the linear-attention forward_cuda directly, so that is the
method wrapped there; its forward() calls a method bound at init, so wrapping both
never applies the edit twice. The edit is linear, so a deferred tensor-parallel
all-reduce after it gives the same result. The MTP head builds the same layer
class with prefix "...mtp.layers.N"; it is skipped unless VLLM_ABLIT_MTP_SCALE > 0,
which edits both of its sites at that scale (the file has no MTP entry).
"""

from __future__ import annotations

import importlib
import inspect
import logging
from collections.abc import Callable
from typing import Any

import torch  # type: ignore[import-not-found]

from .edit import SITE_MIXER, SITE_MLP, AblitEdit, AblitSite

logger = logging.getLogger("vllm_ablit")

_MARK = "_vllm_ablit_patched"

# Module path of each Qwen3.5 decoder layer and the linear-attention method it calls.
_TARGETS = (
    ("vllm.models.qwen3_5.nvidia.model", "Qwen3_5DecoderLayer", "forward_cuda"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5DecoderLayer", "forward"),
    ("vllm.models.qwen4_exp.nvidia.model", "Qwen4ExpDecoderLayer", "forward"),
    ("vllm.models.glm5next.common.model", "Glm5NextDecoderLayer", "forward"),
)

# Layer flags that move the residual add or shard tokens; the edit assumes neither.
_UNSUPPORTED_FLAGS = (
    "use_attn_reduce_scatter_for_moe",
    "use_hc_sequence_parallel",
    "use_sequence_parallel",
    "is_sequence_parallel",
)


def is_mtp_prefix(prefix: str) -> bool:
    return "mtp" in prefix.split(".")


def _apply_site(site: AblitSite, out):
    if isinstance(out, torch.Tensor):
        return site(out)
    if type(out).__name__ == "GatedSharedMoEOutput":
        moe: Any = out
        return type(moe)(
            routed=site(moe.routed),
            shared=site(moe.shared),
            shared_gate=moe.shared_gate,
        )
    raise TypeError(f"ablit: cannot edit block output of type {type(out).__name__}")


def _wrap(module: torch.nn.Module, site: AblitSite, method: str = "forward") -> None:
    orig: Callable = getattr(module, method)
    module.add_module("ablit", site)

    def wrapped(*args, **kwargs):
        return _apply_site(site, orig(*args, **kwargs))

    setattr(module, method, wrapped)


def apply_to_layer(
    layer: torch.nn.Module,
    prefix: str,
    edit: AblitEdit,
    gdn_method: str = "forward",
    mtp_scale: float = 0.0,
) -> list[int]:
    """Install the edit on one decoder layer. Returns the active site list."""
    mtp = bool(getattr(layer, "is_mtp_layer", False)) or is_mtp_prefix(prefix)
    if mtp and mtp_scale == 0.0:
        return []
    idx = layer.layer_idx
    if not mtp and idx >= edit.layers:
        raise ValueError(f"ablit file has {edit.layers} layers, model layer {idx}")
    for flag in _UNSUPPORTED_FLAGS:
        if getattr(layer, flag, False):
            raise RuntimeError(f"ablit: layer flag {flag} is unsupported")
    # The file has no MTP entry; the draft head reads the last layer's output.
    basis = edit.basis(edit.layers - 1 if mtp else idx)
    device = torch.get_default_device()
    is_gdn = getattr(layer, "layer_type", None) == "linear_attention"
    mixer = layer.linear_attn if is_gdn else layer.self_attn
    sites = (
        (SITE_MIXER, mixer, gdn_method if is_gdn else "forward"),
        (SITE_MLP, layer.mlp, "forward"),
    )
    active = []
    for site_id, mod, method in sites:
        s = mtp_scale if mtp else edit.scale(idx, site_id)
        if s == 0.0:
            continue
        _wrap(mod, AblitSite(basis, s, device, torch.get_default_dtype()), method)
        active.append(site_id)
    return active


def _patch_class(cls, edit: AblitEdit, gdn_method: str, mtp_scale: float) -> None:
    if getattr(cls, _MARK, False):
        return
    orig_init = cls.__init__
    sig = inspect.signature(orig_init)

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        bound = sig.bind(self, *a, **k).arguments
        vllm_config = bound["vllm_config"]
        prefix = bound.get("prefix", "")
        hidden = vllm_config.model_config.hf_text_config.hidden_size
        if hidden != edit.hidden:
            raise ValueError(f"ablit hidden {edit.hidden} != model hidden {hidden}")
        n = vllm_config.model_config.hf_text_config.num_hidden_layers
        if edit.layers != n:
            raise ValueError(f"ablit layers {edit.layers} != model layers {n}")
        apply_to_layer(self, prefix, edit, gdn_method, mtp_scale)

    cls.__init__ = __init__
    setattr(cls, _MARK, True)


def install(edit: AblitEdit, mtp_scale: float = 0.0) -> None:
    patched = []
    for module_name, class_name, gdn_method in _TARGETS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, class_name, None)
        if cls is None:
            continue
        _patch_class(cls, edit, gdn_method, mtp_scale)
        patched.append(f"{module_name}.{class_name}")
    if not patched:
        raise RuntimeError("ablit: no supported decoder layer class found to patch")
    print(f"vllm_ablit: patched {patched}", flush=True)
