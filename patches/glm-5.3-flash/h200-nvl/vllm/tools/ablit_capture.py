"""vLLM general plugin: record each decoder layer's token-mixer input.

The plugin records the input at the last prompt token. It supports Qwen4ExpDecoderLayer
and Glm5NextDecoderLayer, and is active only when ABLIT_CAPTURE_DIR is set. Recording
starts when the file ``enable`` exists in that directory, so the engine's startup
profiling runs are not recorded. Each prefill forward of a single prompt writes
``<n>.npy`` with shape (layers, hidden), float32. Only tensor-parallel rank 0 writes;
the mixer input is replicated across ranks. Run the engine with one sequence at a time,
eager mode and no prefix caching, so one forward is one whole prompt.
"""

from __future__ import annotations

import importlib
import inspect
import os
from pathlib import Path
from typing import Any

_MARK = "_ablit_capture_patched"
_TARGETS = (
    ("vllm.models.qwen4_exp.nvidia.model", "Qwen4ExpDecoderLayer"),
    ("vllm.models.glm5next.common.model", "Glm5NextDecoderLayer"),
)


class _Recorder:
    def __init__(self, out: Path, layers: int) -> None:
        self.out = out
        self.enable = out / "enable"
        self.layers = layers
        self.rows: dict[int, Any] = {}
        self.count = 0

    def record(self, layer: int, hidden) -> None:
        if hidden.shape[0] < 2 or not self.enable.exists():
            return
        self.rows[layer] = hidden[-1].float().cpu().numpy()
        if layer == self.layers - 1:
            import numpy as np

            if len(self.rows) != self.layers:
                raise RuntimeError(
                    f"capture: {len(self.rows)} of {self.layers} layers recorded"
                )
            stacked = np.stack([self.rows[i] for i in range(self.layers)])
            # The driver polls for the final name, so it must never see a partial file.
            tmp = self.out / f"{self.count:06d}.tmp.npy"
            np.save(tmp, stacked)
            os.replace(tmp, self.out / f"{self.count:06d}.npy")
            self.count += 1
            self.rows.clear()


def _is_rank0() -> bool:
    import torch.distributed as dist  # type: ignore[import-not-found]

    return not dist.is_initialized() or dist.get_rank() == 0


def _patch(cls, out: str, state: dict[str, _Recorder]) -> None:
    if getattr(cls, _MARK, False):
        return
    orig_init = cls.__init__
    sig = inspect.signature(orig_init)

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        bound = sig.bind(self, *a, **k).arguments
        prefix = bound.get("prefix", "")
        if getattr(self, "is_mtp_layer", False) or "mtp" in prefix.split("."):
            return
        if not _is_rank0():
            return
        cfg = bound["vllm_config"].model_config.hf_text_config
        rec = state.setdefault("rec", _Recorder(Path(out), cfg.num_hidden_layers))
        is_gdn = getattr(self, "layer_type", None) == "linear_attention"
        mixer = self.linear_attn if is_gdn else self.self_attn
        orig_forward = mixer.forward
        idx = self.layer_idx

        def forward(*args, **kwargs):
            hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            rec.record(idx, hidden)
            return orig_forward(*args, **kwargs)

        mixer.forward = forward

    cls.__init__ = __init__
    setattr(cls, _MARK, True)


def register() -> None:
    """Patch every supported decoder layer class to record its mixer input."""
    out = os.environ.get("ABLIT_CAPTURE_DIR", "").strip()
    if not out:
        return
    state: dict[str, _Recorder] = {}
    patched = []
    for module_name, class_name in _TARGETS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, class_name, None)
        if cls is not None:
            _patch(cls, out, state)
            patched.append(class_name)
    if not patched:
        raise RuntimeError("capture: no supported decoder layer class found")
    print(f"capture: pid={os.getpid()} dir={out} patched={patched}", flush=True)
