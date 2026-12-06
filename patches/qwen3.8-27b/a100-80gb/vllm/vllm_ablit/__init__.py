"""vLLM general plugin: live abliteration. See README.md."""

import logging
import os

from .edit import env_file, env_mtp_scale, env_scale, load_edit

logger = logging.getLogger("vllm_ablit")


def register() -> None:
    path = env_file()
    if path is None:
        return
    scale = env_scale()
    edit = load_edit(path, scale)
    from .patch import install

    mtp_scale = env_mtp_scale()
    install(edit, mtp_scale)
    print(
        f"vllm_ablit: pid={os.getpid()} file={path} scale={scale} "
        f"active_sites={edit.active_sites()}/{edit.layers * 2} mtp_scale={mtp_scale}",
        flush=True,
    )
