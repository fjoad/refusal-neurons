"""Registry: model tag -> (module in multi/backends/, class). Modules are imported only when used (envs differ)."""
import importlib

BACKENDS = {
    "qwen25omni7b": ("qwen25omni", "Qwen25Omni"),
    "qwen25omni3b": ("qwen25omni", "Qwen25Omni3B"),
    "voxtral": ("voxtral", "Voxtral"),
    "gemma3n": ("gemma3n", "Gemma3n"),
    "minicpmo45": ("minicpmo45", "MiniCPMo45"),
    "kimiaudio": ("kimiaudio", "KimiAudio"),
    "phi4mm": ("phi4mm", "Phi4MM"),
    "qwen3omni": ("qwen3omni", "Qwen3Omni"),
}


_CACHE = {}


def get(tag):
    """One backend instance per tag per process, so a loaded model is reused across steps."""
    if tag not in _CACHE:
        mod, cls = BACKENDS[tag]
        _CACHE[tag] = getattr(importlib.import_module(f"backends.{mod}"), cls)()
    return _CACHE[tag]
