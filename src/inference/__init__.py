# Inference package. Imports are lazy so ``python -m src.inference.denoise`` runs cleanly.

__all__ = ['Denoiser', 'StreamingDenoiser']


def __getattr__(name):
    if name in __all__:
        from . import denoise
        return getattr(denoise, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
