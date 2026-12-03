"""Explicit framework factory for this VLA-JEPA adaptation fork."""
from starVLA.model.tools import FRAMEWORK_REGISTRY

def build_framework(cfg):
    if cfg.framework.name != "VLA_JEPA":
        raise ValueError("This fork trains VLA_JEPA only")
    from .VLA_JEPA import VLA_JEPA
    return VLA_JEPA(cfg)

__all__ = ["build_framework", "FRAMEWORK_REGISTRY"]
