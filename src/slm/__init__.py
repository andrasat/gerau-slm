"""Tiny bilingual (English + Indonesian) cooking SLM package.

Step 0 skeleton: metadata plus the named model configs and parameter counters.
"""

from slm.config import ModelConfig, dense_large, dense_small, routed

__version__ = "0.1.0"

__all__ = ["__version__", "ModelConfig", "dense_small", "dense_large", "routed"]
