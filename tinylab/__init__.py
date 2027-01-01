"""TinyLab: 25 pure synthetic scientific worlds for evaluating active agentic vision."""
from __future__ import annotations

from tinylab.worlds import (
    COHORT_MAP,
    DISCIPLINE_MAP,
    FAMILIES,
    REGISTRY,
    TITLE_MAP,
    generate,
    instruction,
    render,
    verify,
)

__version__ = "1.0.0"

__all__ = [
    "COHORT_MAP",
    "DISCIPLINE_MAP",
    "FAMILIES",
    "REGISTRY",
    "TITLE_MAP",
    "__version__",
    "generate",
    "instruction",
    "render",
    "verify",
]
