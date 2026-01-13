# BioPathNet package initialization
# Expose key modules for easy import

from . import dataset
from . import layer
from . import model
from . import task
from . import util

__all__ = [
    "dataset",
    "layer", 
    "model",
    "task",
    "util",
]

# EC evaluation metrics (optional)
try:
    from .ec_evaluation import ECMetrics  # noqa: F401
    __all__.extend([
        "ec_evaluation",
        "ECMetrics",
    ])
except ImportError:
    pass
