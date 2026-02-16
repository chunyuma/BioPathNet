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

# EC-specific modules (for EC data integration)
try:
    from . import ec_dataset
    from . import ec_task
    from . import ec_model
    from . import ec_directed
    __all__.extend([
        "ec_dataset",
        "ec_task",
        "ec_model",
        "ec_directed",
    ])
except ImportError as e:
    import warnings
    warnings.warn(f"EC modules not available: {e}")

# EC evaluation metrics (optional)
try:
    from .ec_evaluation import ECMetrics  # noqa: F401
    __all__.extend([
        "ec_evaluation",
        "ECMetrics",
    ])
except ImportError:
    pass
