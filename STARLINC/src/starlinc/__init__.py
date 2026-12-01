"""Public API for STARLINC."""

from .inference import STARLINCPipeline
from .models import TrailClassifier, UNetSmall
from .synthetic import inject_trail

__all__ = ["STARLINCPipeline", "TrailClassifier", "UNetSmall", "inject_trail"]
__version__ = "0.1.0"
