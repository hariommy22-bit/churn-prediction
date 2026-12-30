"""churn-prediction: an end-to-end customer churn pipeline with no dependencies."""

from .model import ChurnModel, evaluate

__all__ = ["ChurnModel", "evaluate"]
__version__ = "1.0.0"
