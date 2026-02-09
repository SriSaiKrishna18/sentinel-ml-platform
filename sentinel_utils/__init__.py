"""
Sentinel ML Platform - Utils Package
=====================================
Utility modules for logging, validation, and exception handling.
"""

# Import exceptions (no external dependencies)
from utils.exceptions import (
    SentinelMLException,
    ValidationError,
    ModelNotFoundError,
    PredictionError,
    BatchProcessingError,
    ConfigurationError,
    RateLimitExceededError,
    DatabaseError
)

__all__ = [
    # Exceptions
    'SentinelMLException',
    'ValidationError',
    'ModelNotFoundError',
    'PredictionError',
    'BatchProcessingError',
    'ConfigurationError',
    'RateLimitExceededError',
    'DatabaseError',
]

