"""
Sentinel ML Platform - Custom Exceptions
=========================================
Centralized exception handling for clean error management.
"""


class SentinelMLException(Exception):
    """Base exception for Sentinel ML Platform."""
    
    def __init__(self, message: str, status_code: int = 500, payload: dict = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.payload = payload
    
    def to_dict(self) -> dict:
        """Convert exception to dictionary for JSON response."""
        rv = dict(self.payload or ())
        rv['error'] = True
        rv['message'] = self.message
        rv['status_code'] = self.status_code
        return rv


class ValidationError(SentinelMLException):
    """Raised when input validation fails."""
    
    def __init__(self, message: str, field: str = None):
        super().__init__(message, status_code=400)
        self.field = field
        if field:
            self.payload = {'field': field}


class ModelNotFoundError(SentinelMLException):
    """Raised when a model cannot be found or loaded."""
    
    def __init__(self, vertical: str):
        message = f"Model for vertical '{vertical}' not found or failed to load"
        super().__init__(message, status_code=404)
        self.payload = {'vertical': vertical}


class PredictionError(SentinelMLException):
    """Raised when prediction fails."""
    
    def __init__(self, message: str, vertical: str = None):
        super().__init__(message, status_code=500)
        if vertical:
            self.payload = {'vertical': vertical}


class BatchProcessingError(SentinelMLException):
    """Raised when batch processing fails."""
    
    def __init__(self, message: str, row_number: int = None):
        super().__init__(message, status_code=400)
        if row_number:
            self.payload = {'row_number': row_number}


class ConfigurationError(SentinelMLException):
    """Raised when configuration is invalid or missing."""
    
    def __init__(self, message: str):
        super().__init__(message, status_code=500)


class RateLimitExceededError(SentinelMLException):
    """Raised when rate limit is exceeded."""
    
    def __init__(self):
        message = "Rate limit exceeded. Please try again later."
        super().__init__(message, status_code=429)


class DatabaseError(SentinelMLException):
    """Raised when database operation fails."""
    
    def __init__(self, message: str = "Database operation failed"):
        super().__init__(message, status_code=500)
