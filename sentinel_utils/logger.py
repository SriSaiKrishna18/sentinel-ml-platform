"""
Sentinel ML Platform - Logging Utility
=======================================
Centralized logging configuration with file rotation.
"""

import os
import logging
from logging.handlers import RotatingFileHandler
from config import get_config


def setup_logger(name: str = 'sentinel_ml') -> logging.Logger:
    """
    Set up and configure the application logger.
    
    Args:
        name: Logger name (default: 'sentinel_ml')
        
    Returns:
        Configured logger instance
    """
    config = get_config()
    logger = logging.getLogger(name)
    
    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger
    
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Create formatters
    formatter = logging.Formatter(config.LOG_FORMAT)
    
    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File Handler with rotation
    log_dir = os.path.dirname(config.LOG_FILE)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    
    file_handler = RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=config.LOG_MAX_BYTES,
        backupCount=config.LOG_BACKUP_COUNT
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


# Create default logger instance
logger = setup_logger()


def log_prediction(vertical: str, result: str, confidence: float = None, 
                   processing_time: float = None) -> None:
    """
    Log a prediction event with structured data.
    
    Args:
        vertical: ML vertical/domain
        result: Prediction result
        confidence: Optional confidence score
        processing_time: Optional processing time in seconds
    """
    log_data = {
        'event': 'prediction',
        'vertical': vertical,
        'result': result,
    }
    if confidence is not None:
        log_data['confidence'] = f"{confidence:.4f}"
    if processing_time is not None:
        log_data['processing_time_ms'] = f"{processing_time * 1000:.2f}"
    
    logger.info(f"PREDICTION: {log_data}")


def log_error(error: Exception, context: str = None) -> None:
    """
    Log an error with optional context.
    
    Args:
        error: Exception instance
        context: Optional context description
    """
    error_msg = f"ERROR: {type(error).__name__}: {str(error)}"
    if context:
        error_msg = f"[{context}] {error_msg}"
    logger.error(error_msg, exc_info=True)


def log_api_request(endpoint: str, method: str, ip_address: str = None) -> None:
    """
    Log an API request.
    
    Args:
        endpoint: API endpoint path
        method: HTTP method
        ip_address: Client IP address
    """
    logger.info(f"API_REQUEST: {method} {endpoint} from {ip_address or 'unknown'}")
