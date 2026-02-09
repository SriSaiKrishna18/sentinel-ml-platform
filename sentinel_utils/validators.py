"""
Sentinel ML Platform - Input Validators
========================================
Comprehensive input validation for all ML verticals.
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from utils.exceptions import ValidationError


# Valid US state codes
VALID_STATES = [
    'AK', 'AL', 'AR', 'AZ', 'CA', 'CO', 'CT', 'DC', 'DE', 'FL', 'GA', 
    'HI', 'IA', 'ID', 'IL', 'IN', 'KS', 'KY', 'LA', 'MA', 'MD', 'ME', 
    'MI', 'MN', 'MO', 'MS', 'MT', 'NC', 'ND', 'NE', 'NH', 'NJ', 'NM', 
    'NV', 'NY', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC', 'SD', 'TN', 'TX', 
    'UT', 'VA', 'VT', 'WA', 'WI', 'WV', 'WY'
]

# Feature ranges for validation (min, max)
TELECOM_FEATURE_RANGES = {
    'account length': (0, 500),
    'area code': (100, 999),
    'number vmail messages': (0, 100),
    'total day minutes': (0, 500),
    'total day calls': (0, 200),
    'total day charge': (0, 100),
    'total eve minutes': (0, 500),
    'total eve calls': (0, 200),
    'total eve charge': (0, 50),
    'total night minutes': (0, 500),
    'total night calls': (0, 200),
    'total night charge': (0, 50),
    'total intl minutes': (0, 100),
    'total intl calls': (0, 50),
    'total intl charge': (0, 20),
    'customer service calls': (0, 20),
}

FINANCE_FEATURE_RANGES = {
    'Amt': (-10000, 50000),
    'Location_Score': (-5, 5),
    'Device_ID': (-1000, 1000),
    'Time_Delta': (-5, 5),
    'History_Score': (-5, 5),
    'Verify_Attempts': (-5, 10),
}

ONCOLOGY_FEATURE_RANGES = {
    'mean radius': (5, 30),
    'mean texture': (5, 50),
    'mean perimeter': (40, 200),
    'mean area': (100, 3000),
    'mean smoothness': (0.05, 0.2),
    'mean compactness': (0, 0.5),
    'mean concavity': (0, 0.5),
    'mean concave points': (0, 0.3),
    'mean symmetry': (0.1, 0.4),
    'mean fractal dimension': (0.04, 0.1),
}


def validate_required(value: Any, field_name: str) -> Any:
    """Validate that a required field is not empty."""
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValidationError(f"Field '{field_name}' is required", field=field_name)
    return value


def validate_numeric(value: Any, field_name: str, 
                     min_val: float = None, max_val: float = None) -> float:
    """Validate and convert a numeric field."""
    try:
        num_value = float(value)
    except (ValueError, TypeError):
        raise ValidationError(
            f"Field '{field_name}' must be a valid number", 
            field=field_name
        )
    
    if min_val is not None and num_value < min_val:
        raise ValidationError(
            f"Field '{field_name}' must be at least {min_val}", 
            field=field_name
        )
    
    if max_val is not None and num_value > max_val:
        raise ValidationError(
            f"Field '{field_name}' must be at most {max_val}", 
            field=field_name
        )
    
    return num_value


def validate_state(value: str) -> str:
    """Validate US state code."""
    if not value or not isinstance(value, str):
        raise ValidationError("State is required", field="state")
    
    state_upper = value.strip().upper()
    if state_upper not in VALID_STATES:
        raise ValidationError(
            f"Invalid state code. Valid codes: {', '.join(VALID_STATES[:10])}...", 
            field="state"
        )
    return state_upper


def validate_plan_option(value: Any, field_name: str) -> int:
    """Validate yes/no plan options."""
    if isinstance(value, (int, float)):
        return 1 if value else 0
    
    if isinstance(value, str):
        val_lower = value.strip().lower()
        if val_lower in ('yes', 'true', '1', 'y'):
            return 1
        elif val_lower in ('no', 'false', '0', 'n'):
            return 0
    
    raise ValidationError(
        f"Field '{field_name}' must be 'yes' or 'no'", 
        field=field_name
    )


def validate_text(value: str, field_name: str, 
                  min_length: int = 1, max_length: int = 5000) -> str:
    """Validate text field length."""
    if not isinstance(value, str):
        raise ValidationError(f"Field '{field_name}' must be text", field=field_name)
    
    text = value.strip()
    if len(text) < min_length:
        raise ValidationError(
            f"Field '{field_name}' must be at least {min_length} characters", 
            field=field_name
        )
    
    if len(text) > max_length:
        raise ValidationError(
            f"Field '{field_name}' must be at most {max_length} characters", 
            field=field_name
        )
    
    return text


def validate_telecom_input(form_data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate all telecom vertical inputs."""
    validated = {}
    
    # Validate state
    validated['state'] = validate_state(form_data.get('state', ''))
    
    # Validate plan options
    validated['international plan'] = validate_plan_option(
        form_data.get('international plan', 'no'), 'international plan'
    )
    validated['voice mail plan'] = validate_plan_option(
        form_data.get('voice mail plan', 'no'), 'voice mail plan'
    )
    
    # Validate numeric features with ranges
    for feature, (min_val, max_val) in TELECOM_FEATURE_RANGES.items():
        value = form_data.get(feature)
        if value is not None and str(value).strip():
            validated[feature] = validate_numeric(value, feature, min_val, max_val)
        else:
            validated[feature] = 0.0  # Default value
    
    return validated


def validate_finance_input(form_data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate all finance vertical inputs."""
    validated = {}
    
    for feature, (min_val, max_val) in FINANCE_FEATURE_RANGES.items():
        value = form_data.get(feature)
        validated[feature] = validate_numeric(
            validate_required(value, feature), 
            feature, min_val, max_val
        )
    
    return validated


def validate_oncology_input(form_data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate oncology vertical inputs (30 features)."""
    validated = {}
    
    # All 30 breast cancer features
    oncology_features = [
        'mean radius', 'mean texture', 'mean perimeter', 'mean area', 
        'mean smoothness', 'mean compactness', 'mean concavity', 
        'mean concave points', 'mean symmetry', 'mean fractal dimension',
        'radius error', 'texture error', 'perimeter error', 'area error',
        'smoothness error', 'compactness error', 'concavity error',
        'concave points error', 'symmetry error', 'fractal dimension error',
        'worst radius', 'worst texture', 'worst perimeter', 'worst area',
        'worst smoothness', 'worst compactness', 'worst concavity',
        'worst concave points', 'worst symmetry', 'worst fractal dimension'
    ]
    
    for feature in oncology_features:
        value = form_data.get(feature)
        validated[feature] = validate_numeric(
            validate_required(value, feature), feature
        )
    
    return validated


def validate_nlp_input(form_data: Dict[str, Any]) -> str:
    """Validate NLP vertical inputs."""
    text = form_data.get('review_text', '')
    return validate_text(text, 'review_text', min_length=2, max_length=5000)


def validate_vertical(vertical: str) -> str:
    """Validate vertical selection."""
    valid_verticals = ['Telecom', 'Oncology', 'Finance', 'Retail NLP']
    if vertical not in valid_verticals:
        raise ValidationError(
            f"Invalid vertical. Must be one of: {', '.join(valid_verticals)}", 
            field='vertical'
        )
    return vertical


def validate_batch_file(filename: str, allowed_extensions: List[str] = None) -> str:
    """Validate batch file extension."""
    if allowed_extensions is None:
        allowed_extensions = ['csv', 'xlsx']
    
    if not filename:
        raise ValidationError("No file uploaded", field="file")
    
    ext = filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed_extensions:
        raise ValidationError(
            f"Invalid file type. Allowed: {', '.join(allowed_extensions)}", 
            field="file"
        )
    
    return filename
