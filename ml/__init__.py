"""
Sentinel ML Platform - ML Package
==================================
Machine learning modules for preprocessing, training, and explainability.
"""

from ml.preprocessor import (
    DataPreprocessor,
    prepare_telecom_data,
    prepare_fraud_data,
    create_train_test_split
)
from ml.explainer import (
    ModelExplainer,
    create_explanation_text
)

__all__ = [
    # Preprocessor
    'DataPreprocessor',
    'prepare_telecom_data',
    'prepare_fraud_data',
    'create_train_test_split',
    
    # Explainer
    'ModelExplainer',
    'create_explanation_text',
]
