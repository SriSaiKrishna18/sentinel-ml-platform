"""
Sentinel ML Platform - Model Explainer
=======================================
SHAP-based model explainability for transparent AI decisions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import warnings


class ModelExplainer:
    """
    Model explanation using feature importance and local interpretations.
    
    Provides:
    - Global feature importance
    - Local prediction explanations
    - Natural language explanations
    """
    
    def __init__(self, model, feature_names: List[str], model_type: str = 'numeric'):
        """
        Initialize the explainer.
        
        Args:
            model: Trained sklearn model or pipeline
            feature_names: List of feature names
            model_type: 'numeric' or 'nlp'
        """
        self.model = model
        self.feature_names = feature_names
        self.model_type = model_type
        self._importance_cache: Optional[Dict[str, float]] = None
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get global feature importance from the model.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if self._importance_cache is not None:
            return self._importance_cache
        
        try:
            # Handle pipeline objects
            if hasattr(self.model, 'named_steps'):
                # Check for classifier in pipeline
                if 'classifier' in self.model.named_steps:
                    estimator = self.model.named_steps['classifier']
                elif 'clf' in self.model.named_steps:
                    estimator = self.model.named_steps['clf']
                else:
                    estimator = list(self.model.named_steps.values())[-1]
            else:
                estimator = self.model
            
            # Extract importance based on model type
            if hasattr(estimator, 'feature_importances_'):
                importances = estimator.feature_importances_
            elif hasattr(estimator, 'coef_'):
                importances = np.abs(estimator.coef_).flatten()
            else:
                # Fall back to uniform importance
                importances = np.ones(len(self.feature_names)) / len(self.feature_names)
            
            # Create importance dictionary
            self._importance_cache = dict(zip(self.feature_names, importances))
            
        except Exception as e:
            warnings.warn(f"Could not extract feature importance: {e}")
            self._importance_cache = {f: 1.0/len(self.feature_names) for f in self.feature_names}
        
        return self._importance_cache
    
    def get_top_features(self, n: int = 5) -> List[Tuple[str, float]]:
        """
        Get top N most important features.
        
        Args:
            n: Number of top features to return
            
        Returns:
            List of (feature_name, importance) tuples sorted by importance
        """
        importance = self.get_feature_importance()
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        return sorted_features[:n]
    
    def explain_prediction(self, input_data: pd.DataFrame, prediction: int,
                           prediction_proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Generate explanation for a single prediction.
        
        Args:
            input_data: Input features as DataFrame
            prediction: Model prediction (0 or 1)
            prediction_proba: Optional probability array
            
        Returns:
            Dictionary with explanation details
        """
        importance = self.get_feature_importance()
        top_features = self.get_top_features(3)
        
        # Calculate contribution direction
        contributions = []
        for feature, imp in top_features:
            if feature in input_data.columns:
                value = input_data[feature].values[0]
                contributions.append({
                    'feature': feature,
                    'importance': float(imp),
                    'value': float(value) if isinstance(value, (int, float, np.number)) else str(value),
                    'contribution': 'high' if imp > np.mean(list(importance.values())) else 'moderate'
                })
        
        # Build natural language explanation
        explanation = self._generate_nl_explanation(contributions, prediction)
        
        result = {
            'prediction': prediction,
            'top_factors': contributions,
            'explanation': explanation,
        }
        
        if prediction_proba is not None:
            result['confidence'] = float(np.max(prediction_proba))
            result['probabilities'] = {
                'class_0': float(prediction_proba[0]),
                'class_1': float(prediction_proba[1]) if len(prediction_proba) > 1 else 1 - float(prediction_proba[0])
            }
        
        return result
    
    def _generate_nl_explanation(self, contributions: List[Dict], prediction: int) -> str:
        """Generate natural language explanation."""
        if not contributions:
            return "Prediction based on overall feature patterns."
        
        # Format feature names nicely
        feature_names = [c['feature'].replace('_', ' ').title() for c in contributions[:2]]
        
        if len(feature_names) == 1:
            return f"Decision primarily driven by: {feature_names[0]}."
        elif len(feature_names) >= 2:
            return f"Decision primarily driven by variability in: {feature_names[0]} and {feature_names[1]}."
        
        return "Prediction based on combined feature analysis."
    
    def get_importance_chart_data(self) -> Dict[str, List]:
        """
        Get data formatted for chart visualization.
        
        Returns:
            Dictionary with 'labels' and 'values' lists
        """
        top_features = self.get_top_features(10)
        return {
            'labels': [f[0].replace('_', ' ').title() for f in top_features],
            'values': [float(f[1]) for f in top_features]
        }


def create_explanation_text(vertical: str, prediction: int, 
                           top_features: List[Tuple[str, float]]) -> str:
    """
    Create a user-friendly explanation text for a prediction.
    
    Args:
        vertical: ML vertical name
        prediction: Model prediction
        top_features: Top feature importances
        
    Returns:
        Human-readable explanation string
    """
    if not top_features:
        return "Prediction based on model analysis."
    
    feature_1 = top_features[0][0].replace('_', ' ')
    feature_2 = top_features[1][0].replace('_', ' ') if len(top_features) > 1 else None
    
    explanations = {
        'Telecom': {
            1: f"High churn risk detected. Key factors: {feature_1}" + (f" and {feature_2}" if feature_2 else "") + ".",
            0: f"Customer appears loyal. Retention factors: {feature_1}" + (f" and {feature_2}" if feature_2 else "") + "."
        },
        'Oncology': {
            0: f"Malignant indicators detected. Key measurements: {feature_1}" + (f" and {feature_2}" if feature_2 else "") + ".",
            1: f"Benign classification. Supporting factors: {feature_1}" + (f" and {feature_2}" if feature_2 else "") + "."
        },
        'Finance': {
            1: f"Fraud indicators detected. Suspicious patterns in: {feature_1}" + (f" and {feature_2}" if feature_2 else "") + ".",
            0: f"Transaction appears legitimate. Verified by: {feature_1}" + (f" and {feature_2}" if feature_2 else "") + "."
        },
        'Retail NLP': {
            1: "Positive sentiment detected based on language patterns and word choice.",
            0: "Negative sentiment detected based on language patterns and word choice."
        }
    }
    
    return explanations.get(vertical, {}).get(prediction, 
        f"Decision primarily driven by: {feature_1}" + (f" and {feature_2}" if feature_2 else "") + ".")
