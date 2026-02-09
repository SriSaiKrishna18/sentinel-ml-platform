"""
Sentinel ML Platform - Data Preprocessor
=========================================
Centralized data preprocessing pipeline for all ML verticals.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    """
    Unified data preprocessing class for all ML verticals.
    
    Handles:
    - Missing value imputation
    - Categorical encoding
    - Feature scaling
    - Data validation
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_stats: Dict[str, Dict] = {}
        self._is_fitted = False
    
    def fit(self, X: pd.DataFrame, categorical_columns: List[str] = None) -> 'DataPreprocessor':
        """
        Fit the preprocessor on training data.
        
        Args:
            X: Training feature DataFrame
            categorical_columns: List of categorical column names
            
        Returns:
            self for method chaining
        """
        categorical_columns = categorical_columns or []
        
        # Store feature statistics
        for col in X.columns:
            self.feature_stats[col] = {
                'mean': X[col].mean() if X[col].dtype in ['int64', 'float64'] else None,
                'std': X[col].std() if X[col].dtype in ['int64', 'float64'] else None,
                'min': X[col].min() if X[col].dtype in ['int64', 'float64'] else None,
                'max': X[col].max() if X[col].dtype in ['int64', 'float64'] else None,
            }
        
        # Fit label encoders for categorical columns
        for col in categorical_columns:
            if col in X.columns:
                self.label_encoders[col] = LabelEncoder()
                self.label_encoders[col].fit(X[col].astype(str))
        
        # Get numeric columns and fit scaler
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            self.scaler.fit(X[numeric_cols])
        
        self._is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessor.
        
        Args:
            X: Feature DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self._is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming data")
        
        X_transformed = X.copy()
        
        # Handle missing values
        X_transformed = self._impute_missing(X_transformed)
        
        # Encode categorical columns
        for col, encoder in self.label_encoders.items():
            if col in X_transformed.columns:
                X_transformed[col] = encoder.transform(X_transformed[col].astype(str))
        
        # Scale numeric columns
        numeric_cols = X_transformed.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols and hasattr(self.scaler, 'mean_'):
            X_transformed[numeric_cols] = self.scaler.transform(X_transformed[numeric_cols])
        
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame, categorical_columns: List[str] = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(X, categorical_columns).transform(X)
    
    def _impute_missing(self, X: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values using mean/mode strategy."""
        X_imputed = X.copy()
        
        for col in X_imputed.columns:
            if X_imputed[col].isnull().any():
                if X_imputed[col].dtype in ['int64', 'float64']:
                    # Impute numeric with mean
                    fill_value = self.feature_stats.get(col, {}).get('mean', 0)
                    X_imputed[col] = X_imputed[col].fillna(fill_value)
                else:
                    # Impute categorical with mode
                    X_imputed[col] = X_imputed[col].fillna(X_imputed[col].mode().iloc[0] if len(X_imputed[col].mode()) > 0 else 'Unknown')
        
        return X_imputed
    
    def get_feature_importance_context(self) -> Dict[str, Dict]:
        """Return feature statistics for context in explanations."""
        return self.feature_stats


def prepare_telecom_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, LabelEncoder]:
    """
    Prepare telecom churn data for training.
    
    Args:
        df: Raw telecom DataFrame
        
    Returns:
        Tuple of (features, target, state_encoder)
    """
    df_processed = df.copy()
    
    # Drop identifier column
    if 'phone number' in df_processed.columns:
        df_processed.drop('phone number', axis=1, inplace=True)
    
    # Encode state
    state_encoder = LabelEncoder()
    df_processed['state'] = state_encoder.fit_transform(df_processed['state'])
    
    # Convert yes/no to binary
    for col in ['international plan', 'voice mail plan']:
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].map({'yes': 1, 'no': 0})
    
    # Convert boolean churn to int
    df_processed['churn'] = df_processed['churn'].astype(int)
    
    # Split features and target
    X = df_processed.drop('churn', axis=1)
    y = df_processed['churn']
    
    return X, y, state_encoder


def prepare_fraud_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare fraud detection data for training.
    
    Args:
        df: Raw fraud DataFrame
        
    Returns:
        Tuple of (features, target)
    """
    df_processed = df.copy()
    
    # Target column can be 'Class', 'is_fraud', 'fraud', etc.
    target_candidates = ['Class', 'is_fraud', 'fraud', 'isFraud', 'target']
    target_col = None
    
    for col in target_candidates:
        if col in df_processed.columns:
            target_col = col
            break
    
    if target_col is None:
        raise ValueError(f"Could not find target column. Expected one of: {target_candidates}")
    
    # Extract features and target
    y = df_processed[target_col]
    X = df_processed.drop(target_col, axis=1)
    
    # Remove any non-numeric columns
    X = X.select_dtypes(include=[np.number])
    
    return X, y


def create_train_test_split(X: pd.DataFrame, y: pd.Series, 
                            test_size: float = 0.2, 
                            stratify: bool = True,
                            random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Create stratified train/test split.
    
    Args:
        X: Feature DataFrame
        y: Target Series
        test_size: Proportion for test set
        stratify: Whether to stratify based on target
        random_state: Random seed
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    return train_test_split(
        X, y, 
        test_size=test_size, 
        stratify=y if stratify else None,
        random_state=random_state
    )
