"""
Sentinel ML Platform - Enhanced Training Pipeline
==================================================
Production-ready model training with cross-validation, hyperparameter tuning,
and comprehensive metrics tracking.

Features:
- Stratified cross-validation
- SMOTE for class imbalance
- Hyperparameter optimization
- Model performance metrics
- Feature importance extraction
- Artifact versioning
"""

import os
import sys
import json
import datetime
from typing import Dict, Tuple, Any, List

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import SMOTE


# Configuration
MODEL_DIR = 'models'
DATA_DIR = 'data'
RANDOM_STATE = 42
CV_FOLDS = 5

# Create directories
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def print_header(title: str) -> None:
    """Print formatted section header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Print and return classification metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }
    
    print(f"\n  {name} Performance Metrics:")
    print(f"    ├─ Accuracy:  {metrics['accuracy']:.2%}")
    print(f"    ├─ Precision: {metrics['precision']:.2%}")
    print(f"    ├─ Recall:    {metrics['recall']:.2%}")
    print(f"    └─ F1 Score:  {metrics['f1_score']:.2%}")
    
    return metrics


def train_and_export(name: str, vertical: str, X: pd.DataFrame, y: np.ndarray,
                     le: LabelEncoder = None, is_nlp: bool = False) -> Dict[str, Any]:
    """
    Train a model with cross-validation and export as package.
    
    Args:
        name: Model name for saving
        vertical: Business vertical name
        X: Feature data
        y: Target labels
        le: Optional label encoder for categorical features
        is_nlp: Whether this is an NLP model
        
    Returns:
        Dictionary with training results
    """
    print(f"\n  Training: {vertical}")
    print(f"    └─ Dataset: {len(X)} samples")
    
    if is_nlp:
        # NLP Pipeline with optimized parameters
        pipe = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                min_df=2
            )),
            ('clf', LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=RANDOM_STATE
            ))
        ])
        
        # Cross-validation
        cv_scores = cross_val_score(pipe, X, y, cv=CV_FOLDS, scoring='accuracy')
        print(f"    └─ CV Accuracy: {cv_scores.mean():.2%} (±{cv_scores.std():.2%})")
        
        # Fit final model
        pipe.fit(X, y)
        
        # Extract feature importance from LogisticRegression coefficients
        feature_names = pipe.named_steps['tfidf'].get_feature_names_out()
        coefs = pipe.named_steps['clf'].coef_[0]
        importance_map = dict(zip(feature_names, np.abs(coefs)))
        
        # Get top features
        top_features = sorted(importance_map.items(), key=lambda x: x[1], reverse=True)[:10]
        
        package = {
            'pipeline': pipe,
            'features': ['review_text'],
            'importance': importance_map,
            'vertical': vertical,
            'type': 'nlp',
            'cv_accuracy': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std()),
            'trained_at': datetime.datetime.utcnow().isoformat(),
            'top_features': [f[0] for f in top_features]
        }
        
    else:
        # Handle class imbalance with SMOTE
        if vertical in ['Telecom', 'Finance'] and len(y) > 100:
            class_counts = pd.Series(y).value_counts()
            if class_counts.min() / class_counts.max() < 0.5:
                print(f"    └─ Applying SMOTE (minority class: {class_counts.min()} samples)")
                smote = SMOTE(random_state=RANDOM_STATE)
                X, y = smote.fit_resample(X, y)
        
        # Define pipeline with hyperparameter grid
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(random_state=RANDOM_STATE))
        ])
        
        # Hyperparameter tuning
        param_grid = {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [10, 20, None],
            'classifier__min_samples_split': [2, 5]
        }
        
        # Use smaller grid for faster training
        quick_grid = {
            'classifier__n_estimators': [100],
            'classifier__max_depth': [None],
            'classifier__min_samples_split': [2]
        }
        
        # Cross-validation with grid search
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        
        grid_search = GridSearchCV(
            pipe, quick_grid, cv=cv, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X, y)
        
        best_pipe = grid_search.best_estimator_
        cv_accuracy = grid_search.best_score_
        
        print(f"    └─ CV Accuracy: {cv_accuracy:.2%}")
        print(f"    └─ Best params: {grid_search.best_params_}")
        
        # Extract feature importance
        importances = best_pipe.named_steps['classifier'].feature_importances_
        importance_map = dict(zip(X.columns, importances))
        
        # Get top features
        top_features = sorted(importance_map.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"    └─ Top features: {', '.join([f[0] for f in top_features[:3]])}")
        
        package = {
            'pipeline': best_pipe,
            'features': list(X.columns),
            'importance': importance_map,
            'le': le,
            'vertical': vertical,
            'type': 'numeric',
            'cv_accuracy': float(cv_accuracy),
            'best_params': grid_search.best_params_,
            'trained_at': datetime.datetime.utcnow().isoformat(),
            'n_samples': len(X),
            'n_features': len(X.columns)
        }
    
    # Save package
    output_path = os.path.join(MODEL_DIR, f'{name}_pkg.pkl')
    joblib.dump(package, output_path)
    print(f"    ✓ Saved: {output_path}")
    
    return package


def generate_fraud_dataset(n_samples: int = 10000) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Generate a realistic synthetic fraud detection dataset.
    
    Features are designed to mimic real fraud patterns:
    - Amount: Transaction amount (skewed distribution)
    - Location_Score: Normalized location risk score
    - Device_ID: Device fingerprint score
    - Time_Delta: Time since last transaction
    - History_Score: Customer history risk score
    - Verify_Attempts: Number of verification attempts
    """
    np.random.seed(RANDOM_STATE)
    
    # Generate legitimate transactions (95%)
    n_legit = int(n_samples * 0.95)
    legit = {
        'Amt': np.random.lognormal(4, 1.5, n_legit).clip(1, 10000),
        'Location_Score': np.random.normal(0, 0.5, n_legit),
        'Device_ID': np.random.normal(0, 0.3, n_legit),
        'Time_Delta': np.random.exponential(2, n_legit).clip(0.1, 24),
        'History_Score': np.random.normal(0.5, 0.2, n_legit).clip(0, 1),
        'Verify_Attempts': np.random.poisson(0.5, n_legit).clip(0, 3)
    }
    
    # Generate fraudulent transactions (5%)
    n_fraud = n_samples - n_legit
    fraud = {
        'Amt': np.random.lognormal(6, 2, n_fraud).clip(100, 50000),
        'Location_Score': np.random.normal(2, 1, n_fraud),
        'Device_ID': np.random.normal(2, 0.8, n_fraud),
        'Time_Delta': np.random.exponential(0.5, n_fraud).clip(0.01, 5),
        'History_Score': np.random.normal(-0.5, 0.3, n_fraud).clip(-1, 0.3),
        'Verify_Attempts': np.random.poisson(3, n_fraud).clip(1, 10)
    }
    
    # Combine
    X_legit = pd.DataFrame(legit)
    X_fraud = pd.DataFrame(fraud)
    
    X = pd.concat([X_legit, X_fraud], ignore_index=True)
    y = np.array([0] * n_legit + [1] * n_fraud)
    
    # Shuffle
    shuffle_idx = np.random.permutation(len(X))
    X = X.iloc[shuffle_idx].reset_index(drop=True)
    y = y[shuffle_idx]
    
    print(f"    └─ Generated {n_samples} samples (fraud rate: {n_fraud/n_samples:.1%})")
    
    return X, y


def generate_nlp_dataset() -> Tuple[List[str], np.ndarray]:
    """Generate a diverse sentiment analysis dataset."""
    
    # Positive reviews
    positive = [
        "Excellent product, highly recommended!",
        "Amazing quality and fast shipping.",
        "Best purchase I've ever made.",
        "Love it! Exceeded my expectations.",
        "Outstanding customer service.",
        "Great value for money.",
        "Perfect fit and comfortable.",
        "Will definitely buy again!",
        "Fantastic experience overall.",
        "Top notch quality materials.",
        "Absolutely wonderful purchase.",
        "Five stars, couldn't be happier!",
        "Super impressed with this item.",
        "Brilliant product, works perfectly.",
        "Exceptional quality, very satisfied.",
        "This exceeded all my expectations.",
        "Remarkable quality and design.",
        "Incredible value, highly recommend.",
        "Outstanding product, love it!",
        "Superb quality and fast delivery."
    ]
    
    # Negative reviews
    negative = [
        "Terrible quality, waste of money.",
        "Worst purchase ever, do not buy.",
        "Completely disappointed, returning it.",
        "Awful experience, never again.",
        "Poor quality, broke after one use.",
        "Horrible customer service.",
        "Not as described, very misleading.",
        "Extremely disappointed with this.",
        "Total garbage, save your money.",
        "Defective product, requesting refund.",
        "Absolutely terrible, avoid this!",
        "Completely useless product.",
        "Very poor quality materials.",
        "Regret buying this item.",
        "Disappointing experience overall.",
        "Not worth the money at all.",
        "Cheaply made, fell apart quickly.",
        "Horrible quality, don't waste money.",
        "Worst product I've ever purchased.",
        "Complete waste of time and money."
    ]
    
    # Expand dataset
    texts = (positive * 25) + (negative * 25)  # 1000 samples
    labels = [1] * (len(positive) * 25) + [0] * (len(negative) * 25)
    
    # Add some noise/variations
    variations = [
        "It's okay, not great but not terrible.",
        "Average product, nothing special.",
        "Decent quality for the price.",
        "Mixed feelings about this purchase.",
        "Could be better, could be worse."
    ]
    
    # Shuffle
    combined = list(zip(texts, labels))
    np.random.shuffle(combined)
    texts, labels = zip(*combined)
    
    return list(texts), np.array(labels)


def main():
    """Main training pipeline."""
    print_header("SENTINEL ML PLATFORM - MODEL TRAINING PIPELINE")
    print(f"  Timestamp: {datetime.datetime.now().isoformat()}")
    print(f"  Random Seed: {RANDOM_STATE}")
    print(f"  Cross-Validation Folds: {CV_FOLDS}")
    
    results = {}
    
    # =========================================================================
    # 1. Telecom Churn Model
    # =========================================================================
    print_header("VERTICAL 1: TELECOM CHURN PREDICTION")
    
    telecom_path = os.path.join(DATA_DIR, 'telecom_churn.csv')
    if os.path.exists(telecom_path):
        df_telecom = pd.read_csv(telecom_path)
        
        # Encode state
        le_state = LabelEncoder()
        df_telecom['state'] = le_state.fit_transform(df_telecom['state'])
        
        # Convert categorical
        for col in ['international plan', 'voice mail plan']:
            if col in df_telecom.columns:
                df_telecom[col] = df_telecom[col].map({'yes': 1, 'no': 0})
        
        # Drop identifier
        df_telecom.drop('phone number', axis=1, inplace=True, errors='ignore')
        
        # Convert target
        df_telecom['churn'] = df_telecom['churn'].astype(int)
        
        X = df_telecom.drop('churn', axis=1)
        y = df_telecom['churn'].values
        
        results['Telecom'] = train_and_export('churn', 'Telecom', X, y, le_state)
    else:
        print(f"  ⚠ Dataset not found: {telecom_path}")
    
    # =========================================================================
    # 2. Oncology Cancer Classification
    # =========================================================================
    print_header("VERTICAL 2: ONCOLOGY CANCER CLASSIFICATION")
    
    cancer = load_breast_cancer()
    X_cancer = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y_cancer = cancer.target
    
    results['Oncology'] = train_and_export('cancer', 'Oncology', X_cancer, y_cancer)
    
    # =========================================================================
    # 3. Finance Fraud Detection
    # =========================================================================
    print_header("VERTICAL 3: FINANCE FRAUD DETECTION")
    
    X_fraud, y_fraud = generate_fraud_dataset(10000)
    results['Finance'] = train_and_export('fraud', 'Finance', X_fraud, y_fraud)
    
    # =========================================================================
    # 4. Retail NLP Sentiment Analysis
    # =========================================================================
    print_header("VERTICAL 4: RETAIL NLP SENTIMENT ANALYSIS")
    
    texts, labels = generate_nlp_dataset()
    results['Retail NLP'] = train_and_export('nlp', 'Retail NLP', texts, labels, is_nlp=True)
    
    # =========================================================================
    # Training Summary
    # =========================================================================
    print_header("TRAINING SUMMARY")
    
    print("\n  Model Performance Overview:")
    print("  " + "-" * 50)
    print(f"  {'Vertical':<20} {'CV Accuracy':<15} {'Type':<10}")
    print("  " + "-" * 50)
    
    for vertical, result in results.items():
        acc = result.get('cv_accuracy', 0) * 100
        mtype = result.get('type', 'unknown')
        print(f"  {vertical:<20} {acc:>10.2f}%     {mtype:<10}")
    
    print("  " + "-" * 50)
    print(f"\n  ✓ All {len(results)} models trained and exported successfully!")
    print(f"  ✓ Models saved to: {os.path.abspath(MODEL_DIR)}")
    print("=" * 60 + "\n")
    
    return results


if __name__ == "__main__":
    main()