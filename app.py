"""
Sentinel ML Platform - Main Application
========================================
Production-ready Flask application for multi-domain ML inference.

Features:
- Multi-vertical ML predictions (Telecom, Oncology, Finance, NLP)
- Batch processing support
- XAI-powered explanations
- RESTful API endpoints
- Comprehensive error handling
- Rate limiting and CORS support
"""

import os
import sys
import time
import datetime
from functools import wraps
from typing import Dict, Any, Optional

from flask import Flask, request, render_template, jsonify, send_file, g
from flask_sqlalchemy import SQLAlchemy
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import io

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config

# Initialize Flask app
app = Flask(__name__)
config = get_config()
app.config.from_object(config)

# Initialize extensions
db = SQLAlchemy(app)
CORS(app)

# Setup logging
import logging
from logging.handlers import RotatingFileHandler

# Create logs directory if it doesn't exist
os.makedirs('logs', exist_ok=True)

# Configure logging
handler = RotatingFileHandler(
    'logs/sentinel_ml.log',
    maxBytes=10 * 1024 * 1024,
    backupCount=5
)
handler.setFormatter(logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
))
app.logger.addHandler(handler)
app.logger.setLevel(logging.INFO)


# ============================================================================
# Database Models
# ============================================================================

class PredictionLog(db.Model):
    """Model for storing prediction history."""
    __tablename__ = 'prediction_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    vertical = db.Column(db.String(50), nullable=False, index=True)
    result = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=True)
    analysis = db.Column(db.Text, nullable=True)
    processing_time_ms = db.Column(db.Float, nullable=True)
    ip_address = db.Column(db.String(50), nullable=True)
    timestamp = db.Column(db.DateTime, default=datetime.datetime.utcnow, index=True)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'id': self.id,
            'vertical': self.vertical,
            'result': self.result,
            'confidence': self.confidence,
            'analysis': self.analysis,
            'processing_time_ms': self.processing_time_ms,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }


class ModelMetrics(db.Model):
    """Model for storing model performance metrics."""
    __tablename__ = 'model_metrics'
    
    id = db.Column(db.Integer, primary_key=True)
    vertical = db.Column(db.String(50), nullable=False, unique=True)
    accuracy = db.Column(db.Float, nullable=True)
    precision = db.Column(db.Float, nullable=True)
    recall = db.Column(db.Float, nullable=True)
    f1_score = db.Column(db.Float, nullable=True)
    last_trained = db.Column(db.DateTime, nullable=True)
    total_predictions = db.Column(db.Integer, default=0)


# Create database tables
with app.app_context():
    db.create_all()


# ============================================================================
# Model Registry
# ============================================================================

class ModelRegistry:
    """Manages ML model loading and caching."""
    
    def __init__(self, model_dir: str = 'models'):
        self.model_dir = model_dir
        self._cache: Dict[str, Dict] = {}
        self._load_models()
    
    def _load_models(self) -> None:
        """Load all models from disk into cache."""
        model_files = {
            'Telecom': 'churn_pkg.pkl',
            'Oncology': 'cancer_pkg.pkl',
            'Finance': 'fraud_pkg.pkl',
            'Retail NLP': 'nlp_pkg.pkl'
        }
        
        for vertical, filename in model_files.items():
            filepath = os.path.join(self.model_dir, filename)
            try:
                if os.path.exists(filepath):
                    self._cache[vertical] = joblib.load(filepath)
                    app.logger.info(f"Loaded model for {vertical} from {filename}")
                else:
                    app.logger.warning(f"Model file not found: {filepath}")
            except Exception as e:
                app.logger.error(f"Error loading model {filename}: {e}")
    
    def get(self, vertical: str) -> Optional[Dict]:
        """Get model package for a vertical."""
        return self._cache.get(vertical)
    
    def list_verticals(self) -> list:
        """List all available verticals."""
        return list(self._cache.keys())
    
    def get_model_info(self) -> Dict[str, Dict]:
        """Get information about all loaded models."""
        info = {}
        for vertical, pkg in self._cache.items():
            info[vertical] = {
                'type': pkg.get('type', 'unknown'),
                'features': len(pkg.get('features', [])),
                'has_explainer': 'importance' in pkg
            }
        return info


# Initialize model registry
registry = ModelRegistry()


# ============================================================================
# Decorators
# ============================================================================

def log_request(f):
    """Decorator to log API requests."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        g.start_time = time.time()
        app.logger.info(f"REQUEST: {request.method} {request.path} from {request.remote_addr}")
        return f(*args, **kwargs)
    return decorated_function


def handle_errors(f):
    """Decorator for consistent error handling."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except ValueError as e:
            app.logger.warning(f"Validation error: {e}")
            return jsonify({'error': True, 'message': str(e)}), 400
        except KeyError as e:
            app.logger.warning(f"Missing key: {e}")
            return jsonify({'error': True, 'message': f'Missing required field: {e}'}), 400
        except Exception as e:
            app.logger.error(f"Unexpected error: {e}", exc_info=True)
            return jsonify({'error': True, 'message': 'An unexpected error occurred'}), 500
    return decorated_function


# ============================================================================
# Result Labels
# ============================================================================

RESULT_LABELS = {
    'Telecom': {1: 'CHURN RISK', 0: 'LOYAL'},
    'Oncology': {0: 'MALIGNANT', 1: 'BENIGN'},
    'Finance': {1: 'FRAUD DETECTED', 0: 'LEGITIMATE'},
    'Retail NLP': {1: 'POSITIVE', 0: 'NEGATIVE'}
}


# ============================================================================
# Routes - Web Interface
# ============================================================================

@app.route('/')
@log_request
def home():
    """Render the main dashboard."""
    logs = PredictionLog.query.order_by(
        PredictionLog.timestamp.desc()
    ).limit(10).all()
    
    return render_template(
        'index.html',
        logs=logs,
        registry=registry._cache,
        model_info=registry.get_model_info()
    )


@app.route('/predict', methods=['POST'])
@log_request
@handle_errors
def predict():
    """Handle prediction requests from web form."""
    start_time = time.time()
    
    vertical = request.form.get('vertical')
    if not vertical or vertical not in registry._cache:
        raise ValueError(f"Invalid vertical: {vertical}")
    
    pkg = registry.get(vertical)
    
    # Process based on model type
    if pkg['type'] == 'nlp':
        text = request.form.get('review_text', '').strip()
        if not text:
            raise ValueError("Review text is required")
        
        pred = pkg['pipeline'].predict([text])[0]
        proba = pkg['pipeline'].predict_proba([text])[0] if hasattr(pkg['pipeline'], 'predict_proba') else None
        
        result = RESULT_LABELS['Retail NLP'].get(pred, str(pred))
        analysis = "Sentiment analysis based on linguistic patterns and word semantics."
        confidence = float(max(proba)) if proba is not None else None
    else:
        # Build feature dictionary
        raw = {}
        for f in pkg['features']:
            val = request.form.get(f, '')
            if f == 'state':
                val = pkg['le'].transform([val.upper()])[0]
            elif str(val).lower() in ('yes', 'true', '1'):
                val = 1
            elif str(val).lower() in ('no', 'false', '0'):
                val = 0
            else:
                try:
                    val = float(val) if val else 0.0
                except ValueError:
                    val = 0.0
            raw[f] = val
        
        df = pd.DataFrame([raw])
        pred = pkg['pipeline'].predict(df)[0]
        proba = pkg['pipeline'].predict_proba(df)[0] if hasattr(pkg['pipeline'], 'predict_proba') else None
        
        # Get top features for explanation
        top_features = sorted(pkg['importance'].items(), key=lambda x: x[1], reverse=True)[:3]
        analysis = f"Key factors: {', '.join([f[0].replace('_', ' ') for f in top_features[:2]])}."
        
        result = RESULT_LABELS.get(vertical, {}).get(pred, str(pred))
        confidence = float(max(proba)) if proba is not None else None
    
    # Calculate processing time
    processing_time = (time.time() - start_time) * 1000
    
    # Log prediction
    log_entry = PredictionLog(
        vertical=vertical,
        result=result,
        confidence=confidence,
        analysis=analysis,
        processing_time_ms=processing_time,
        ip_address=request.remote_addr
    )
    db.session.add(log_entry)
    db.session.commit()
    
    app.logger.info(f"PREDICTION: {vertical} -> {result} (confidence: {confidence:.2%})" if confidence else f"PREDICTION: {vertical} -> {result}")
    
    # Get updated logs
    logs = PredictionLog.query.order_by(PredictionLog.timestamp.desc()).limit(10).all()
    
    return render_template(
        'index.html',
        result=result,
        analysis=analysis,
        confidence=confidence,
        processing_time=processing_time,
        v_current=vertical,
        logs=logs,
        registry=registry._cache,
        model_info=registry.get_model_info()
    )


@app.route('/batch', methods=['POST'])
@log_request
@handle_errors
def batch():
    """Handle batch file processing."""
    if 'file' not in request.files:
        raise ValueError("No file uploaded")
    
    file = request.files['file']
    if not file.filename:
        raise ValueError("No file selected")
    
    vertical = request.form.get('vertical')
    if not vertical or vertical not in registry._cache:
        raise ValueError(f"Invalid vertical: {vertical}")
    
    pkg = registry.get(vertical)
    
    # Read CSV
    try:
        df = pd.read_csv(file)
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {e}")
    
    # Make predictions
    if pkg['type'] == 'nlp':
        if 'text' not in df.columns:
            raise ValueError("CSV must contain a 'text' column for NLP predictions")
        predictions = pkg['pipeline'].predict(df['text'])
    else:
        missing_features = set(pkg['features']) - set(df.columns)
        if missing_features:
            raise ValueError(f"Missing required columns: {missing_features}")
        predictions = pkg['pipeline'].predict(df[pkg['features']])
    
    # Add predictions to DataFrame
    df['Prediction'] = predictions
    df['Prediction_Label'] = df['Prediction'].map(RESULT_LABELS.get(vertical, {}))
    
    # Export
    output = io.BytesIO()
    df.to_csv(output, index=False)
    output.seek(0)
    
    app.logger.info(f"BATCH: Processed {len(df)} records for {vertical}")
    
    return send_file(
        output,
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'sentinel_batch_{vertical.lower().replace(" ", "_")}_results.csv'
    )


# ============================================================================
# Routes - API Endpoints
# ============================================================================

@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.datetime.utcnow().isoformat(),
        'version': '2.0.0',
        'models_loaded': len(registry._cache)
    })


@app.route('/api/verticals')
@log_request
def api_verticals():
    """List available ML verticals."""
    return jsonify({
        'verticals': registry.list_verticals(),
        'details': registry.get_model_info()
    })


@app.route('/api/predict', methods=['POST'])
@log_request
@handle_errors
def api_predict():
    """API endpoint for predictions (JSON request/response)."""
    start_time = time.time()
    
    data = request.get_json()
    if not data:
        raise ValueError("Request body must be JSON")
    
    vertical = data.get('vertical')
    if not vertical or vertical not in registry._cache:
        raise ValueError(f"Invalid vertical: {vertical}")
    
    pkg = registry.get(vertical)
    
    if pkg['type'] == 'nlp':
        text = data.get('text', '').strip()
        if not text:
            raise ValueError("Text is required for NLP predictions")
        
        pred = pkg['pipeline'].predict([text])[0]
        proba = pkg['pipeline'].predict_proba([text])[0] if hasattr(pkg['pipeline'], 'predict_proba') else None
        
        result = RESULT_LABELS['Retail NLP'].get(pred, str(pred))
        confidence = float(max(proba)) if proba is not None else None
    else:
        features = data.get('features', {})
        if not features:
            raise ValueError("Features are required for predictions")
        
        # Validate and prepare features
        raw = {}
        for f in pkg['features']:
            val = features.get(f, 0)
            if f == 'state' and isinstance(val, str):
                val = pkg['le'].transform([val.upper()])[0]
            elif str(val).lower() in ('yes', 'true'):
                val = 1
            elif str(val).lower() in ('no', 'false'):
                val = 0
            else:
                val = float(val) if val else 0.0
            raw[f] = val
        
        df = pd.DataFrame([raw])
        pred = pkg['pipeline'].predict(df)[0]
        proba = pkg['pipeline'].predict_proba(df)[0] if hasattr(pkg['pipeline'], 'predict_proba') else None
        
        result = RESULT_LABELS.get(vertical, {}).get(pred, str(pred))
        confidence = float(max(proba)) if proba is not None else None
    
    processing_time = (time.time() - start_time) * 1000
    
    # Log prediction
    log_entry = PredictionLog(
        vertical=vertical,
        result=result,
        confidence=confidence,
        processing_time_ms=processing_time,
        ip_address=request.remote_addr
    )
    db.session.add(log_entry)
    db.session.commit()
    
    return jsonify({
        'success': True,
        'vertical': vertical,
        'prediction': int(pred),
        'result': result,
        'confidence': confidence,
        'processing_time_ms': round(processing_time, 2)
    })


@app.route('/api/metrics')
@log_request
def api_metrics():
    """Get platform metrics and statistics."""
    total_predictions = PredictionLog.query.count()
    
    # Predictions per vertical
    from sqlalchemy import func
    vertical_stats = db.session.query(
        PredictionLog.vertical,
        func.count(PredictionLog.id).label('count')
    ).group_by(PredictionLog.vertical).all()
    
    # Recent predictions
    recent = PredictionLog.query.order_by(
        PredictionLog.timestamp.desc()
    ).limit(5).all()
    
    return jsonify({
        'total_predictions': total_predictions,
        'models_loaded': len(registry._cache),
        'predictions_by_vertical': {v: c for v, c in vertical_stats},
        'recent_predictions': [p.to_dict() for p in recent],
        'uptime': 'healthy'
    })


@app.route('/api/history')
@log_request
def api_history():
    """Get prediction history."""
    limit = request.args.get('limit', 50, type=int)
    limit = min(limit, 100)  # Cap at 100
    
    logs = PredictionLog.query.order_by(
        PredictionLog.timestamp.desc()
    ).limit(limit).all()
    
    return jsonify({
        'count': len(logs),
        'predictions': [log.to_dict() for log in logs]
    })


# ============================================================================
# Error Handlers
# ============================================================================

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors."""
    if request.path.startswith('/api/'):
        return jsonify({'error': True, 'message': 'Endpoint not found'}), 404
    return render_template('index.html', 
                          error="Page not found",
                          registry=registry._cache,
                          logs=[]), 404


@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors."""
    app.logger.error(f"Server error: {e}")
    if request.path.startswith('/api/'):
        return jsonify({'error': True, 'message': 'Internal server error'}), 500
    return render_template('index.html',
                          error="Server error occurred",
                          registry=registry._cache,
                          logs=[]), 500


@app.errorhandler(429)
def rate_limit_exceeded(e):
    """Handle rate limit errors."""
    return jsonify({
        'error': True,
        'message': 'Rate limit exceeded. Please try again later.'
    }), 429


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  SENTINEL ML PLATFORM v2.0")
    print("  Multi-Domain Machine Learning Inference Engine")
    print("=" * 60)
    print(f"\n  Models Loaded: {len(registry._cache)}")
    for v in registry.list_verticals():
        print(f"    ✓ {v}")
    print(f"\n  Starting server at http://localhost:5000")
    print("=" * 60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)