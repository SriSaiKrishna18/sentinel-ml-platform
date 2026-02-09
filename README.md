# 🚀 Sentinel ML Platform

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://docker.com)

> **Multi-Domain Machine Learning Inference Platform** - A production-ready web service for deploying and serving ML models across Telecom, Healthcare, Finance, and Retail industries.

![Sentinel ML Platform](https://img.shields.io/badge/Version-2.0-purple)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎯 **Multi-Vertical ML** | 4 industry-specific ML models (Telecom, Oncology, Finance, NLP) |
| 🔌 **RESTful API** | Complete JSON API with proper error handling |
| 🎨 **Modern UI** | Glassmorphism design with dark/light mode |
| 📊 **XAI Explanations** | Feature importance and prediction explanations |
| 📁 **Batch Processing** | CSV file upload for bulk predictions |
| 📈 **Metrics Dashboard** | Real-time prediction history and statistics |
| 🐳 **Docker Ready** | Multi-stage Dockerfile for production deployment |
| ✅ **Tested** | Unit tests with pytest |
| 🔄 **CI/CD** | GitHub Actions workflow included |

---

## 🏗️ Architecture

```
sentinel-ml-platform/
├── 📱 app.py              # Flask application with API endpoints
├── ⚙️ config.py           # Centralized configuration
├── 🧠 train_model.py      # ML training pipeline
├── 📁 models/             # Trained model artifacts (.pkl)
├── 📁 templates/          # Jinja2 HTML templates
├── 📁 utils/              # Logging, validation, exceptions
├── 📁 ml/                 # Preprocessing, explainability
├── 📁 tests/              # Pytest test suite
├── 🐳 Dockerfile          # Production container
├── 🐳 docker-compose.yml  # Container orchestration
└── 📄 requirements.txt    # Python dependencies
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- pip (Python package manager)

### Installation

```bash
# Clone the repository
git clone https://github.com/SriSaiKrishna18/sentinel-ml-platform.git
cd sentinel-ml-platform

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train models (first time only)
python train_model.py

# Start the server
python app.py
```

🌐 Open http://localhost:5000 in your browser

---

## 📡 API Reference

### Health Check
```http
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "version": "2.0.0",
  "models_loaded": 4
}
```

### List Verticals
```http
GET /api/verticals
```
**Response:**
```json
{
  "verticals": ["Telecom", "Oncology", "Finance", "Retail NLP"],
  "details": { ... }
}
```

### Make Prediction
```http
POST /api/predict
Content-Type: application/json

{
  "vertical": "Telecom",
  "features": {
    "state": "NY",
    "account length": 128,
    "international plan": "yes",
    ...
  }
}
```
**Response:**
```json
{
  "success": true,
  "vertical": "Telecom",
  "prediction": 1,
  "result": "CHURN RISK",
  "confidence": 0.87,
  "processing_time_ms": 15.23
}
```

### NLP Sentiment Prediction
```http
POST /api/predict
Content-Type: application/json

{
  "vertical": "Retail NLP",
  "text": "Excellent product! Highly recommended."
}
```

### Get Metrics
```http
GET /api/metrics
```

### Get History
```http
GET /api/history?limit=50
```

---

## 🐳 Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Production deployment
docker-compose up -d sentinel-ml

# Development with hot reload
docker-compose --profile dev up sentinel-ml-dev
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=. --cov-report=html
```

---

## 🎨 ML Verticals

### 1. Telecom Churn Prediction
- **Dataset**: Telecom customer data (3,333 samples)
- **Algorithm**: Random Forest with SMOTE
- **Features**: 19 features including usage patterns, customer service calls
- **Output**: CHURN RISK / LOYAL

### 2. Oncology Cancer Classification
- **Dataset**: Breast Cancer Wisconsin (569 samples)
- **Algorithm**: Random Forest Classifier
- **Features**: 30 cell nuclei measurements
- **Output**: MALIGNANT / BENIGN

### 3. Finance Fraud Detection
- **Dataset**: Simulated transaction data (10,000 samples)
- **Algorithm**: Random Forest with SMOTE
- **Features**: 6 transaction features
- **Output**: FRAUD DETECTED / LEGITIMATE

### 4. Retail NLP Sentiment Analysis
- **Dataset**: Customer reviews (1,000 samples)
- **Algorithm**: TF-IDF + Logistic Regression
- **Features**: Text vectorization with n-grams
- **Output**: POSITIVE / NEGATIVE

---

## 📊 Performance

| Vertical | CV Accuracy | Model Type |
|----------|-------------|------------|
| Telecom | 94.21% | Random Forest |
| Oncology | 97.37% | Random Forest |
| Finance | 99.00% | Random Forest |
| NLP | 85.00% | Logistic Regression |

---

## 🔧 Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `FLASK_ENV` | development | Environment mode |
| `SECRET_KEY` | (generated) | Session secret key |
| `DATABASE_URL` | sqlite:///sentinel_ml.db | Database connection |
| `LOG_LEVEL` | INFO | Logging verbosity |

---

## 📁 Project Structure

```
├── app.py                 # Main Flask application
├── config.py              # Configuration management
├── train_model.py         # Model training pipeline
├── requirements.txt       # Python dependencies
├── Dockerfile             # Docker build configuration
├── docker-compose.yml     # Container orchestration
│
├── models/                # Trained ML models
│   ├── churn_pkg.pkl      # Telecom churn model
│   ├── cancer_pkg.pkl     # Oncology model
│   ├── fraud_pkg.pkl      # Fraud detection model
│   └── nlp_pkg.pkl        # NLP sentiment model
│
├── utils/                 # Utility modules
│   ├── logger.py          # Logging configuration
│   ├── validators.py      # Input validation
│   └── exceptions.py      # Custom exceptions
│
├── ml/                    # ML modules
│   ├── preprocessor.py    # Data preprocessing
│   └── explainer.py       # Model explainability
│
├── templates/             # HTML templates
│   └── index.html         # Main dashboard
│
├── tests/                 # Test suite
│   └── test_app.py        # API tests
│
└── .github/workflows/     # CI/CD
    └── ci.yml             # GitHub Actions
```

---

## 🛠️ Technology Stack

- **Backend**: Flask 3.0, Flask-SQLAlchemy, Flask-CORS
- **ML**: scikit-learn, imbalanced-learn, pandas, numpy
- **Explainability**: Feature importance, SHAP-ready
- **Frontend**: Bootstrap 5, Custom CSS, Vanilla JS
- **Database**: SQLite (development), PostgreSQL (production)
- **Deployment**: Docker, Gunicorn, GitHub Actions

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Sri Sai Krishna**

- GitHub: [@SriSaiKrishna18](https://github.com/SriSaiKrishna18)

---

## 🙏 Acknowledgments

- [scikit-learn](https://scikit-learn.org/) for ML algorithms
- [Flask](https://flask.palletsprojects.com/) for web framework
- [Bootstrap](https://getbootstrap.com/) for UI components

---

<p align="center">
  <b>⭐ Star this repository if you found it helpful!</b>
</p>
