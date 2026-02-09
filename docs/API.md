# Sentinel ML Platform - API Documentation

## Base URL
```
http://localhost:5000
```

---

## Endpoints

### Health & Status

#### GET /health
Check service health status.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00.000000",
  "version": "2.0.0",
  "models_loaded": 4
}
```

---

### Model Information

#### GET /api/verticals
List all available ML verticals.

**Response:**
```json
{
  "verticals": ["Telecom", "Oncology", "Finance", "Retail NLP"],
  "details": {
    "Telecom": {
      "type": "numeric",
      "features": 19,
      "has_explainer": true
    }
  }
}
```

---

### Predictions

#### POST /api/predict
Make a prediction using JSON request.

**Request Headers:**
```
Content-Type: application/json
```

**Telecom Example:**
```json
{
  "vertical": "Telecom",
  "features": {
    "state": "NY",
    "account length": 128.0,
    "area code": 415,
    "international plan": "no",
    "voice mail plan": "yes",
    "number vmail messages": 25,
    "total day minutes": 265.1,
    "total day calls": 110,
    "total day charge": 45.07,
    "total eve minutes": 197.4,
    "total eve calls": 99,
    "total eve charge": 16.78,
    "total night minutes": 244.7,
    "total night calls": 91,
    "total night charge": 11.01,
    "total intl minutes": 10.0,
    "total intl calls": 3,
    "total intl charge": 2.70,
    "customer service calls": 1
  }
}
```

**NLP Example:**
```json
{
  "vertical": "Retail NLP",
  "text": "Excellent product! Exceeded my expectations."
}
```

**Success Response (200):**
```json
{
  "success": true,
  "vertical": "Telecom",
  "prediction": 0,
  "result": "LOYAL",
  "confidence": 0.92,
  "processing_time_ms": 12.45
}
```

**Error Response (400):**
```json
{
  "error": true,
  "message": "Invalid vertical: InvalidName"
}
```

---

### Metrics & History

#### GET /api/metrics
Get platform statistics.

**Response:**
```json
{
  "total_predictions": 150,
  "models_loaded": 4,
  "predictions_by_vertical": {
    "Telecom": 50,
    "Oncology": 30,
    "Finance": 45,
    "Retail NLP": 25
  },
  "recent_predictions": [...],
  "uptime": "healthy"
}
```

#### GET /api/history
Get prediction history.

**Query Parameters:**
- `limit` (optional, default: 50, max: 100)

**Response:**
```json
{
  "count": 10,
  "predictions": [
    {
      "id": 1,
      "vertical": "Telecom",
      "result": "CHURN RISK",
      "confidence": 0.87,
      "processing_time_ms": 15.2,
      "timestamp": "2024-01-15T10:30:00"
    }
  ]
}
```

---

### Batch Processing

#### POST /batch
Process CSV file with bulk predictions.

**Request:**
- `Content-Type: multipart/form-data`
- `file`: CSV file with required features
- `vertical`: Target vertical name

**Response:**
- CSV file download with predictions added

---

## Result Labels

| Vertical | Prediction 0 | Prediction 1 |
|----------|--------------|--------------|
| Telecom | LOYAL | CHURN RISK |
| Oncology | MALIGNANT | BENIGN |
| Finance | LEGITIMATE | FRAUD DETECTED |
| Retail NLP | NEGATIVE | POSITIVE |

---

## Error Codes

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad Request (validation error) |
| 404 | Not Found |
| 429 | Rate Limit Exceeded |
| 500 | Internal Server Error |
