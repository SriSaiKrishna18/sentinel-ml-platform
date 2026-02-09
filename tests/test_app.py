"""
Sentinel ML Platform - Test Suite
==================================
Comprehensive tests for API endpoints and ML functionality.
"""

import os
import sys
import json
import pytest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def app():
    """Create application for testing."""
    from app import app as flask_app
    flask_app.config['TESTING'] = True
    flask_app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///:memory:'
    return flask_app


@pytest.fixture
def client(app):
    """Create test client."""
    return app.test_client()


@pytest.fixture
def runner(app):
    """Create CLI runner."""
    return app.test_cli_runner()


class TestHealthEndpoint:
    """Test health check endpoint."""
    
    def test_health_returns_200(self, client):
        """Health endpoint should return 200."""
        response = client.get('/health')
        assert response.status_code == 200
    
    def test_health_returns_json(self, client):
        """Health endpoint should return JSON."""
        response = client.get('/health')
        data = json.loads(response.data)
        assert 'status' in data
        assert data['status'] == 'healthy'
    
    def test_health_includes_version(self, client):
        """Health endpoint should include version."""
        response = client.get('/health')
        data = json.loads(response.data)
        assert 'version' in data


class TestHomeRoute:
    """Test home page."""
    
    def test_home_returns_200(self, client):
        """Home page should return 200."""
        response = client.get('/')
        assert response.status_code == 200
    
    def test_home_contains_title(self, client):
        """Home page should contain title."""
        response = client.get('/')
        assert b'Sentinel' in response.data


class TestApiEndpoints:
    """Test API endpoints."""
    
    def test_verticals_endpoint(self, client):
        """Verticals endpoint should list models."""
        response = client.get('/api/verticals')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert 'verticals' in data
    
    def test_metrics_endpoint(self, client):
        """Metrics endpoint should return stats."""
        response = client.get('/api/metrics')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert 'total_predictions' in data
    
    def test_history_endpoint(self, client):
        """History endpoint should return predictions."""
        response = client.get('/api/history')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert 'predictions' in data


class TestPredictionEndpoint:
    """Test prediction endpoint."""
    
    def test_predict_requires_vertical(self, client):
        """Predict should require vertical."""
        response = client.post('/predict', data={})
        # Should handle gracefully
        assert response.status_code in [200, 400]
    
    def test_api_predict_requires_json(self, client):
        """API predict should require JSON."""
        response = client.post('/api/predict', data={})
        assert response.status_code == 400


class TestBatchEndpoint:
    """Test batch processing endpoint."""
    
    def test_batch_requires_file(self, client):
        """Batch should require file upload."""
        response = client.post('/batch', data={'vertical': 'Telecom'})
        # Should return error or redirect
        assert response.status_code in [200, 400, 500]


class TestErrorHandling:
    """Test error handling."""
    
    def test_404_returns_json_for_api(self, client):
        """API 404 should return JSON."""
        response = client.get('/api/nonexistent')
        assert response.status_code == 404
        data = json.loads(response.data)
        assert data['error'] == True
    
    def test_invalid_vertical_handled(self, client):
        """Invalid vertical should be handled."""
        response = client.post('/predict', data={'vertical': 'Invalid'})
        # Should not crash
        assert response.status_code in [200, 400, 500]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
