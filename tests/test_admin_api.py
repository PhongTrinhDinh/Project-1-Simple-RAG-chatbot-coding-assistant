import pytest
from core_rag.vector_store import VectorStoreManager

def test_ingest_web_api(client):
    """Test the ingest web endpoint."""
    payload = {"url": "https://en.wikipedia.org/wiki/Python_(programming_language)"}
    response = client.post("/admin/ingest-web", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "Processing"
    assert "background" in data["message"].lower()
    
def test_update_knowledge_api(client):
    """Test update knowledge with multiple URLs."""
    payload = {"urls": [
        "https://fastapi.tiangolo.com/",
        "https://www.geeksforgeeks.org/python-programming-language/"
    ]}
    response = client.post("/admin/update-knowledge", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "Processing"

