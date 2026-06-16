import pytest

def test_chat_stream_api(client, mock_v_manager):
    """Test the streaming chat API.
    Note: We need some data in the Vector Store so the retriever works properly.
    """
    # 1. Add some dummy knowledge
    from langchain_core.documents import Document
    doc = Document(page_content="Python is an interpreted, high-level, general-purpose programming language. It is great.", 
                   metadata={"source": "https://python.org", "citation": "[Python](https://python.org)"})
    mock_v_manager.add_documents([doc])
    
    # 2. Query the chat endpoint
    payload = {
        "query": "What is Python?",
        "session_id": "test_session"
    }
    
    # Use standard post
    response = client.post("/chat/ask", json=payload)
    
    assert response.status_code == 200
    
    data = response.json()
    assert "answer" in data
    assert len(data["answer"]) > 0
    # Gemini should return something related to python based on the dummy doc
    assert "Python" in data["answer"]
    assert "source_documents" in data
    assert len(data["source_documents"]) > 0
