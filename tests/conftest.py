import os
import shutil
import tempfile
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()

from core_rag.vector_store import VectorStoreManager
from core_rag.retriever import RAGRetriever
from core_rag.generator import RAGGenerator
from core_rag.data_pipeline import DataPipeline
from backend.main import app

@pytest.fixture(scope="session")
def temp_db_dir():
    """Create a temporary directory for ChromaDB to avoid messing with the real one."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Cleanup after session
    shutil.rmtree(temp_dir, ignore_errors=True)

@pytest.fixture(scope="session")
def mock_v_manager(temp_db_dir):
    """Provide a VectorStoreManager instance pointing to the temp directory."""
    return VectorStoreManager(persist_dir=temp_db_dir)

@pytest.fixture(scope="session")
def mock_retriever(mock_v_manager):
    return RAGRetriever(vector_store_manager=mock_v_manager)

@pytest.fixture(scope="session")
def mock_generator(mock_retriever):
    return RAGGenerator(retriever=mock_retriever)

@pytest.fixture(scope="session")
def mock_pipeline():
    return DataPipeline(chunk_size=500, chunk_overlap=50)

@pytest.fixture(autouse=True)
def override_dependencies(mock_v_manager, mock_retriever, mock_generator, mock_pipeline):
    """
    Patch the dependency getter functions in backend.dependencies
    so that when routers call get_v_manager(), they get the mock.
    """
    with patch("backend.dependencies.get_v_manager", return_value=mock_v_manager), \
         patch("backend.dependencies.get_retriever", return_value=mock_retriever), \
         patch("backend.dependencies.get_generator", return_value=mock_generator), \
         patch("backend.dependencies.get_pipeline", return_value=mock_pipeline):
        yield

@pytest.fixture(scope="module")
def client():
    """FastAPI TestClient"""
    with TestClient(app) as c:
        yield c
