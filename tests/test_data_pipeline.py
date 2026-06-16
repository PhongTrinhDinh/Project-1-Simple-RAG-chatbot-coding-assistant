import pytest
import asyncio
from core_rag.data_pipeline import DataPipeline

@pytest.mark.asyncio
async def test_data_pipeline_ingest_url(temp_db_dir):
    """Test if DataPipeline can scrape and chunk a specific URL."""
    # Create pipeline with smaller chunks for testing speed, but we use real model
    pipeline = DataPipeline(chunk_size=500, chunk_overlap=50)
    
    # We use a real technical URL
    test_url = "https://www.geeksforgeeks.org/cpp-pointers/"
    
    # Run pipeline
    chunks = await pipeline.run_pipeline([test_url])
    
    # Check if chunks are created successfully
    assert chunks is not None
    assert len(chunks) > 0
    
    # Check if chunk content has metadata and source
    sources = [chunk.metadata.get("source") for chunk in chunks if chunk.metadata]
    assert test_url in sources, f"Expected {test_url} in sources, got {sources[:5]}"
    first_chunk = chunks[0]
    assert "citation" in first_chunk.metadata
