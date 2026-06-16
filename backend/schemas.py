from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class ChatRequest(BaseModel):
    """
    Schema for a chat request from the user.
    """
    query: str = Field(..., description="The user's question or message", json_schema_extra={"example": "Python là gì?"})
    session_id: str = Field(..., description="Unique ID for the chat session to maintain history", json_schema_extra={"example": "session_123"})

class UpdateKnowledgeRequest(BaseModel):
    """
    Schema for updating the knowledge base with new URLs.
    """
    urls: List[str] = Field(..., description="List of URLs to scrape and add to the vector database", json_schema_extra={"example": ["https://example.com/info", "https://docs.python.org/"]})

class IngestWebRequest(BaseModel):
    """
    Schema for ingesting a single website URL.
    """
    url: str = Field(..., description="The URL of the website to scrape", json_schema_extra={"example": "https://docs.python.org/"})

class SourceDocument(BaseModel):
    """
    Detailed schema for a source document citation.
    """
    content: str = Field(..., description="The actual text chunk content")
    metadata: Dict[str, Any] = Field(..., description="Metadata including source, title, page_label, etc.")

class ChatResponse(BaseModel):
    """
    Schema for the chatbot's response.
    """
    answer: str = Field(..., description="The generated answer from the AI")
    source_documents: List[SourceDocument] = Field(default_factory=list, description="List of documents used to generate the answer for citation")

class GenericResponse(BaseModel):
    """
    A simple generic response for status updates.
    """
    status: str
    message: str
