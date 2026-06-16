from fastapi import APIRouter, HTTPException
from backend.schemas import ChatRequest, ChatResponse, SourceDocument
from backend.dependencies import get_retriever, get_generator
from core_rag.logging_utils import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Chat Interface"]
)

@router.post("/ask", response_model=ChatResponse)
def ask_question(request: ChatRequest):
    logger.info(f"Received chat request: session_id={request.session_id}")
    retriever = get_retriever()
    generator = get_generator()
    try:
        query = request.query
        logger.debug(f"Processing query: {query}")

        # 1. Retrieve raw documents (to return as citations)
        raw_docs = retriever.retrieve(query)
        
        # 2. Generate answer using the LLM chain
        answer = generator.generate_answer(query, session_id=request.session_id)

        # 3. Format source documents for the API response and sanitize metadata
        source_documents = []
        for doc in raw_docs:
            # Sanitize metadata to convert numpy types to native python types
            clean_metadata = {}
            for k, v in doc.metadata.items():
                if hasattr(v, "item"): # Check for numpy types
                    clean_metadata[k] = v.item()
                else:
                    clean_metadata[k] = v
                    
            source_documents.append(
                SourceDocument(
                    content=doc.page_content,
                    metadata=clean_metadata
                )
            )

        logger.info(f"Successfully generated answer for session_id={request.session_id}")
        return ChatResponse(
            answer=answer,
            source_documents=source_documents
        )
    except Exception as e:
        logger.error(f"Error in chat_router for session_id={request.session_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
