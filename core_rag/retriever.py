import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import FlashrankRerank
from core_rag.vector_store import VectorStoreManager

from core_rag.logging_utils import get_logger

logger = get_logger(__name__)

class RAGRetriever:
    """
    Two-Stage Retriever:
    Stage 1: Vector Similarity Search (ChromaDB)
    Stage 2: Re-ranking (FlashRank)
    """
    def __init__(self, 
                 vector_store_manager: VectorStoreManager, 
                 top_k_raw: int = 20, 
                 top_n_rerank: int = 4,
                 rerank_model: str = "ms-marco-TinyBERT-L-2-v2"):
        """
        Initializes the retriever with a vector store and a reranker.
        """
        self.vs_manager = vector_store_manager
        self.top_k_raw = top_k_raw
        self.top_n_rerank = top_n_rerank
        
        logger.info(f"Initializing RAGRetriever (k_raw={top_k_raw}, n_rerank={top_n_rerank}, model={rerank_model})")
        
        # 1. Base Retriever from ChromaDB
        self.base_retriever = self.vs_manager.get_retriever(k=self.top_k_raw)
        
        # 2. Setup FlashRank Reranker
        try:
            self.compressor = FlashrankRerank(model=rerank_model, top_n=self.top_n_rerank)
            logger.info("FlashRank Reranker initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize FlashRank: {e}")
            self.compressor = None

        # 3. Create the Contextual Compression Retriever
        if self.compressor:
            self.retriever = ContextualCompressionRetriever(
                base_compressor=self.compressor,
                base_retriever=self.base_retriever
            )
        else:
            logger.warning("Reranker unavailable. Falling back to standard Vector Search.")
            self.retriever = self.base_retriever

    def retrieve(self, query: str) -> List[Document]:
        """
        Performs the full retrieval and reranking process.
        """
        if not query.strip():
            return []
            
        try:
            logger.info(f"Retrieving documents for: '{query}'")
            relevant_docs = self.retriever.invoke(query)
            
            # Count sources to diagnose bias
            source_counts = {"pdf": 0, "web": 0}
            for doc in relevant_docs:
                source_type = doc.metadata.get("type", "unknown")
                source_counts[source_type] = source_counts.get(source_type, 0) + 1
            
            logger.info(f"Retrieved {len(relevant_docs)} docs. Distribution: {source_counts}")
            
            for i, doc in enumerate(relevant_docs):
                score = doc.metadata.get("relevance_score", "N/A")
                source = doc.metadata.get("title", "Unknown")
                logger.debug(f"Chunk {i+1}: Score={score} Source={source}")
                
            return relevant_docs
        except Exception as e:
            logger.error(f"Retrieval failed for query '{query}': {e}")
            return []

    def get_formatted_context(self, query: str) -> str:
        """
        Helper method to get retrieved text formatted as a single string for the LLM.
        """
        docs = self.retrieve(query)
        if not docs:
            return ""
            
        context_parts = []
        for i, doc in enumerate(docs):
            citation = doc.metadata.get("citation", f"Source {i+1}")
            content = doc.page_content
            context_parts.append(f"--- Document {i+1} ---\nSource: {citation}\nContent: {content}")
            
        return "\n\n".join(context_parts)

if __name__ == "__main__":
    # --- Integration Test ---
    # This requires data to be in ChromaDB already.
    # We use a dummy setup for demonstration if the db is empty.
    
    db_path = "data/processed/chroma_db"
    if not os.path.exists(db_path):
        os.makedirs(db_path, exist_ok=True)
        
    v_manager = VectorStoreManager(persist_dir=db_path)
    
    # Force clear and add fresh data for the test
    v_manager.clear_database()
    print("Adding fresh test data...")
    from langchain_core.documents import Document
    test_docs = [
            Document(page_content="Python is an interpreted, high-level, general-purpose programming language.", metadata={"source": "url1", "title": "Intro to Python", "citation": "[Intro to Python](url1)"}),
            Document(page_content="The def keyword is used to define a function in Python.", metadata={"source": "url2", "title": "Python Syntax", "citation": "[Python Syntax](url2)"}),
            Document(page_content="RAG stands for Retrieval-Augmented Generation, a technique to enhance LLMs.", metadata={"source": "url3", "title": "RAG Overview", "citation": "[RAG Overview](url3)"}),
            Document(page_content="ChromaDB is an open-source vector database for AI applications.", metadata={"source": "url4", "title": "ChromaDB Docs", "citation": "[ChromaDB Docs](url4)"}),
            Document(page_content="FlashRank is an ultra-lite and fast reranker for search and RAG.", metadata={"source": "url5", "title": "FlashRank Repo", "citation": "[FlashRank Repo](url5)"})
        ]
    v_manager.add_documents(test_docs)

    # Initialize Retriever
    rag_retriever = RAGRetriever(vector_store_manager=v_manager, top_k_raw=5, top_n_rerank=2)
    
    # Test query
    query = "What is FlashRank and how to use it for RAG?"
    results = rag_retriever.retrieve(query)
    
    if results:
        print("\nFinal Context for LLM:")
        print(rag_retriever.get_formatted_context(query))
