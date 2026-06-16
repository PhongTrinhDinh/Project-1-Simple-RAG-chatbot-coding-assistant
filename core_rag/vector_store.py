import os
import hashlib
import shutil
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from core_rag.logging_utils import get_logger

logger = get_logger(__name__)

class VectorStoreManager:
    def __init__(self, persist_dir: str="data/processed/chroma_db", collection_name: str="rag_collection", embedding_model_name: str="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        logger.info(f"Initializing VectorStoreManager with dir: {persist_dir}, collection: {collection_name}")
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        
        try:
            # Using HuggingFaceEmbeddings (Offline)
            # You can add model_kwargs={'device': 'cuda'} here if you have a GPU
            self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
            logger.info(f"Embedding model loaded: {embedding_model_name}")
        except Exception as e:
            logger.critical(f"Failed to initialize Embedding model: {e}")
            raise RuntimeError(f"Error when initializing Embedding model: {e}")
        
        try:
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_dir
            )
            logger.info("ChromaDB connection successful.")
        except Exception as e:
            logger.critical(f"Failed to connect to ChromaDB: {e}")
            raise
        
    def _generate_chunk_id(self, doc: Document) -> str:
        """Generates a unique ID for a chunk based on its source and content."""
        source = doc.metadata.get("source", "unknown")
        content = doc.page_content
        unique_string = f"{source}::{content}"
        return hashlib.md5(unique_string.encode('utf-8')).hexdigest()
    
    def add_documents(self, documents: List[Document], batch_size: int=100) -> bool:
        """
        Adds documents to ChromaDB, skipping those that already exist based on ID.
        """
        if not documents:
            logger.warning("No documents provided to add_documents.")
            return False
        
        # 1. Local deduplication and ID generation
        input_docs_map = {}
        for doc in documents:
            doc_id = self._generate_chunk_id(doc)
            input_docs_map[doc_id] = doc
        
        all_input_ids = list(input_docs_map.keys())
        
        # 2. Check for existing IDs in ChromaDB to skip unnecessary embeddings
        existing_ids = set()
        logger.info(f"Checking existence for {len(all_input_ids)} chunks...")
        try:
            # Check in batches to avoid overly long query strings/URIs
            for i in range(0, len(all_input_ids), 500):
                batch_to_check = all_input_ids[i:i+500]
                results = self.vector_store.get(ids=batch_to_check, include=[])
                if results and 'ids' in results:
                    existing_ids.update(results['ids'])
        except Exception as e:
            logger.error(f"Error while checking existing documents: {e}")
            # Continue with all docs if check fails, to be safe
        
        # 3. Filter out existing documents
        new_ids = [id for id in all_input_ids if id not in existing_ids]
        new_docs = [input_docs_map[id] for id in new_ids]
        
        skipped_count = len(all_input_ids) - len(new_ids)
        if skipped_count > 0:
            logger.info(f"Skipping {skipped_count} chunks that already exist in the database.")
            
        if not new_docs:
            logger.info("No new unique chunks to add.")
            return True

        # 4. Add new documents in batches
        logger.info(f"Adding {len(new_docs)} new unique chunks to ChromaDB...")
        try:
            for i in range(0, len(new_docs), batch_size):
                batch = new_docs[i:i+batch_size]
                batch_ids = new_ids[i:i+batch_size]
                self.vector_store.add_documents(documents=batch, ids=batch_ids)
                logger.debug(f"Saved batch {i//batch_size + 1}")
                
            logger.info("Data loading into ChromaDB complete.")
            return True 
            
        except Exception as e:
            logger.error(f"Data loading failed: {e}")
            return False
        
    def delete_by_source(self, source_url_or_path: str) -> bool:
        """Deletes all chunks belonging to a specific source."""
        logger.info(f"Request to delete documents from source: {source_url_or_path}")
        try:
            results = self.vector_store.get(where={"source": source_url_or_path})
            ids_to_delete = results.get("ids", [])
            
            if not ids_to_delete:
                logger.info(f"No documents found for source: {source_url_or_path}")
                return False
            
            self.vector_store.delete(ids=ids_to_delete)
            logger.info(f"Deleted {len(ids_to_delete)} chunks for source: {source_url_or_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete source {source_url_or_path}: {e}")
            return False
        
    def clear_database(self) -> bool:
        """Wipes the collection and re-initializes it."""
        try:
            logger.warning(f"Clearing entire collection: {self.collection_name}")
            self.vector_store.delete_collection()
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_dir
            )
            logger.info("Database reset successful.")
            return True
        except Exception as e:
            logger.error(f"Database clear failed: {e}")
            return False
        
    def similarity_search(self, query: str, k: int=4) -> List[Document]:
        """Performs a semantic search for the given query."""
        try:
            logger.info(f"Similarity search: '{query}' (k={k})")
            results = self.vector_store.similarity_search(query, k=k)
            return results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
        
    def get_retriever(self, k: int=4, search_type: str='similarity'):
        """Returns a LangChain retriever object."""
        return self.vector_store.as_retriever(search_type=search_type, search_kwargs={"k": k})
