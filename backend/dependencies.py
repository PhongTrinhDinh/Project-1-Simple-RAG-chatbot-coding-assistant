from core_rag.vector_store import VectorStoreManager
from core_rag.retriever import RAGRetriever
from core_rag.generator import RAGGenerator
from core_rag.data_pipeline import DataPipeline

import os
from dotenv import load_dotenv

load_dotenv()

# Initialize these once to be shared across all routers
v_manager = VectorStoreManager(persist_dir="data/processed/chroma_db")
retriever = RAGRetriever(vector_store_manager=v_manager)

# Use gemini-2.5-flash-lite to avoid quota exhausted issues on free tier
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
generator = RAGGenerator(retriever=retriever, model_name=model_name)

pipeline = DataPipeline(chunk_size=1000, chunk_overlap=200)

def get_v_manager():
    return v_manager

def get_retriever():
    return retriever

def get_generator():
    return generator

def get_pipeline():
    return pipeline
