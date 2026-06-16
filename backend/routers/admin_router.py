from fastapi import APIRouter, HTTPException, BackgroundTasks
from backend.schemas import UpdateKnowledgeRequest, GenericResponse, IngestWebRequest
from backend.dependencies import get_v_manager, get_pipeline
from core_rag.logging_utils import get_logger
import os

logger = get_logger(__name__)

router = APIRouter(
    prefix="/admin",
    tags=["Admin & Knowledge Management"]
)

import json

@router.post("/sync-from-json", response_model=GenericResponse)
async def sync_from_json(background_task: BackgroundTasks, file_path: str = "data/raw/knowledge_sources.json"):
    """
    Syncs the knowledge base from a local JSON file containing a list of URLs.
    """
    if not os.path.exists(file_path):
        logger.error(f"Knowledge source file not found: {file_path}")
        raise HTTPException(status_code=404, detail=f"File {file_path} not found.")

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            urls = data.get("sources", [])
            
        if not urls:
            return GenericResponse(status="Warning", message="No URLs found in the JSON file.")

        logger.info(f"Syncing knowledge from {file_path}: Found {len(urls)} URLs.")
        
        # Reuse existing logic via background tasks
        async def run_sync(url_list):
            v_manager = get_v_manager()
            pipeline = get_pipeline()
            chunks = await pipeline.run_pipeline(url_list)
            if chunks:
                v_manager.add_documents(chunks)
                logger.info(f"Sync complete: Added {len(chunks)} chunks from JSON sources.")

        background_task.add_task(run_sync, urls)

        return GenericResponse(
            status="Processing",
            message=f"Started syncing {len(urls)} URLs from {file_path} in the background."
        )
    except Exception as e:
        logger.error(f"Error reading JSON file: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process JSON file: {str(e)}")

@router.post("/ingest-web", response_model=GenericResponse)
async def ingest_web(request: IngestWebRequest, background_task: BackgroundTasks):
    logger.info(f"Received request to ingest website: {request.url}")
    v_manager = get_v_manager()
    pipeline = get_pipeline()
    
    async def run_ingestion(url):
        try:
            logger.info(f"Background web ingestion started for URL: {url}")
            chunks = await pipeline.run_pipeline([url])
            if chunks:
                success = v_manager.add_documents(chunks)
                if success:
                    logger.info(f"Successfully ingested {len(chunks)} chunks from {url}")
                else:
                    logger.error(f"Failed to save chunks from {url} into database.")
            else:
                logger.warning(f"No data extracted from the provided URL: {url}")
        except Exception as e:
            logger.error(f"Error during background web ingestion: {e}")
            
    background_task.add_task(run_ingestion, request.url)
    
    return GenericResponse(
        status="Processing",
        message=f"The system is starting to scrape {request.url}. This process will run in the background."
    )

@router.post("/update-knowledge", response_model=GenericResponse)
async def update_knowledge(request: UpdateKnowledgeRequest, background_task: BackgroundTasks):
    logger.info(f"Received request to update knowledge for {len(request.urls)} URLs.")
    v_manager = get_v_manager()
    pipeline = get_pipeline()
    if not request.urls:
        logger.warning("Empty URL list provided for knowledge update.")
        raise HTTPException(status_code=400, detail="The list of URLs cannot be left blank.")
    
    async def run_ingestion(urls):
        try:
            logger.info(f"Background ingestion started for URLs: {urls}")
            chunks = await pipeline.run_pipeline(urls)
            if chunks:
                success = v_manager.add_documents(chunks)
                if success:
                    logger.info(f"Successfully updated {len(chunks)} new chunks.")
                else:
                    logger.error("Failed to save chunks into database.")
            else:
                logger.warning("No data extracted from the provided URLs.")
        
        except Exception as e:
            logger.error(f"Error during background ingestion: {e}")
            
    background_task.add_task(run_ingestion, request.urls)
    
    return GenericResponse(
        status="Processing",
        message=f"The system is starting to scrape {len(request.urls)} website(s). This process will run in the background."
    )
    
@router.post("/sync-static-pdfs", response_model=GenericResponse)
async def sync_static_pdfs(background_task: BackgroundTasks, folder_path: str = "data/raw/static_pdfs"):
    """
    Scans the static_pdfs folder and ingests all PDF files found.
    """
    if not os.path.exists(folder_path):
        logger.error(f"Static PDFs folder not found: {folder_path}")
        raise HTTPException(status_code=404, detail=f"Folder {folder_path} not found.")

    pdf_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        return GenericResponse(status="Info", message="No PDF files found in the folder.")

    logger.info(f"Syncing static PDFs: Found {len(pdf_files)} files.")

    async def run_pdf_sync(files):
        v_manager = get_v_manager()
        pipeline = get_pipeline()
        chunks = await pipeline.run_pipeline(files)
        if chunks:
            v_manager.add_documents(chunks)
            logger.info(f"Sync complete: Added {len(chunks)} chunks from static PDFs.")

    background_task.add_task(run_pdf_sync, pdf_files)

    return GenericResponse(
        status="Processing",
        message=f"Started syncing {len(pdf_files)} PDF files in the background."
    )

@router.delete("/clear-database", response_model=GenericResponse)
async def reset_database():
    logger.warning("Request to clear the entire vector database received.")
    v_manager = get_v_manager()
    success = v_manager.clear_database()
    if success:
        logger.info("Vector Database cleared successfully.")
        return GenericResponse(status="Success", message="The data in the Vector Database has been completely deleted.")
    else:
        logger.error("Failed to clear the vector database.")
        raise HTTPException(status_code=500, detail="The database data cannot be deleted.")
