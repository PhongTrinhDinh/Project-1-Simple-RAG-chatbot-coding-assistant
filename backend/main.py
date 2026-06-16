import sys
import asyncio

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.routers import chat_router, admin_router
from core_rag.logging_utils import get_logger

logger = get_logger(__name__)

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("FastAPI Server is starting up...")
    yield
    logger.info("FastAPI Server is shutting down...")

app = FastAPI(
    title="RAG Chatbot API",
    description="Backend for RAG Chatbot",
    version="1.1.0",
    lifespan=lifespan
)


# FIXED CORS: Specified origins explicitly and fixed wildcard conflict with credentials
origins = [
    "http://localhost:3000",
    "http://localhost:8000",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8000",
    "http://localhost:8501",  # Streamlit default port
    "http://127.0.0.1:8501",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router.router)
app.include_router(admin_router.router)

@app.get("/")
async def root():
    return {"status": "online", "docs": "/docs"}

if __name__ == "__main__":
    # Listening on 0.0.0.0 is often more robust for local discovery
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
