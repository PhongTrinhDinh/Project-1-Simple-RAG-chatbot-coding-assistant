import os
import re
import hashlib
import time
import random
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse
import tempfile

import requests
from playwright.async_api import async_playwright
from playwright_stealth import Stealth
from bs4 import BeautifulSoup
from markdownify import markdownify
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core_rag.logging_utils import get_logger

logger = get_logger(__name__)

class DataPipeline:
    RAW_JSON_PATH = os.path.join("data", "raw", "raw_html.jsonl")

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, max_workers: int = 5):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_workers = max_workers
        self.timestamp = datetime.now().strftime("%Y-%m-%d")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.RAW_JSON_PATH), exist_ok=True)
        
        # Migrate old JSON if exists
        old_json_path = os.path.join("data", "raw", "raw_html.json")
        if os.path.exists(old_json_path) and not os.path.exists(self.RAW_JSON_PATH):
            try:
                with open(old_json_path, "r", encoding="utf-8") as f:
                    old_data = json.load(f)
                with open(self.RAW_JSON_PATH, "w", encoding="utf-8") as f:
                    for item in old_data:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                logger.info(f"Migrated {old_json_path} to {self.RAW_JSON_PATH}")
            except Exception as e:
                logger.error(f"Failed to migrate old JSON: {e}")

        logger.info(f"DataPipeline initialized. Raw storage: {self.RAW_JSON_PATH}")

    def _generate_id(self, content: str) -> str:
        return hashlib.md5(content.encode()).hexdigest()

    async def scrape_url_async(self, context, url: str, max_retries: int = 3) -> Optional[Dict[str, Any]]:
        """
        Giai đoạn 1: Thu hoạch (Harvesting) - Bất đồng bộ với 1 Browser duy nhất
        """
        attempt = 0
        while attempt < max_retries:
            try:
                page = await context.new_page()
                await Stealth().apply_stealth_async(page)

                # Block media to speed up
                await page.route("**/*.{png,jpg,jpeg,gif,svg,mp4,webm,woff,woff2,ttf}", lambda route: route.abort())

                logger.info(f"Scraping raw HTML from {url} (Attempt {attempt + 1})")
                await page.goto(url, wait_until="load", timeout=30000)
                
                # Wait for stability
                try:
                    await page.wait_for_load_state("networkidle", timeout=5000)
                except:
                    pass

                raw_html = await page.content()
                title = await page.title()
                await page.close()

                return {
                    "url": url,
                    "title": title,
                    "timestamp": self.timestamp,
                    "raw_html": raw_html
                }

            except Exception as e:
                attempt += 1
                wait_time = (2 ** attempt) + random.random()
                logger.warning(f"Scrape failed for {url}: {e}. Retrying in {wait_time:.2f}s...")
                await asyncio.sleep(wait_time)
                try:
                    await page.close()
                except:
                    pass

        logger.error(f"Failed to harvest {url} after {max_retries} attempts.")
        return None

    def save_to_raw_jsonl(self, new_items: List[Dict[str, Any]]):
        """
        Lưu trữ dữ liệu thô dạng JSON Lines để tiết kiệm RAM.
        """
        existing_urls = set()
        if os.path.exists(self.RAW_JSON_PATH):
            try:
                with open(self.RAW_JSON_PATH, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            try:
                                data = json.loads(line)
                                existing_urls.add(data.get("url"))
                            except:
                                pass
            except Exception as e:
                logger.error(f"Error reading {self.RAW_JSON_PATH}: {e}")

        # Chỉ ghi những URL mới
        unique_new_items = {}
        for item in new_items:
            if item["url"] not in existing_urls:
                unique_new_items[item["url"]] = item

        if not unique_new_items:
            logger.info("No new unique URLs to save.")
            return

        try:
            with open(self.RAW_JSON_PATH, "a", encoding="utf-8") as f:
                for item in unique_new_items.values():
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            logger.info(f"Appended {len(unique_new_items)} items to {self.RAW_JSON_PATH}")
        except Exception as e:
            logger.error(f"Error writing to {self.RAW_JSON_PATH}: {e}")

    def _transform_single_html(self, item: Dict[str, Any]) -> Optional[Document]:
        url = item["url"]
        html = item["raw_html"]
        title = item.get("title", url)

        try:
            soup = BeautifulSoup(html, "html.parser")
            # Clean noise
            for tag in soup.find_all(['script', 'style', 'nav', 'footer', 'header', 'aside', 'form', 'button', 'iframe']):
                tag.decompose()

            # Extract main content
            main_content = soup.find('article') or soup.find('main') or soup.find('div', class_=re.compile(r'content|article|post')) or soup.find('body')
            
            if main_content:
                markdown_text = markdownify(str(main_content), heading_style="ATX").strip()
                markdown_text = re.sub(r'\n{3,}', '\n\n', markdown_text)

                return Document(
                    page_content=markdown_text,
                    metadata={
                        "source": url,
                        "title": title,
                        "type": "web",
                        "doc_id": self._generate_id(markdown_text)
                    }
                )
        except Exception as e:
            logger.error(f"Failed to transform {url}: {e}")
            
        return None

    async def transform_json_to_documents_async(self, items_to_process: List[Dict[str, Any]] = None) -> List[Document]:
        """
        Giai đoạn 2: Đọc từ JSONL (hoặc items truyền vào) và chạy CPU-bound tasks qua to_thread để không chặn event loop.
        """
        data_map = {}
        if items_to_process is not None:
            logger.info(f"Transforming {len(items_to_process)} newly harvested HTML items to Markdown documents...")
            for item in items_to_process:
                data_map[item["url"]] = item
        else:
            if not os.path.exists(self.RAW_JSON_PATH):
                logger.warning(f"No raw JSONL found at {self.RAW_JSON_PATH}")
                return []

            logger.info(f"Transforming all raw HTML from JSONL to Markdown documents...")
            try:
                with open(self.RAW_JSON_PATH, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            try:
                                item = json.loads(line)
                                data_map[item["url"]] = item
                            except:
                                pass
            except Exception as e:
                logger.error(f"Error reading JSONL: {e}")
                return []

        try:    # Sử dụng asyncio.to_thread để tránh block event loop
            tasks = []
            for item in data_map.values():
                task = asyncio.to_thread(self._transform_single_html, item)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks)
            documents = [doc for doc in results if doc]
            
            logger.info(f"Successfully transformed {len(documents)} web documents.")
            return documents
        except Exception as e:
            logger.error(f"Error during transformation: {e}")
            return []

    def process_pdf(self, file_path_or_url: str) -> List[Document]:
        """PDF processing remains synchronous, but will run in thread."""
        logger.info(f"Processing PDF: {file_path_or_url}")
        is_url = urlparse(file_path_or_url).scheme in ('http', 'https')
        temp_path = None

        try:
            if is_url:
                response = requests.get(file_path_or_url, timeout=20)
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(response.content)
                    temp_path = tmp.name
                loader_path = temp_path
            else:
                loader_path = file_path_or_url

            loader = PyMuPDFLoader(loader_path)
            pages = loader.load()

            title = os.path.basename(file_path_or_url)
            final_pages = []
            for i, page in enumerate(pages):
                page.metadata.update({
                    "source": file_path_or_url,
                    "title": title,
                    "page_label": i + 1,
                    "type": "pdf"
                })
                if page.page_content.strip():
                    final_pages.append(page)

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            return final_pages
        except Exception as e:
            logger.error(f"Error PDF {file_path_or_url}: {e}")
            return []

    def chunk_documents(self, docs: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        for i, chunk in enumerate(chunks):
            source_name = chunk.metadata.get("title", "Source")
            page_info = f", Page {chunk.metadata['page_label']}" if "page_label" in chunk.metadata else ""
            chunk.metadata["citation"] = f"[{source_name}{page_info}]({chunk.metadata['source']})"
        return chunks

    async def run_pipeline(self, sources: List[str]) -> List[Document]:
        """
        Luồng chính xử lý dạng async.
        """
        logger.info(f"Starting staged pipeline with {len(sources)} sources.")
        
        urls = [s.strip() for s in sources if s.strip().startswith('http') and not s.lower().endswith('.pdf')]
        pdfs = [s.strip() for s in sources if s.lower().endswith('.pdf') or (os.path.exists(s) and s.lower().endswith('.pdf'))]

        # 1. Harvest URLs
        if urls:
            raw_data_items = []
            try:
                def run_playwright_in_thread(url_list):
                    import asyncio
                    import sys
                    # Ensure ProactorEventLoop is used on Windows in this new thread
                    if sys.platform == 'win32':
                        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
                    
                    async def _scrape_all():
                        items = []
                        async with async_playwright() as p:
                            browser = await p.chromium.launch(headless=True)
                            context = await browser.new_context(
                                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
                            )
                            sem = asyncio.Semaphore(self.max_workers)
                            
                            async def fetch_with_sem(url):
                                async with sem:
                                    return await self.scrape_url_async(context, url)

                            tasks = [fetch_with_sem(u) for u in url_list]
                            results = await asyncio.gather(*tasks)
                            
                            for res in results:
                                if res:
                                    items.append(res)
                            await browser.close()
                        return items
                        
                    return asyncio.run(_scrape_all())

                raw_data_items = await asyncio.to_thread(run_playwright_in_thread, urls)
            except Exception as e:
                logger.error(f"Error initializing async playwright: {e}")
            
            if raw_data_items:
                self.save_to_raw_jsonl(raw_data_items)

        # 2. Transform web data
        web_docs = []
        if urls and 'raw_data_items' in locals() and raw_data_items:
            web_docs = await self.transform_json_to_documents_async(items_to_process=raw_data_items)
        
        # 3. Process PDF data in threads
        pdf_docs = []
        if pdfs:
            tasks = [asyncio.to_thread(self.process_pdf, p) for p in pdfs]
            results = await asyncio.gather(*tasks)
            for res in results:
                pdf_docs.extend(res)

        all_docs = web_docs + pdf_docs
        if not all_docs:
            return []

        return self.chunk_documents(all_docs)

if __name__ == "__main__":
    pipeline = DataPipeline()
    # Test with a single URL
    result = asyncio.run(pipeline.run_pipeline(["https://www.geeksforgeeks.org/cpp-pointers/"]))
    print(f"Pipeline complete. Created {len(result)} chunks.")
