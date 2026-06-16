import os
from typing import Optional
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from core_rag.retriever import RAGRetriever
from core_rag.logging_utils import get_logger

# Load environment variables from .env file
load_dotenv()

logger = get_logger(__name__)

class RAGGenerator:
    """
    Generator module that uses Google Gemini to answer questions 
    based on the context retrieved from the Vector Store.
    """
    
    PROMPT_TEMPLATE = """
Bạn là một trợ lý ảo thông minh và trung thực. Hãy trả lời câu hỏi của người dùng dựa TRỰC TIẾP trên thông tin ngữ cảnh được cung cấp dưới đây.

YÊU CẦU:
1. Nếu thông tin không có trong ngữ cảnh, hãy nói "Tôi xin lỗi, nhưng thông tin này không có trong tài liệu của tôi." Đừng cố gắng tự tạo ra câu trả lời.
2. Với mỗi ý quan trọng trong câu trả lời, bạn PHẢI trích dẫn nguồn bằng cách sử dụng định dạng [Tên nguồn](Link) được cung cấp trong phần "Source" của mỗi tài liệu.
3. Trình bày câu trả lời một cách mạch lạc, ngắn gọn, chuyên nghiệp và bằng tiếng Việt.
4. Nếu có các bước hướng dẫn, hãy sử dụng danh sách có thứ tự (1, 2, 3...).

---
LỊCH SỬ HỘI THOẠI TRƯỚC ĐÓ:
{chat_history}

---
NGỮ CẢNH:
{context}
---

CÂU HỎI HIỆN TẠI: 
{question}

TRẢ LỜI:
"""

    def __init__(self, retriever: RAGRetriever, model_name: str = "gemini-3-flash-preview", temperature: float = 0, api_key: Optional[str] = None):
        """
        Initializes the Generator.
        """
        self.retriever = retriever
        
        # Use provided API key or get from environment
        google_api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            logger.critical("GOOGLE_API_KEY not found in environment or .env file.")
            raise ValueError("GOOGLE_API_KEY not found. Please set it in your .env file.")

        logger.info(f"Initializing RAGGenerator with model: {model_name} (temp={temperature})")
        
        self.chat_histories = {} # Dictionary to store chat histories by session_id
        
        try:
            # Initialize Gemini LLM
            self.llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=google_api_key,
                temperature=temperature,
                max_retries=1,
                timeout=20
            )
            logger.info("Gemini LLM initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini LLM: {e}")
            raise
        
        self.prompt = ChatPromptTemplate.from_template(self.PROMPT_TEMPLATE)
        self.output_parser = StrOutputParser()
        
        # Define the LCEL Chain
        self.chain = self.prompt | self.llm | self.output_parser

    def _format_chat_history(self, session_id: str) -> str:
        history = self.chat_histories.get(session_id, [])
        if not history:
            return "Chưa có lịch sử."
        
        formatted = []
        # Keep only the last 5 turns to prevent context window overflow
        for role, text in history[-5:]:
            formatted.append(f"{'User' if role == 'user' else 'Assistant'}: {text}")
        return "\n".join(formatted)

    def generate_answer(self, query: str, session_id: str = "default") -> str:
        """
        Retrieves context and generates an answer for the user query.
        """
        logger.info(f"Generating answer for query: '{query}' (session: {session_id})")
        
        # Initialize memory for session if not exists
        if session_id not in self.chat_histories:
            self.chat_histories[session_id] = []
            
        # Get chat history
        chat_history_str = self._format_chat_history(session_id)
        
        # 1. Retrieve formatted context from the retriever
        context = self.retriever.get_formatted_context(query)
        
        if not context:
            logger.warning(f"No context found for query: '{query}'")
            return "Tôi không tìm thấy thông tin liên quan trong cơ sở dữ liệu để trả lời câu hỏi này."

        try:
            logger.debug(f"Sending prompt to LLM...")
            # 2. Run the chain
            response = self.chain.invoke({
                "context": context,
                "question": query,
                "chat_history": chat_history_str
            })
            logger.info("Answer generated successfully.")
            
            # Save to memory
            self.chat_histories[session_id].append(("user", query))
            self.chat_histories[session_id].append(("assistant", response))
            
            return response
        except Exception as e:
            logger.error(f"Failed to generate answer for query '{query}': {e}")
            return f"Đã xảy ra lỗi trong quá trình xử lý câu trả lời: {str(e)}"

if __name__ == "__main__":
    # Integration test for Generator
    from core_rag.vector_store import VectorStoreManager
    
    try:
        # 1. Setup components
        v_manager = VectorStoreManager(persist_dir="data/processed/chroma_db")
        retriever = RAGRetriever(vector_store_manager=v_manager)
        generator = RAGGenerator(retriever=retriever)
        
        # 2. Ask a question
        query = "Python là gì?"
        answer = generator.generate_answer(query)
        
        print("\n" + "="*50)
        print(f"QUESTION: {query}")
        print("-" * 50)
        print(f"ANSWER:\n{answer}")
        print("="*50)
        
    except Exception as e:
        print(f"Test failed: {e}")
        print("\nTIP: Make sure you have created a .env file with GOOGLE_API_KEY=your_key_here")
