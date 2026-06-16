import os
import sys
from dotenv import load_dotenv

# Thêm thư mục gốc vào sys.path để import được core_rag
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core_rag.vector_store import VectorStoreManager
from core_rag.retriever import RAGRetriever
from core_rag.generator import RAGGenerator

def extract_and_evaluate():
    load_dotenv()
    print("Initializing RAG components...")
    v_manager = VectorStoreManager(persist_dir="data/processed/chroma_db")
    retriever = RAGRetriever(vector_store_manager=v_manager)
    generator = RAGGenerator(retriever=retriever, model_name=os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"))

    test_queries = [
        "Làm thế nào để khai báo một biến con trỏ trong C++?",
        "Sự khác biệt cơ bản giữa tham chiếu (reference) và con trỏ (pointer) trong C++ là gì?",
        "Để quản lý bộ nhớ động an toàn trong C++ khi làm việc với mảng đối tượng, tôi nên dùng loại Smart Pointer nào và cú pháp khởi tạo ra sao?",
        "Giải thích cách kết hợp std::unique_ptr với std::move khi truyền quyền sở hữu đối tượng vào một hàm.",
        "Hàm std::memory_teleport trong thư viện chuẩn C++20 được sử dụng để làm gì?",
        "Tại sao ngôn ngữ C++ lại khuyên dùng từ khóa 'interface' thay cho 'class' khi khai báo lớp trừu tượng?"
    ]

    print("Generating responses...")
    with open("data/evaluation/eval_output.txt", "w", encoding="utf-8") as f:
        for q in test_queries:
            f.write(f"QUESTION: {q}\n")
            raw_docs = retriever.retrieve(q)
            context_str = "\n".join([doc.page_content for doc in raw_docs])
            f.write(f"CONTEXT EXTRACTED: {len(context_str)} characters\n")
            answer = generator.generate_answer(q, session_id="eval_session")
            f.write(f"RESPONSE:\n{answer}\n")
            f.write("-" * 50 + "\n")
    print("Done! Results saved to eval_output.txt")

if __name__ == "__main__":
    extract_and_evaluate()
