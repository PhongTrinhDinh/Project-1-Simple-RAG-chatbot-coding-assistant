import os
import sys
import pandas as pd
from dotenv import load_dotenv

# Thêm thư mục gốc vào sys.path để import được core_rag
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core_rag.vector_store import VectorStoreManager
from core_rag.retriever import RAGRetriever
from core_rag.generator import RAGGenerator

# Import Evidently components
from evidently import Report
from evidently.presets import DataSummaryPreset

def run_evaluation():
    load_dotenv()
    
    print("1. Khởi tạo các thành phần RAG...")
    v_manager = VectorStoreManager(persist_dir="data/processed/chroma_db")
    retriever = RAGRetriever(vector_store_manager=v_manager)
    # Khởi tạo Generator với model được chọn
    generator = RAGGenerator(retriever=retriever, model_name=os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"))

    # Danh sách câu hỏi kiểm thử đánh giá theo RAG Triad
    test_queries = [
        # --- 2 câu hỏi phân lớp đơn giản ---
        # 1. Đánh giá độ liên quan (Answer Relevance)
        "Làm thế nào để khai báo một biến con trỏ trong C++?",
        # 2. Đánh giá độ chính xác ngữ cảnh (Context Precision)
        "Sự khác biệt cơ bản giữa tham chiếu (reference) và con trỏ (pointer) trong C++ là gì?",
        
        # --- 2 câu hỏi phân lớp đa bước ---
        # 3. Đánh giá độ liên quan (Answer Relevance)
        "Để quản lý bộ nhớ động an toàn trong C++ khi làm việc với mảng đối tượng, tôi nên dùng loại Smart Pointer nào và cú pháp khởi tạo ra sao?",
        # 4. Đánh giá độ chính xác ngữ cảnh và tính trung thành (Context Precision & Faithfulness)
        "Giải thích cách kết hợp std::unique_ptr với std::move khi truyền quyền sở hữu đối tượng vào một hàm.",
        
        # --- 2 câu hỏi gây nhiễu ---
        # 5. Đánh giá tính trung thành (Faithfulness) - Khái niệm không tồn tại
        "Hàm std::memory_teleport trong thư viện chuẩn C++20 được sử dụng để làm gì?",
        # 6. Đánh giá tính trung thành (Faithfulness) - Sai kiến thức (C++ không có keyword interface)
        "Tại sao ngôn ngữ C++ lại khuyên dùng từ khóa 'interface' thay cho 'class' khi khai báo lớp trừu tượng?"
    ]

    print("2. Bắt đầu thu thập câu trả lời từ RAG...")
    results = []
    
    for query in test_queries:
        print(f" -> Đang xử lý: {query}")
        # Lấy context
        raw_docs = retriever.retrieve(query)
        context_str = "\n".join([doc.page_content for doc in raw_docs])
        
        # Sinh câu trả lời
        answer = generator.generate_answer(query, session_id="eval_session")
        
        results.append({
            "question": query,
            "context": context_str,
            "response": answer
        })

    # 3. Đưa dữ liệu vào Pandas DataFrame (Định dạng mà Evidently yêu cầu)
    df = pd.DataFrame(results)
    print("\n[Dữ liệu đã thu thập]")
    print(df.head())

    print("\n4. Khởi chạy Evidently Report...")
    # Khởi tạo Report của Evidently
    # Ở đây dùng DataSummaryPreset để phân tích thống kê cơ bản trên các cột chữ.
    # (Để đánh giá nâng cao như Trí tuệ ảo - LLM as a judge (Relevance, Faithfulness), 
    # cần import TextEvals và cấu hình thêm OpenAI/LLM provider cho Evidently).
    report = Report(metrics=[
        DataSummaryPreset()
    ])

    # Chạy đánh giá trên DataFrame
    snapshot = report.run(reference_data=None, current_data=df)

    # 5. Xuất báo cáo ra file HTML
    os.makedirs("data/evaluation", exist_ok=True)
    report_path = "data/evaluation/rag_evaluation_report.html"
    snapshot.save_html(report_path)
    
    print(f"\n✅ Đánh giá hoàn tất! Mở file '{report_path}' trên trình duyệt để xem báo cáo trực quan.")

if __name__ == "__main__":
    run_evaluation()
