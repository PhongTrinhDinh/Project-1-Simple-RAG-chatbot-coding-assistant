# Hệ thống Trợ lý ảo Hỗ trợ học lập trình (RAG AI Assistant)

Hệ thống trợ lý ảo thông minh được thiết kế để hỗ trợ người dùng học tập và tra cứu kiến thức lập trình dựa trên kỹ thuật **RAG (Retrieval-Augmented Generation)** và các **Mô hình ngôn ngữ lớn (LLM)** tiên tiến.

---

## 📌 Mục lục
1. [Giới thiệu dự án](#-giới-thiệu-dự-án)
2. [Kiến trúc và Công nghệ](#-kiến-trúc-và-công-nghệ)
3. [Các thách thức hệ thống](#-các-thách-thức-hệ-thống)
4. [Tính năng trong tương lai](#-tính-năng-trong-tương-lai)
5. [Hướng dẫn cài đặt](#-hướng-dẫn-cài-đặt)
6. [Cách chạy dự án](#-cách-chạy-dự-án)
7. [Hướng dẫn sử dụng](#-hướng-dẫn-sử-dụng)
8. [Kịch bản kiểm thử và Đánh giá](#-kịch-bản-kiểm-thử-và-đánh-giá)

---

## 🤖 Giới thiệu dự án

Dự án này xây dựng một hệ thống chatbot thông minh, có khả năng "đọc" và "hiểu" các tài liệu lập trình (như tài liệu hướng dẫn Python, thư viện, giáo trình PDF) để trả lời câu hỏi của người dùng một cách chính xác và có trích dẫn nguồn cụ thể.

**Hệ thống làm được gì?**
*   **Hỏi đáp chính xác:** Trả lời các câu hỏi chuyên sâu về lập trình dựa trên dữ liệu thực tế thay vì chỉ dựa vào kiến thức có sẵn của LLM.
*   **Trích dẫn nguồn:** Mỗi câu trả lời đều đi kèm nguồn tài liệu, trang cụ thể để người học dễ dàng kiểm chứng và đọc thêm.
*   **Quản lý hội thoại:** Hỗ trợ lưu vết hội thoại trong phiên làm việc (Session) để duy trì ngữ cảnh.
*   **Xử lý đa tài liệu:** Tự động phân tách và lập chỉ mục hàng loạt tài liệu PDF trong kho dữ liệu.

---

## 🏗 Kiến trúc và Công nghệ Chi tiết

Hệ thống được xây dựng trên một ngăn xếp công nghệ (tech stack) hiện đại, tối ưu hóa cho hiệu suất và khả năng mở rộng. Dưới đây là danh sách đầy đủ các công nghệ được sử dụng:

### 1. Tầng Giao diện & Trải nghiệm người dùng (Frontend)
*   **Streamlit:** Framework chính để xây dựng giao diện web nhanh chóng bằng Python.
*   **Streamlit-chat:** Thư viện mở rộng tối ưu hóa việc hiển thị tin nhắn chatbot.
*   **Requests:** Xử lý các yêu cầu HTTP từ giao diện tới Backend.

### 2. Tầng Điều phối & API (Backend)
*   **FastAPI:** Framework web hiệu năng cao (async) đóng vai trò là xương sống kết nối các dịch vụ.
*   **Uvicorn:** ASGI server để khởi chạy ứng dụng FastAPI với tốc độ tối đa.
*   **Pydantic (v2):** Kiểm tra dữ liệu (data validation) và định nghĩa các schema cho API.
*   **Python-dotenv:** Quản lý các biến môi trường và cấu hình bảo mật (.env).

### 3. Tầng RAG & Điều phối AI (AI Orchestration)
*   **LangChain Ecosystem:**
    *   `LangChain Core/Community`: Khung làm việc chính để kết nối các thành phần AI.
    *   `LangChain-Google-GenAI`: Tích hợp mô hình Google Gemini.
    *   `LangChain-HuggingFace`: Tích hợp các mô hình embedding và transformer từ HuggingFace.
    *   `LangChain-Chroma`: Kết nối và quản lý Vector Database.
    *   `LangChain Text Splitters`: Công cụ phân mảnh văn bản thông minh.
*   **LangGraph:** Sử dụng để xây dựng các luồng làm việc (workflow) AI phức tạp dưới dạng đồ thị trạng thái (stateful agents).
*   **FlashRank:** Thư viện Reranking siêu nhanh để tối ưu hóa kết quả tìm kiếm tài liệu trước khi đưa vào LLM.
*   **Sentence-Transformers:** Thư viện nền tảng để chạy các mô hình nhúng (embeddings) chất lượng cao cục bộ.

### 4. Tầng Thu thập & Tiền xử lý Dữ liệu (Scraping & Cleaning)
*   **Playwright:** Công cụ tự động hóa trình duyệt mạnh mẽ, dùng để cào dữ liệu từ các trang web động (JavaScript-heavy).
*   **BeautifulSoup4 (bs4):** Thư viện phân tích cú pháp HTML/XML, giúp bóc tách nội dung chính từ mã nguồn web.
*   **Markdownify:** Chuyển đổi mã HTML sau khi làm sạch sang định dạng Markdown để tối ưu hóa việc đọc và xử lý của LLM.
*   **PyPDF:** Thư viện xử lý và trích xuất văn bản từ các tệp PDF chuyên nghiệp.

### 5. Tầng Mô hình Ngôn ngữ & Nhúng (LLM & Embeddings)
*   **LLM:** `Google Gemini 3 Flash` - Cung cấp khả năng suy luận mạnh mẽ, tốc độ cao và hỗ trợ ngữ cảnh lớn.
*   **Embeddings:** `all-MiniLM-L6-v2` - Mô hình chuyển đổi văn bản thành vector vector đa năng và hiệu quả.

### 6. Tầng Lưu trữ & Cơ sở dữ liệu (Storage)
*   **Vector Database:** `ChromaDB` - Cơ sở dữ liệu chuyên dụng để lưu trữ và truy vấn vector ngữ nghĩa.
*   **SQLAlchemy:** ORM mạnh mẽ được sử dụng để quản lý dữ liệu quan hệ (nếu có) hoặc tích hợp với các bộ lưu trữ dữ liệu khác.

### 7. Công cụ & Tiện ích bổ sung
*   **Logging:** Hệ thống log tùy chỉnh dựa trên thư viện `logging` của Python để theo dõi hoạt động của hệ thống.
*   **Tqdm:** Hiển thị thanh tiến trình khi xử lý dữ liệu hàng loạt.
*   **HTTPX:** Thư viện client HTTP hiện đại, hỗ trợ async cho các tác vụ gọi API ngoài.
*   **PyYAML:** Xử lý các tệp cấu hình định dạng YAML.

---

## ⚖ Các thách thức hệ thống

*   **Xử lý cấu trúc PDF phức tạp:** Việc trích xuất chính xác bảng biểu và sơ đồ trong tài liệu lập trình vẫn còn gặp khó khăn với các công cụ parsing truyền thống.
*   **Độ trễ hệ thống:** Quá trình embedding và truy vấn LLM có thể mất thời gian nếu tập dữ liệu cực lớn hoặc kết nối mạng không ổn định.
*   **Hallucination (Ảo tưởng):** Mặc dù đã dùng RAG, LLM đôi khi vẫn có thể tự tạo ra câu trả lời nếu ngữ cảnh cung cấp không đủ rõ ràng.

---

## 🚀 Tính năng trong tương lai

*   **Multimodal RAG:** Hỗ trợ xử lý hình ảnh, biểu đồ trong tài liệu để giải thích các sơ đồ kiến trúc phần mềm.
*   **Code Sandbox:** Tích hợp môi trường chạy thử code trực tiếp trên giao diện để kiểm chứng các đoạn code mà AI tạo ra.
*   **Cải thiện Retrieval:** Áp dụng kỹ thuật Reranking (như FlashRank) để chọn lọc những đoạn văn bản quan trọng nhất trước khi gửi tới LLM.
*   **Tích hợp LMS:** Kết nối với các hệ thống quản lý học tập như Moodle hoặc Canvas.

---

## ⚙ Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống
*   Python 3.10 trở lên.
*   Một API Key từ [Google AI Studio](https://aistudio.google.com/).

### 2. Cài đặt các thư viện
Tạo môi trường ảo và cài đặt các phụ thuộc:
```bash
python -m venv .venv
source .venv/bin/activate  # Trên Windows dùng: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Cấu hình biến môi trường
Tạo file `.env` tại thư mục gốc của dự án và thêm key của bạn:
```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

---

## 🏃 Cách chạy dự án

Dự án đã được tích hợp script khởi chạy đồng thời cả Backend và Frontend:

```bash
python run.py
```

Sau khi chạy thành công:
*   **Frontend (Giao diện người dùng):** `http://localhost:8501`
*   **Backend API (Swagger UI):** `http://127.0.0.1:8000/docs`

---

## 📖 Hướng dẫn sử dụng

1.  **Chuẩn bị dữ liệu:** Đảm bảo các tệp tài liệu PDF bạn muốn học tập nằm trong thư mục `data/raw/`.
2.  **Đặt câu hỏi:** Nhập câu hỏi của bạn vào ô chat ở giao diện Streamlit (ví dụ: "Cách định nghĩa một function trong Python?").
3.  **Xem kết quả:** Hệ thống sẽ hiển thị câu trả lời kèm theo các **Nguồn trích dẫn** (bấm vào "Xem nguồn" để biết thông tin chi tiết từ trang nào của tài liệu).
4.  **Quản lý:** Bạn có thể nhấn "Xóa lịch sử hội thoại" ở sidebar để bắt đầu một phiên thảo luận mới.

---

## 🧪 Kịch bản kiểm thử và Đánh giá

### 1. Kịch bản kiểm thử (Test Scenarios)
Dự án được xây dựng với các kịch bản kiểm thử tự động (Unit Tests) sử dụng thư viện `pytest`:
*   **Kiểm thử API Chat (`test_chat_api.py`):** Kiểm tra tính năng tạo phản hồi dựa trên dữ liệu mẫu được đưa vào Vector Store. Đảm bảo hệ thống trả lời đúng ngữ cảnh, có sinh ra thông tin chính xác từ dữ liệu truyền vào và có đính kèm nguồn trích dẫn hợp lệ.
*   **Kiểm thử Data Pipeline (`test_data_pipeline.py`):** Kiểm tra quá trình thu thập và tiền xử lý dữ liệu (ingestion). Đảm bảo pipeline có thể thu thập nội dung (ví dụ từ URL), phân mảnh văn bản (chunking) chính xác và trích xuất đúng các metadata như nguồn gốc (source) và trích dẫn (citation).
*   **Kiểm thử Admin API (`test_admin_api.py`):** Xác minh các endpoint quản trị hoạt động bình thường (ví dụ: lấy thống kê hệ thống, kiểm tra cơ sở dữ liệu).

### 2. Đánh giá chất lượng hệ thống RAG (Evaluation)
Hệ thống chatbot RAG được đánh giá dựa trên các tiêu chí cốt lõi (RAG Metrics) và trải nghiệm thực tế:
*   **Độ chính xác truy xuất (Context Precision & Recall):** Khả năng hệ thống tìm ra chính xác các đoạn văn bản (chunks) chứa câu trả lời cho câu hỏi. Việc áp dụng mô hình nhúng `all-MiniLM-L6-v2` kết hợp `FlashRank` giúp cải thiện đáng kể độ chính xác và tự động đưa các kết quả liên quan nhất lên đầu.
*   **Mức độ trung thành (Faithfulness):** Đánh giá việc sinh văn bản của LLM (`Google Gemini 3 Flash`). Đảm bảo câu trả lời sinh ra hoàn toàn dựa trên ngữ cảnh cung cấp từ tài liệu đã nạp, giảm thiểu tối đa hiện tượng ảo giác (hallucination) thường gặp ở các LLM thông thường.
*   **Tính liên quan của câu trả lời (Answer Relevance):** Đảm bảo câu trả lời đi trực tiếp vào trọng tâm câu hỏi của người dùng, không bị lan man hay cung cấp các thông tin không cần thiết.
*   **Thời gian phản hồi (Latency):** Đánh giá tốc độ truy xuất từ ChromaDB và tốc độ suy luận của mô hình LLM. Giao diện dạng Streaming Chat giúp tăng trải nghiệm người dùng với độ trễ từ lúc đặt câu hỏi đến khi xuất hiện ký tự đầu tiên là cực kỳ thấp.
