import streamlit as st
import requests
import uuid
import time

# Config
st.set_page_config(page_title="RAG AI Assistant", layout="centered", page_icon="🤖")

# Session state initialization
if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
     
# Backend URL
BACKEND_URL = "http://127.0.0.1:8000/chat/ask"
ADMIN_URL = "http://127.0.0.1:8000/admin"

# Main page layout
st.title("🤖 RAG Chatbot Assistant")
st.subheader("Hỏi đáp thông minh dựa trên tài liệu của bạn")

# Sidebar
with st.sidebar:
    st.header("⚙️ Quản lý hệ thống")
    st.info(f"**Session ID:**\n`{st.session_state.session_id}`")
    
    if st.button("🗑️ Xóa lịch sử hội thoại", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    
    # Knowledge Ingestion Section
    st.markdown("### 📥 Nạp thêm tri thức")
    new_url = st.text_input("Nhập URL bài viết hoặc đường dẫn PDF:", placeholder="https://example.com/info")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🚀 Nạp URL", use_container_width=True):
            if new_url:
                with st.spinner("Đang gửi..."):
                    try:
                        res = requests.post(f"{ADMIN_URL}/ingest-web", json={"url": new_url})
                        if res.status_code == 200:
                            st.success("Đang xử lý ngầm!")
                        else:
                            st.error(f"Lỗi: {res.status_code}")
                    except Exception as e:
                        st.error(f"Lỗi kết nối: {str(e)}")
            else:
                st.warning("Nhập URL trước!")
                
    with col2:
        if st.button("📁 Sync JSON", use_container_width=True):
            with st.spinner("Đang quét..."):
                try:
                    res = requests.post(f"{ADMIN_URL}/sync-from-json")
                    if res.status_code == 200:
                        st.success("Đã bắt đầu sync!")
                    else:
                        st.error("Lỗi sync.")
                except Exception as e:
                    st.error(f"Lỗi kết nối: {str(e)}")

    if st.button("📄 Sync All Static PDFs", use_container_width=True):
        with st.spinner("Đang quét thư mục PDF..."):
            try:
                res = requests.post(f"{ADMIN_URL}/sync-static-pdfs")
                if res.status_code == 200:
                    st.success("Đã bắt đầu nạp toàn bộ PDF tĩnh!")
                else:
                    st.error("Lỗi nạp PDF.")
            except Exception as e:
                st.error(f"Lỗi kết nối: {str(e)}")

    st.divider()
    st.markdown("### 📖 Hướng dẫn")
    st.markdown("1. Nhập câu hỏi vào ô chat bên dưới.")
    st.markdown("2. Hệ thống sẽ tìm trong tài liệu và trả lời.")
    st.markdown("3. Các khối mã (code) có sẵn nút Copy.")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        if "sources" in message and message['sources']:
            with st.expander("📚 Xem nguồn trích dẫn"):
                for idx, doc in enumerate(message['sources']):
                    metadata = doc.get('metadata', {})
                    source_name = metadata.get("title", f"Tài liệu {idx + 1}")
                    source_url = metadata.get('source', '#')
                    page_label = metadata.get('page_label', '')
                    page_info = f" (Trang {page_label})" if page_label else ""
                    st.write(f"- **{source_name}{page_info}**: [Xem nguồn]({source_url})")
                    
# Chat input logic
if prompt := st.chat_input("Nhập câu hỏi của bạn tại đây..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("*(Đang suy nghĩ...)*")
        
        try:
            payload = {"query": prompt, "session_id": st.session_state.session_id}
            response = requests.post(BACKEND_URL, json=payload, timeout=90)
            
            if response.status_code == 200:
                data = response.json()
                answer = data.get("answer", "Không nhận được câu trả lời.")
                sources = data.get("source_documents", [])
                message_placeholder.markdown(answer)
                
                if sources:
                    with st.expander("📚 Xem nguồn trích dẫn"):
                        for idx, doc in enumerate(sources):
                            metadata = doc.get('metadata', {})
                            source_name = metadata.get("title", f"Tài liệu {idx + 1}")
                            source_url = metadata.get('source', '#')
                            page_label = metadata.get('page_label', '')
                            page_info = f" (Trang {page_label})" if page_label else ""
                            st.write(f"- **{source_name}{page_info}**: [Xem nguồn]({source_url})")
                
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
            else:
                error_msg = f"Lỗi từ server: {response.status_code}"
                message_placeholder.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
        except Exception as e:
            error_msg = f"Lỗi kết nối: {str(e)}"
            message_placeholder.error(error_msg)
