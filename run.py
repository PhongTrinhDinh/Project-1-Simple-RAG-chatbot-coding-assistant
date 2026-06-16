import subprocess
import sys
import time
import os
import signal

def run_app():
    # 1. Định nghĩa các câu lệnh
    # Sử dụng sys.executable để đảm bảo dùng đúng môi trường ảo hiện tại
    backend_cmd = [sys.executable, "-m", "backend.main"]
    frontend_cmd = [sys.executable, "-m", "streamlit", "run", "frontend/app.py"]

    # Thiết lập PYTHONPATH để Backend tìm thấy các module
    env = os.environ.copy()
    env["PYTHONPATH"] = "."

    print("🚀 Đang khởi động RAG Chatbot System...")

    # 2. Khởi động Backend
    print("--- [1/2] Đang khởi động Backend (FastAPI)...")
    backend_process = subprocess.Popen(
        backend_cmd, 
        env=env,
        stdout=None, # Hiển thị log ra console
        stderr=None
    )

    # Đợi một chút để Backend kịp khởi động trước khi mở Frontend
    time.sleep(3)

    # 3. Khởi động Frontend
    print("--- [2/2] Đang khởi động Frontend (Streamlit)...")
    frontend_process = subprocess.Popen(
        frontend_cmd,
        env=env
    )

    print("\n✅ Cả hai hệ thống đang chạy!")
    print("👉 Backend: http://127.0.0.1:8000")
    print("👉 Frontend: http://localhost:8501")
    print("\nBấm Ctrl+C để dừng toàn bộ hệ thống.\n")

    try:
        # Giữ script chạy để quản lý 2 tiến trình con
        while True:
            time.sleep(1)
            # Kiểm tra nếu một trong hai bị sập thì báo lỗi
            if backend_process.poll() is not None:
                print("❌ Backend đã dừng đột ngột.")
                break
            if frontend_process.poll() is not None:
                print("❌ Frontend đã dừng đột ngột.")
                break
    except KeyboardInterrupt:
        print("\n🛑 Đang dừng hệ thống...")
    finally:
        # Đóng cả hai khi thoát
        backend_process.terminate()
        frontend_process.terminate()
        print("👋 Tạm biệt!")

if __name__ == "__main__":
    run_app()
