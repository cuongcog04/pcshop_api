1. Cài thư viện: 
    pip install firebase-admin pandas numpy torch sentence-transformers scikit-learn
    pip install fastapi uvicorn
    pip install apscheduler
2. Retrain model.py nếu muốn 
3. Chạy server api.py
    python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
4. Đảm bảo ip của file lib/services/recommendation_service.dart là đúng của máy mình
    Để chắc hãy vào kiểm tra http://localhost:8000/docs
    Thấy màn hình Swagger UI (giao diện màu xanh lá cây có chữ FastAPI), nghĩa là server Python đang chạy
5. Chạy project Flutter và demo bth