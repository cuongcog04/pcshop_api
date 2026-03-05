import threading
import time
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pickle
import os
import json
import firebase_admin
from firebase_admin import credentials, firestore
from apscheduler.schedulers.background import BackgroundScheduler
import model  # Import file training cũ của bạn (đảm bảo file đó tên là trainer.py)

# --- Cấu hình Firebase ---
firebase_key = json.loads(os.environ["FIREBASE_KEY"])
if not firebase_admin._apps:
    cred = credentials.Certificate(firebase_key)
    firebase_admin.initialize_app(cred)
db = firestore.client()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SAVE_DIR = './saved_models'
scheduler = BackgroundScheduler()
scheduler.start()

# Biến toàn cục lưu trạng thái model
model_state = {
    "is_training": False,
    "last_trained": "Chưa train",
    "auto_update_interval": "manual" # manual, 24h, 7days...
}

# --- Load Model Logic ---
# Biến global để lưu model trong RAM
global_data = {
    "user_embeds": None,
    "item_embeds": None,
    "user_map": {},
    "item_map": {},
    "reverse_item_map": {},
    "top_popular_items": []
}

def load_models_to_memory():
    print("--- Reloading Models... ---")
    try:
        if os.path.exists(os.path.join(SAVE_DIR, 'user_embeds.npy')):
            global_data["user_embeds"] = np.load(os.path.join(SAVE_DIR, 'user_embeds.npy'))
            global_data["item_embeds"] = np.load(os.path.join(SAVE_DIR, 'item_embeds.npy'))
            
            with open(os.path.join(SAVE_DIR, 'id_mapping.pkl'), 'rb') as f:
                maps = pickle.load(f)
                global_data["user_map"] = maps['user_map']
                global_data["item_map"] = maps['item_map']
                global_data["reverse_item_map"] = maps['reverse_item_map']
                global_data["top_popular_items"] = maps.get('top_popular', [])
            
            model_state["last_trained"] = time.strftime('%Y-%m-%d %H:%M:%S')
            print("--- Models Loaded Successfully! ---")
        else:
            print("--- No model files found ---")
    except Exception as e:
        print(f"Error loading models: {e}")

# Load lần đầu khi khởi động
load_models_to_memory()

# --- Training Logic Wrapper ---
def run_training_task():
    global model_state
    if model_state["is_training"]:
        return
    
    print(">>> ADMIN TRIGGER: START TRAINING")
    model_state["is_training"] = True
    try:
        # Gọi hàm main của file trainer.py
        # Bạn cần sửa file trainer.py: Đổi dòng 'if __name__ == "__main__":' 
        # thành 'def train_pipeline():' và gọi nó ở đây.
        # Hoặc dùng cách gọi subprocess nếu không muốn sửa code cũ (nhưng import là tốt nhất)
        
        # Giả sử bạn đã bọc code trong trainer.py thành hàm run_training()
        # Ở đây tôi demo cách gọi trực tiếp code của bạn nếu bạn bọc nó lại.
        # Nếu chưa bọc, ta có thể dùng os.system (không khuyến khích nhưng nhanh)
        os.system("python model.py") 
        
        # Sau khi train xong, reload model vào RAM
        load_models_to_memory()
    except Exception as e:
        print(f"Training Failed: {e}")
    finally:
        model_state["is_training"] = False
        print(">>> TRAINING FINISHED")

# --- Admin Endpoints ---

class ScheduleRequest(BaseModel):
    interval_hours: int # 0 để tắt auto

@app.get("/admin/status")
async def get_status():
    return model_state

@app.post("/admin/retrain")
async def trigger_retrain(background_tasks: BackgroundTasks):
    if model_state["is_training"]:
        raise HTTPException(status_code=400, detail="Model is already training")
    
    background_tasks.add_task(run_training_task)
    return {"message": "Training started in background"}

@app.post("/admin/schedule")
async def set_schedule(req: ScheduleRequest):
    scheduler.remove_all_jobs()
    
    if req.interval_hours > 0:
        scheduler.add_job(run_training_task, 'interval', hours=req.interval_hours)
        model_state["auto_update_interval"] = f"Every {req.interval_hours} hours"
        return {"message": f"Auto-update set to every {req.interval_hours} hours"}
    else:
        model_state["auto_update_interval"] = "Manual"
        return {"message": "Auto-update disabled"}

# --- Recommendation Logic (Existing) ---
class RecommendationRequest(BaseModel):
    user_id: str = ""
    recent_items: list[str] = []

def get_similar_items(target_vector, top_k=10, exclude_items=None):
    # Dùng global_data thay vì biến cục bộ
    item_embeds = global_data["item_embeds"]
    item_map = global_data["item_map"]
    reverse_item_map = global_data["reverse_item_map"]
    
    if item_embeds is None: return []

    if exclude_items is None: exclude_items = []
    
    scores = np.dot(item_embeds, target_vector)
    
    exclude_indices = [item_map[item_id] for item_id in exclude_items if item_id in item_map]
    if exclude_indices:
        scores[exclude_indices] = -np.inf
    
    top_indices = np.argsort(scores)[::-1][:top_k * 2]
    
    results = []
    for idx in top_indices:
        if idx in reverse_item_map and scores[idx] > -np.inf:
            item_id = reverse_item_map[idx]
            if item_id not in exclude_items:
                results.append(item_id)
                if len(results) >= top_k:
                    break
    return results

@app.post("/recommend")
async def recommend(req: RecommendationRequest):
    try:
        user_map = global_data["user_map"]
        user_embeds = global_data["user_embeds"]
        item_embeds = global_data["item_embeds"]
        item_map = global_data["item_map"]
        top_popular_items = global_data["top_popular_items"]

        if user_embeds is None:
             return {"type": "not_loaded", "products": []}

        current_recent_items = req.recent_items
        
        # Logic lấy Firestore recent_items 
        if req.user_id:
             user_doc = db.collection('users').document(req.user_id).get()
             if user_doc.exists:
                 data = user_doc.to_dict()
                 fs_recent = data.get('recent_items', [])
                 if fs_recent: current_recent_items = fs_recent

        # Recommend Logic
        if req.user_id in user_map:
            user_idx = user_map[req.user_id]
            long_term_vector = user_embeds[user_idx]
            
            if current_recent_items:
                short_term_vectors = [item_embeds[item_map[i]] for i in current_recent_items if i in item_map]
                if short_term_vectors:
                    session_vector = np.mean(short_term_vectors, axis=0)
                    final_vector = (0.5 * long_term_vector) + (0.5 * session_vector)
                else:
                    final_vector = long_term_vector
            else:
                final_vector = long_term_vector
            
            recs = get_similar_items(final_vector, top_k=10, exclude_items=current_recent_items)
            return {"type": "hybrid", "products": recs}
            
        elif current_recent_items:
             # Logic session based (giữ nguyên)
             valid_vecs = [item_embeds[item_map[i]] for i in current_recent_items if i in item_map]
             if not valid_vecs: return {"type": "popular", "products": top_popular_items}
             session_vector = np.mean(valid_vecs, axis=0)
             recs = get_similar_items(session_vector, top_k=10, exclude_items=current_recent_items)
             return {"type": "session", "products": recs}
        else:
            return {"type": "popular", "products": top_popular_items}

    except Exception as e:
        print(e)
        return {"type": "error", "products": []}

@app.get("/")
async def root():
    return {"status": "running", "model_info": model_state}