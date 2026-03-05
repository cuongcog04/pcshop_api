import os
import random
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import firebase_admin
from firebase_admin import credentials, firestore
import pickle 
import json


class Config:
    creds_path = json.loads(os.environ["FIREBASE_KEY"])
    save_dir = './saved_models'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    embedding_dim = 64
    n_layers = 3
    lr = 0.001
    reg = 1e-4
    train_batch_size = 2048
    epochs = 50 
    top_k_list = [10]
    
    # SBERT
    content_weight = 0.1
    seed = 2024

os.makedirs(Config.save_dir, exist_ok=True)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(Config.seed)

# Kết nối Firestore
if not firebase_admin._apps:
    cred = credentials.Certificate(Config.creds_path)
    firebase_admin.initialize_app(cred)
db = firestore.client()

def load_data_from_firestore():
    print("--- Đang tải dữ liệu từ Firestore... ---")
    
    # A. Load Products (Items)
    # Lấy description và title để làm SBERT input
    items_ref = db.collection('products')
    docs = items_ref.stream()
    
    item_list = []
    item_texts_dict = {} 
    
    for doc in docs:
        data = doc.to_dict()
        pid = doc.id
        # Kết hợp Title + Description cho SBERT
        desc = data.get('description', '')
        title = data.get('title', '')
        text_feature = f"{title} | {desc}"
        
        item_list.append(pid)
        item_texts_dict[pid] = text_feature
        
    # Tạo Item Mapping (String ID -> Int Index)
    unique_items = sorted(list(set(item_list)))
    item_map = {pid: i for i, pid in enumerate(unique_items)}
    reverse_item_map = {i: pid for pid, i in item_map.items()}
    
    # Tạo list text theo đúng thứ tự index 0 -> N
    item_texts = [item_texts_dict[reverse_item_map[i]] for i in range(len(unique_items))]
    
    print(f"-> Đã tải {len(unique_items)} sản phẩm.")

    # B. Load Interactions
    # Lấy user_id, item_id, type
    interactions_ref = db.collection('interactions')
    inter_docs = interactions_ref.stream()
    
    interactions = []
    for doc in inter_docs:
        data = doc.to_dict()
        uid_fs = data.get('user_id')
        iid_fs = data.get('item_id')
        
        if uid_fs and iid_fs and iid_fs in item_map:
            interactions.append({'user_id': uid_fs, 'item_id': iid_fs})
            
    inter_df = pd.DataFrame(interactions)
    
    # Tạo User Mapping (String ID -> Int Index)
    unique_users = sorted(inter_df['user_id'].unique())
    user_map = {uid: i for i, uid in enumerate(unique_users)}
    reverse_user_map = {i: uid for uid, i in user_map.items()}
    
    # Map vào DataFrame
    inter_df['uid'] = inter_df['user_id'].map(user_map)
    inter_df['iid'] = inter_df['item_id'].map(item_map)
    
    print(f"-> Đã tải {len(inter_df)} tương tác từ {len(unique_users)} users.")
    
    # Split Train/Test 
    inter_df = inter_df.sample(frac=1, random_state=Config.seed).reset_index(drop=True)
    train_size = int(0.8 * len(inter_df))
    train_df = inter_df[:train_size]
    test_df = inter_df[train_size:]

    # Đếm số lần xuất hiện của mỗi item_id trong interactions
    popular_counts = inter_df['item_id'].value_counts()
    # Lấy top 20 items phổ biến nhất
    top_popular_items = popular_counts.head(20).index.tolist()
    print(f"Tìm thấy {len(top_popular_items)} sản phẩm phổ biến nhất.")
    
    return train_df, test_df, user_map, item_map, item_texts, len(unique_users), len(unique_items), top_popular_items


def get_sbert_embeddings(texts):
    print("--- Đang tạo vector văn bản (SBERT) ---")
    model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu') # Dùng CPU nếu GPU ít VRAM
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    return embeddings

def build_adj_matrix(num_users, num_items, train_df):
    u_ids = train_df['uid'].values
    i_ids = train_df['iid'].values
    
    # Tạo ma trận kề User-Item
    R = sp.coo_matrix((np.ones(len(u_ids)), (u_ids, i_ids)), shape=(num_users, num_items))

    rows = np.concatenate([u_ids, i_ids + num_users])
    cols = np.concatenate([i_ids + num_users, u_ids])
    data = np.ones(len(rows))
    
    adj = sp.coo_matrix((data, (rows, cols)), shape=(num_users + num_items, num_users + num_items))
    
    # Normalize: D^-0.5 * A * D^-0.5
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    norm_adj = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
    
    # Convert to Torch Sparse Tensor
    norm_adj = norm_adj.tocoo()
    indices = torch.from_numpy(np.vstack((norm_adj.row, norm_adj.col)).astype(np.int64))
    values = torch.from_numpy(norm_adj.data.astype(np.float32))
    shape = torch.Size(norm_adj.shape)
    return torch.sparse_coo_tensor(indices, values, shape).to(Config.device)

class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, config, sbert_vecs):
        super(LightGCN, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.emb_dim = config.embedding_dim
        self.n_layers = config.n_layers

        # ID Embeddings
        self.user_emb = nn.Embedding(num_users, self.emb_dim)
        self.item_emb = nn.Embedding(num_items, self.emb_dim)
        nn.init.xavier_normal_(self.user_emb.weight)
        nn.init.xavier_normal_(self.item_emb.weight)

        # SBERT Integration
        self.sbert_vecs = torch.tensor(sbert_vecs, dtype=torch.float32).to(config.device)
        self.feat_gate = nn.Linear(sbert_vecs.shape[1], self.emb_dim)
        self.gate = nn.Linear(self.emb_dim * 2, 1)

    def forward(self, adj):
        u_e = self.user_emb.weight
        i_e = self.item_emb.weight

        # Tích hợp Content (SBERT) vào Item Embedding gốc
        content_feat = self.feat_gate(self.sbert_vecs)
        content_feat = F.normalize(content_feat, p=2, dim=1)
        
        # Gating mechanism
        gate_input = torch.cat([i_e, content_feat], dim=1)
        alpha = torch.sigmoid(self.gate(gate_input))
        i_e_fused = alpha * i_e + (1 - alpha) * content_feat # Item Vector đã lai ghép

        all_emb = torch.cat([u_e, i_e_fused])
        embs = [all_emb]

        for layer in range(self.n_layers):
            all_emb = torch.sparse.mm(adj, all_emb)
            embs.append(all_emb)

        final_embs = torch.mean(torch.stack(embs, dim=1), dim=1)
        users, items = torch.split(final_embs, [self.num_users, self.num_items])
        return users, items
    
    def get_final_embeddings(self, adj):
        return self.forward(adj)

class RecDataset(Dataset):
    def __init__(self, df, num_items):
        self.users = torch.tensor(df['uid'].values, dtype=torch.long)
        self.items = torch.tensor(df['iid'].values, dtype=torch.long)
        self.num_items = num_items
        self.interact_set = defaultdict(set)
        for u, i in zip(df['uid'].values, df['iid'].values):
            self.interact_set[u].add(i)

    def __len__(self): return len(self.users)

    def __getitem__(self, idx):
        user = self.users[idx].item()
        pos_item = self.items[idx].item()
        while True:
            neg_item = random.randint(0, self.num_items - 1)
            if neg_item not in self.interact_set[user]: break
        return user, pos_item, neg_item

def clear_firestore_recent_items():
    """
    Xóa field 'recent_items' của tất cả users sau khi train xong.
    Các items này đã được đưa vào tập train (interactions) 
    nên đã được tích hợp vào User Embedding (Long-term preference).
    Cần xóa để dọn chỗ cho các items mới (Short-term/Session).
    """
    print("--- Đang dọn dẹp recent_items trên Firestore... ---")
    users_ref = db.collection('users')
    # Lấy tất cả document trong users (cần cẩn thận nếu user quá lớn, nên dùng batch)
    docs = users_ref.stream()
    
    batch = db.batch()
    count = 0
    batch_size = 400 # Firestore giới hạn 500 ops/batch
    
    for doc in docs:
        user_ref = users_ref.document(doc.id)
        # Update field recent_items về rỗng
        batch.update(user_ref, {'recent_items': []})
        count += 1
        
        if count >= batch_size:
            batch.commit()
            batch = db.batch()
            count = 0
            print(f"-> Đã dọn batch {batch_size} users...")
            
    if count > 0:
        batch.commit()
        
    print("--- Đã hoàn tất dọn dẹp recent_items! ---")

if __name__ == "__main__":
    # 1. Load Data từ Firestore
    train_df, test_df, user_map, item_map, item_texts, n_users, n_items, top_popular_items = load_data_from_firestore()
    
    # 2. Chuẩn bị SBERT & Graph
    sbert_vecs = get_sbert_embeddings(item_texts)
    adj_tensor = build_adj_matrix(n_users, n_items, train_df)
    
    # 3. Khởi tạo Model
    model = LightGCN(n_users, n_items, Config, sbert_vecs).to(Config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.lr)
    
    # 4. Training Loop
    dataset = RecDataset(train_df, n_items)
    dataloader = DataLoader(dataset, batch_size=Config.train_batch_size, shuffle=True)
    
    print("\n--- Bắt đầu Training ---")
    model.train()
    for epoch in range(Config.epochs):
        total_loss = 0
        for batch_users, batch_pos, batch_neg in dataloader:
            batch_users = batch_users.to(Config.device)
            batch_pos = batch_pos.to(Config.device)
            batch_neg = batch_neg.to(Config.device)
            
            optimizer.zero_grad()
            
            # Forward & Loss
            users_emb, items_emb = model(adj_tensor)
            
            u_e = users_emb[batch_users]
            pos_e = items_emb[batch_pos]
            neg_e = items_emb[batch_neg]
            
            pos_scores = torch.mul(u_e, pos_e).sum(dim=1)
            neg_scores = torch.mul(u_e, neg_e).sum(dim=1)
            
            # BPR Loss
            loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
            
            # Reg Loss (Optional simplification)
            reg_loss = (u_e.pow(2).sum() + pos_e.pow(2).sum() + neg_e.pow(2).sum()) * Config.reg
            
            final_loss = loss + reg_loss
            final_loss.backward()
            optimizer.step()
            total_loss += final_loss.item()
            
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{Config.epochs} | Loss: {total_loss:.4f}")

    print("\n--- Đang Export dữ liệu cho Serving ---")
    model.eval()
    with torch.no_grad():
        # Lấy vector cuối cùng (đã lan truyền qua Graph)
        final_user_emb, final_item_emb = model.get_final_embeddings(adj_tensor)
        
        # Chuyển về Numpy để lưu file
        user_emb_np = final_user_emb.cpu().numpy()
        item_emb_np = final_item_emb.cpu().numpy()
        
        # Lưu Vectors
        np.save(os.path.join(Config.save_dir, 'user_embeds.npy'), user_emb_np)
        np.save(os.path.join(Config.save_dir, 'item_embeds.npy'), item_emb_np)
        
        # Lưu Maps (Để Server biết User 'A' là index 5, Item 'X' là index 10)
        # Ta cần map ngược (String ID -> Index) để tra cứu nhanh lúc request đến
        mapping_data = {
            'user_map': user_map,        
            'item_map': item_map,       
            'reverse_item_map': {v:k for k,v in item_map.items()}, 
            'top_popular': top_popular_items
        }
        
        with open(os.path.join(Config.save_dir, 'id_mapping.pkl'), 'wb') as f:
            pickle.dump(mapping_data, f)
            
    print(f"Xong! Các file đã lưu tại: {Config.save_dir}")
    print("- user_embeds.npy")
    print("- item_embeds.npy")
    print("- id_mapping.pkl")
    
    clear_firestore_recent_items()