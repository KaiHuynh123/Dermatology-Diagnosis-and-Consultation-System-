import os, gc
import pandas as pd
from tqdm import tqdm
from pinecone import Pinecone, ServerlessSpec
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==== 1. CẤU HÌNH API ====
PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]  # set in your environment, never in code
GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]  # set in your environment, never in code
INDEX_NAME = "skin"
DIMENSION = 768
CHUNK_SIZE = 200
CHUNK_OVERLAP = 50
BATCH_SIZE = 200
MAX_WORKERS = 10

# ==== 2. KẾT NỐI PINECONE VÀ GEMINI ====
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    task_type="retrieval_document"
)

pc = Pinecone(api_key=PINECONE_API_KEY)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
index = pc.Index(INDEX_NAME)

# ==== 3. HÀM XỬ LÝ ====
def clean_text(text):
    return str(text).strip()

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size - overlap)]

# ==== 4. ĐỌC DỮ LIỆU ====
df = pd.read_excel("skincancer.xlsx")

# ==== 5. GỘP NỘI DUNG VÀ CHUẨN BỊ VECTOR ====
data_list = []
uid = 0
for _, row in df.iterrows():
    ten_benh = clean_text(row["ten_benh"])
    khai_niem = clean_text(row["khai_niem"])
    trieu_chung = clean_text(row["trieu_chung"])
    cach_dieu_tri = clean_text(row["cach_dieu_tri"])

    # Gộp nội dung để nhúng một cách đầy đủ ngữ cảnh
    full_text = f"""📌 Tên bệnh: {ten_benh}
📖 Khái niệm: {khai_niem}
💡 Triệu chứng: {trieu_chung}
🩺 Cách điều trị: {cach_dieu_tri}"""

    chunks = chunk_text(full_text)
    for i, chunk in enumerate(chunks):
        data_list.append({
            "id": str(uid),
            "text": chunk,
            "metadata": {
                "text": chunk,             # 💡 THÊM TRƯỜNG text vào metadata để Pinecone hiển thị
                "ten_benh": ten_benh,
                "chunk_index": i
            }
        })
        uid += 1

# ==== 6. NHÚNG SONG SONG VÀ UPSERT ====
print(f"📤 Tổng số đoạn cần upsert: {len(data_list)}")

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = {
        executor.submit(embedding_model.embed_query, item["text"]): item
        for item in data_list
    }

    vectors = []
    for future in tqdm(as_completed(futures), total=len(futures)):
        item = futures[future]
        try:
            emb = future.result()
            vectors.append({
                "id": item["id"],
                "values": emb,
                "metadata": item["metadata"]  # Đã có "text" trong đây
            })
        except Exception as e:
            print(f"❌ Lỗi khi nhúng: {e}")

        if len(vectors) >= BATCH_SIZE:
            index.upsert(vectors=vectors)
            vectors = []
            gc.collect()

    if vectors:
        index.upsert(vectors=vectors)
        print(f"✅ Đã upsert {len(vectors)} vectors cuối.")

print(f"✅ Tổng cộng đã xử lý {uid} đoạn văn bản từ file Excel.")
