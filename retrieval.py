import os
from pinecone import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# === 1. Khai báo API key ===
GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]  # set in your environment, never in code
PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]  # set in your environment, never in code
INDEX_NAME = "skin"

# === 2. Tạo mô hình embedding Gemini (cho truy vấn) ===
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    task_type="retrieval_query"
)

# === 3. Kết nối với Pinecone ===
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

# === 4. Nhập câu hỏi truy vấn ===
query = "Cách điều trị ung thư biểu mô tế bào đáy?"
query_vector = embedding_model.embed_query(query)

# === 5. Truy vấn vector từ Pinecone ===
result = index.query(
    vector=query_vector,
    top_k=5,
    include_metadata=True
)

# === 6. Hiển thị kết quả rõ ràng ===
print("\n📌 KẾT QUẢ GẦN NHẤT:\n")
for i, match in enumerate(result['matches'], 1):
    score = match['score']
    metadata = match['metadata']
    text = metadata.get('text', '')
    ten_benh = metadata.get('ten_benh', '')
    chunk_index = metadata.get('chunk_index', '?')

    print(f"🔹 Kết quả {i} — [{score:.4f}]")
    print(f"📌 Bệnh: {ten_benh} — Chunk {chunk_index}")
    print(f"📝 Nội dung:\n{text}")
    print("-" * 100)
