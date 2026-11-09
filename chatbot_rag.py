import streamlit as st
from pinecone import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import os

# ==== CẤU HÌNH API ====
PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]  # set in your environment, never in code
GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]  # set in your environment, never in code
INDEX_NAME = "skin"

# ==== CẤU HÌNH MÔI TRƯỜNG ====
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# ==== KHỞI TẠO PINECONE & EMBEDDING ====
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    task_type="retrieval_query"
)

# ==== KHỞI TẠO GEMINI CHAT ====
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY
)

# ==== GIAO DIỆN STREAMLIT ====
st.set_page_config(page_title="Chatbot Da liễu", page_icon="🧴")
st.title("🧴 Chatbot tư vấn bệnh ngoài da")

# ==== KHỞI TẠO LỊCH SỬ TRÒ CHUYỆN ====
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append(SystemMessage(
        content="You are a helpful medical assistant specialized in skin diseases."
    ))

# ==== HIỂN THỊ LỊCH SỬ ====
for message in st.session_state.messages:
    with st.chat_message("user" if isinstance(message, HumanMessage) else "assistant"):
        st.markdown(message.content)

# ==== Ô NHẬP TRUY VẤN ====
query = st.chat_input("Bạn đang gặp triệu chứng gì?")

if query:
    # Hiển thị và lưu truy vấn
    with st.chat_message("user"):
        st.markdown(query)
        st.session_state.messages.append(HumanMessage(content=query))

    # Nhúng truy vấn bằng Gemini Embedding
    query_vector = embedding_model.embed_query(query)

    # Truy vấn Pinecone
    results = index.query(vector=query_vector, top_k=5, include_metadata=True)

    # Ghép context từ metadata
    context = "\n\n".join([
        f"📌 {match['metadata'].get('ten_benh', '')}:\n{match['metadata'].get('text', '')}"
        for match in results["matches"]
    ])

    # Prompt hệ thống để giới hạn vào context
    system_prompt = f"""
Bạn là một trợ lý y tế chuyên tư vấn các bệnh ngoài da. 
Sử dụng thông tin dưới đây để trả lời người dùng:
--- NGỮ CẢNH ---
{context}
❗ Chỉ trả lời dựa trên nội dung trên, trả lời theo bố cực rõ ràng có tiêu đề từng đoạn. Nếu không có thông tin phù hợp, hãy trả lời: "Xin lỗi, tôi chưa có thông tin về vấn đề này."
"""

    st.session_state.messages.append(SystemMessage(content=system_prompt))

    # Trả lời bằng Gemini
    response = llm.invoke(st.session_state.messages).content

    # Hiển thị kết quả
    with st.chat_message("assistant"):
        st.markdown(response)
        st.session_state.messages.append(AIMessage(content=response))
