import streamlit as st
from pinecone import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import os
import tempfile
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model
# ==== CẤU HÌNH API ====
PINECONE_API_KEY = "pcsk_FaSWf_RgiDQcik3nam91BBv9FfmruSi9Ap86a6rbRA2Rma2BwqiQMzk98u7Xq5cbo2AME"  # ✅ Thay bằng key thật
GOOGLE_API_KEY = "AIzaSyDatHVH_SY6HyY9whlJQOSCe_NeaQEWSgQ"    # ✅ Thay bằng key thật
INDEX_NAME = "skin"

# ==== KHỞI TẠO ====
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001", task_type="retrieval_query"
)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY
)

# ==== NHÃN ====
label_map = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
label_to_disease = {
    'akiec': 'Ung thư biểu mô tế bào vảy (Actinic Keratoses)',
    'bcc': 'Ung thư biểu mô tế bào đáy (Basal Cell Carcinoma)',
    'bkl': 'Tổn thương lành tính (Benign Keratosis)',
    'df': 'U da lành tính (Dermatofibroma)',
    'mel': 'Melanoma - dạng ung thư ác tính nguy hiểm',
    'nv': 'Nốt ruồi thông thường (Melanocytic Nevus)',
    'vasc': 'Vỡ mạch máu dưới da (Vascular Lesions)'
}

# ==== LOAD MÔ HÌNH ====
@st.cache_resource
def load_skin_model():
    base_model = EfficientNetB4(include_top=False, weights=None, input_shape=(380, 380, 3))
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.3)(x)
    output = Dense(7, activation='softmax')(x)  # 7 classes
    model = Model(inputs=base_model.input, outputs=output)
    model.load_weights("best_model.h5")  # ✅ Load weights thay vì load_model
    return model
def predict_skin_disease(uploaded_file):
    model = load_skin_model()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        tmp.write(uploaded_file.read())
        img = Image.open(tmp.name).convert("RGB").resize((380, 380))  # đảm bảo ảnh RGB đúng kích thước
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)         # (1, 380, 380, 3)
        x = preprocess_input(x)               # chuẩn hóa đúng cách EfficientNet yêu cầu
    preds = model.predict(x)
    pred_index = np.argmax(preds[0])
    return label_map[pred_index]
# ==== GIAO DIỆN STREAMLIT ====
st.set_page_config(page_title="Chẩn đoán & Tư vấn Da liễu", page_icon="🧴")
st.title("📸 Chẩn đoán bệnh da từ ảnh và tư vấn chi tiết")

# ==== TẢI ẢNH ====
uploaded_file = st.file_uploader("Tải ảnh vùng da bị tổn thương", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Ảnh bạn đã tải", use_container_width=True)

    # ==== DỰ ĐOÁN ====
    predicted_label = predict_skin_disease(uploaded_file)
    disease_name = label_to_disease.get(predicted_label, predicted_label)
    st.success(f"✅ Mô hình dự đoán: **{disease_name}**")

    # ==== TRUY VẤN TỪ PINECONE ====
    query_vector = embedding_model.embed_query(disease_name)
    results = index.query(vector=query_vector, top_k=5, include_metadata=True)

    context = "\n\n".join([
        f"📌 {match['metadata'].get('ten_benh', '')}:\n{match['metadata'].get('text', '')}"
        for match in results["matches"]
    ])

    system_prompt = f"""
        Bạn là một trợ lý y tế chuyên tư vấn các bệnh ngoài da. 
        Dưới đây là thông tin liên quan đến bệnh được dự đoán: {disease_name}
        --- NGỮ CẢNH ---
        {context}
        ❗ Chỉ trả lời dựa trên nội dung trên, trình bày rõ ràng theo các mục: Triệu chứng, Nguyên nhân, Điều trị. 
        Nếu không có thông tin, hãy trả lời: "Xin lỗi, tôi chưa có thông tin về vấn đề này."
        """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Tư vấn chi tiết về {disease_name}")
    ]
    response = llm.invoke(messages).content

    st.markdown("#### 💡 Tư vấn từ hệ thống:")
    st.markdown(response)
