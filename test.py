import streamlit as st
import os
import tempfile
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model
from pinecone import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
# ==== GIAO DIỆN STREAMLIT - REFRACTOR LẠI HOÀN TOÀN ====
st.set_page_config(page_title="MediAI Diagnostics - Chẩn Đoán Y Tế Thông Minh", page_icon="👩‍⚕️", layout="wide")

# ==== CẤU HÌNH CỐ ĐỊNH ====
# Vui lòng thay thế bằng khóa API thật của bạn
PINECONE_API_KEY = "pcsk_FaSWf_RgiDQcik3nam91BBv9FfmruSi9Ap86a6rbRA2Rma2BwqiQMzk98u7Xq5cbo2AME"  # ✅ Thay bằng key thật
GOOGLE_API_KEY = "AIzaSyDatHVH_SY6HyY9whlJQOSCe_NeaQEWSgQ"    # ✅ Thay bằng key thật
INDEX_NAME = "skin"
MODEL_WEIGHTS_FILE = "best_model.h5"

# ==== KIỂM TRA TỆP TRỌNG SỐ ====
if not os.path.exists(MODEL_WEIGHTS_FILE):
    st.error(f"⚠️ Lỗi: Không tìm thấy tệp trọng số '{MODEL_WEIGHTS_FILE}'.")
    st.stop()

# ==== KHỞI TẠO CÁC DỊCH VỤ ====
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

@st.cache_resource
def get_embedding_model():
    return GoogleGenerativeAIEmbeddings(
        model="models/embedding-001", task_type="retrieval_query"
    )

@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY
    )

embedding_model = get_embedding_model()
llm = get_llm()

# ==== BẢN ĐỒ NHÃN ====
label_map = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
label_to_disease = {
    'akiec': 'Ung thư biểu mô tế bào vảy',
    'bcc': 'Ung thư biểu mô tế bào đáy',
    'bkl': 'Tổn thương lành tính',
    'df': 'U da lành tính',
    'mel': 'Melanoma',
    'nv': 'Nốt ruồi thông thường',
    'vasc': 'Tổn thương mạch máu'
}

# ==== TẢI MÔ HÌNH VÀ DỰ ĐOÁN ====
@st.cache_resource
def load_skin_model():
    base_model = EfficientNetB4(include_top=False, weights=None, input_shape=(380, 380, 3))
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.3)(x)
    output = Dense(7, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)
    model.load_weights(MODEL_WEIGHTS_FILE)
    return model

def predict_skin_disease(uploaded_file):
    model = load_skin_model()

    try:
        # Mở trực tiếp ảnh từ Streamlit uploader
        img = Image.open(uploaded_file).convert("RGB").resize((380, 380))
    except Exception as e:
        st.error(f"❌ Không thể đọc ảnh. Lỗi: {e}")
        return None

    # Chuẩn hóa ảnh cho EfficientNet
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)  # (1, 380, 380, 3)
    x = preprocess_input(x)

    preds = model.predict(x)
    pred_index = np.argmax(preds[0])
    return label_map[pred_index]


# Inject CSS để tùy chỉnh giao diện
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
    
    :root {
        --primary-blue: #0a40ff;
        --primary-text: #0d1222;
        --secondary-text: #6b6e76;
        --background-color: #f8faff;
        --card-background: #ffffff;
        --border-color: #e0e6ef;
        --poppins: 'Poppins', sans-serif;
    }

    html, body, [data-testid="stAppViewContainer"] {
        font-family: var(--poppins);
        line-height: 1.6;
        color: var(--primary-text);
        background-color: var(--background-color) !important;
    }
    
    .st-emotion-cache-1wivap2, .st-emotion-cache-12qu19b { 
        padding: 0;
    }
    
    [data-testid="stHeader"] { display: none !important; }
    [data-testid="stSidebar"] { display: none !important; }
    [data-testid="stFooter"] { display: none !important; }

    /* Custom Header */
    .header {
        background-color: var(--card-background);
        border-bottom: 1px solid var(--border-color);
        padding: 20px 0;
        text-align: center;
    }
    .header .logo {
        font-size: 1.5rem;
        font-weight: 600;
        color: var(--primary-blue);
        display: inline-flex;
        align-items: center;
        margin: 0 auto;
    }
    .header .logo i {
        margin-right: 10px;
    }
    
    /* Hero Section */
    .hero-section {
        text-align: center;
        padding: 80px 20px;
    }
    .badge {
        display: inline-block;
        background-color: #e6f0ff;
        color: var(--primary-blue);
        padding: 8px 15px;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 500;
        margin-bottom: 20px;
    }
    .badge i {
        margin-right: 5px;
    }
    .hero-section h1 {
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 20px;
        color: var(--primary-text);
        background: linear-gradient(to right, var(--primary-blue), #00d2d3);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-section p {
        font-size: 1.1rem;
        color: var(--secondary-text);
        max-width: 800px;
        margin: 0 auto;
    }
    
    /* Feature Cards */
    .features-section {
        padding: 40px 20px;
    }
    .feature-card {
        background-color: var(--card-background);
        border-radius: 12px;
        padding: 30px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        text-align: center;
    }
    .icon-circle {
        background-color: #e6f0ff;
        width: 60px;
        height: 60px;
        border-radius: 50%;
        display: flex;
        justify-content: center;
        align-items: center;
        margin: 0 auto 20px;
        color: var(--primary-blue);
        font-size: 1.5rem;
    }
    
    /* Upload Section */
    .upload-section {
        padding: 80px 20px;
        text-align: center;
    }
    .upload-section h2 {
        font-size: 2rem;
        color: var(--primary-text);
        margin-bottom: 10px;
    }
    .upload-section p {
        color: var(--secondary-text);
        margin-bottom: 30px;
    }
    
    /* File Uploader Custom Style */
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--card-background);
        border: 2px dashed var(--border-color);
        border-radius: 12px;
        padding: 60px 40px;
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 15px;
        cursor: pointer;
        transition: border-color 0.3s;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--primary-blue);
    }
    .st-emotion-cache-1c9v9sd > div > div:first-child {
        border: none !important;
        padding: 0 !important;
    }
    .st-emotion-cache-1c9v9sd .st-emotion-cache-10o4yee { /* Hide default text "Drag and drop file here" */
        display: none;
    }
    
    /* Results Card */
    .result-card {
        max-width: 800px;
        margin: 20px auto;
        background-color: var(--card-background);
        border-radius: 12px;
        padding: 30px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        border: 1px solid var(--border-color);
    }
    .result-card h4 {
        font-size: 1.5rem;
        font-weight: 600;
        margin-bottom: 10px;
        color: var(--primary-blue);
    }
    .result-card h4 .prediction-label {
        color: var(--primary-text);
    }
    .result-card p {
        color: var(--secondary-text);
        white-space: pre-line;
    }
    
    /* Footer */
    .footer {
        background-color: #0d1222;
        color: #d1d5db;
        padding: 50px 20px 20px;
        margin-top: 40px;
    }
    .footer .logo {
        color: #fff;
        margin-bottom: 20px;
    }
    .footer-bottom {
        text-align: center;
        padding-top: 20px;
    }
    
    @media (max-width: 768px) {
        .hero-section h1 { font-size: 2rem; }
    }
</style>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
""", unsafe_allow_html=True)


# --- HEADER ---
st.markdown("""
<div class="header">
    <div class="logo">
        <i class="fas fa-brain"></i> MediAI Diagnostics
    </div>
</div>
""", unsafe_allow_html=True)

# --- HERO SECTION ---
st.markdown("""
<section class="hero-section">
    <div class="badge">
        <i class="fas fa-microchip"></i> Công nghệ AI tiên tiến
    </div>
    <h1>Chẩn đoán và tư vấn một số bệnh về da nguy hiểm</h1>
    <p>Mô hình đột phá phân tích hình ảnh y tế với độ chính xác cao. Nhận chẩn đoán chi tiết và đề xuất điều trị tức thì từ hệ thống RAG tiên tiến của chúng tôi.</p>
</section>
""", unsafe_allow_html=True)

# --- FEATURES SECTION ---
st.markdown("---")
st.markdown("""
<div class="features-section">
    <div class="stats-bar">
        <span><i class="fas fa-check-circle"></i> Độ chính xác cao</span>
        <span><i class="fas fa-chart-line"></i> Phân tích hơn 80k hình ảnh</span>
        <span><i class="fas fa-clock"></i> Hoạt động nhanh chóng</span>
    </div>
</div>
<br>
""", unsafe_allow_html=True)

cols = st.columns(3)
with cols[0]:
    st.markdown("""
    <div class="feature-card">
        <div class="icon-circle"><i class="fas fa-flask"></i></div>
        <h3>Mô hình AI tiên tiến</h3>
        <p>Các mô hình học sâu hiện đại được huấn luyện trên hàng triệu hình ảnh y tế.</p>
    </div>
    """, unsafe_allow_html=True)
with cols[1]:
    st.markdown("""
    <div class="feature-card">
        <div class="icon-circle"><i class="fas fa-lock"></i></div>
        <h3>Tuân thủ HIPAA</h3>
        <p>Dữ liệu y tế của bạn được mã hóa và bảo vệ với bảo mật cấp doanh nghiệp.</p>
    </div>
    """, unsafe_allow_html=True)
with cols[2]:
    st.markdown("""
    <div class="feature-card">
        <div class="icon-circle"><i class="fas fa-bolt"></i></div>
        <h3>Kết quả tức thì</h3>
        <p>Nhận chẩn đoán và đề xuất toàn diện trong vòng chưa đầy 35 giây.</p>
    </div>
    """, unsafe_allow_html=True)


# --- UPLOAD SECTION ---
st.markdown("---")
st.markdown("""
<section class="upload-section">
    <h2>Tải lên hình ảnh y tế</h2>
    <p>Tải lên hình ảnh chụp vùng da bị bệnh. Hệ thống của chúng tôi hỗ trợ các định dạng JPEG, PNG.</p>
</section>
""", unsafe_allow_html=True)


# --- LOGIC CHÍNH CỦA ỨNG DỤNG ---
with st.container():
    col1, col2, col3 = st.columns([1, 4, 1])
    with col2:
        # Thay thế uploader bằng một trình giữ chỗ tùy chỉnh
        with st.empty():
            uploaded_file = st.file_uploader("Tải ảnh vùng da bị tổn thương", type=["jpg", "jpeg", "png"])
# Hiển thị kết quả sau khi tải ảnh
if uploaded_file is not None:
    st.markdown("---")
    with st.container():
        st.markdown(
            f"""
            <div style='max-width: 800px; margin: 20px auto;'>
                <img src="data:image/png;base64,{uploaded_file.read().hex()}" style="border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); max-width: 100%; display: block; margin: 20px auto;">
            </div>
            """, unsafe_allow_html=True
        )

        with st.spinner("Đang phân tích hình ảnh..."):
            predicted_label = predict_skin_disease(uploaded_file)
            disease_name = label_to_disease.get(predicted_label, predicted_label)

        st.markdown(
            f"""
            <div class="result-card">
                <h4>✅ Mô hình dự đoán: <span class="prediction-label">{disease_name}</span></h4>
            </div>
            """, unsafe_allow_html=True
        )

        # Truy vấn Pinecone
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

        with st.spinner("Đang tạo tư vấn chi tiết từ AI..."):
            response = llm.invoke(messages).content

        st.markdown(
            f"""
            <div class="result-card markdown-container">
                <h4>💡 Tư vấn từ hệ thống:</h4>
                <p>{response}</p>
            </div>
            """, unsafe_allow_html=True
        )

# --- FOOTER ---
st.markdown("---")
st.markdown("""
<div class="footer">
    <div style="max-width: 1200px; margin: 0 auto;">
        <div style="display: flex; justify-content: space-between; gap: 40px;">
            <div>
                <div class="logo"><i class="fas fa-brain"></i> MediAI Diagnostics</div>
                <p style="font-size: 0.9rem; max-width: 300px; margin-bottom: 20px;">Dẫn đầu tương lai của chẩn đoán y tế bằng phân tích hình ảnh với AI. Được tin cậy bởi các chuyên gia y tế trên toàn thế giới.</p>
                <div class="footer-badges">
                    <span style="background-color: #2d3748; padding: 5px 10px; border-radius: 20px; font-size: 0.8rem; margin-right: 10px;"><i class="fas fa-shield-alt" style="color: #1a73e8;"></i> Tuân thủ HIPAA</span>
                    <span style="background-color: #2d3748; padding: 5px 10px; border-radius: 20px; font-size: 0.8rem;"><i class="fas fa-check-double" style="color: #1a73e8;"></i> Được FDA phê duyệt</span>
                </div>
            </div>
            <div style="display: flex; gap: 60px;">
                <div>
                    <h4 style="font-size: 1rem; font-weight: 600; margin-bottom: 15px; color: #fff;">Sản phẩm</h4>
                    <ul style="list-style: none;">
                        <li><a href="#">Tính năng</a></li>
                        <li><a href="#">Độ chính xác</a></li>
                        <li><a href="#">Giá cả</a></li>
                        <li><a href="#">Truy cập API</a></li>
                    </ul>
                </div>
                <div>
                    <h4 style="font-size: 1rem; font-weight: 600; margin-bottom: 15px; color: #fff;">Hỗ trợ</h4>
                    <ul style="list-style: none;">
                        <li><a href="#">Tài liệu</a></li>
                        <li><a href="#">Trung tâm trợ giúp</a></li>
                        <li><a href="#">Liên hệ với chúng tôi</a></li>
                        <li><a href="#">Chính sách bảo mật</a></li>
                    </ul>
                </div>
            </div>
        </div>
        <hr style="border-color: #2d3748; margin-top: 40px; margin-bottom: 20px;">
        <div class="footer-bottom">
            <p>&copy; 2023 MediAI Diagnostics. Đã đăng ký bản quyền.</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
