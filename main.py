import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# Page configuration
st.set_page_config(
    page_title="귀여운 사물 & 가위,주먹,보 분류기 🌸",
    page_icon="✨",
    layout="centered"
)

# Custom CSS for a cute theme
st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background-color: #FFF5F7;
    }
    
    /* Title Style */
    h1 {
        color: #FF6B8B;
        font-family: 'Comic Sans MS', 'Chalkboard SE', sans-serif;
        text-align: center;
    }
    
    /* Subtitle/Text */
    p, label {
        color: #5A4E69;
        font-weight: 500;
    }
    
    /* Custom Result Card */
    .result-card {
        background-color: #FFFFFF;
        border-radius: 20px;
        padding: 20px;
        box-shadow: 0 8px 16px rgba(255, 182, 193, 0.4);
        text-align: center;
        border: 3px solid #FFD1DC;
        margin-top: 20px;
    }
    
    .class-name {
        font-size: 28px;
        font-weight: bold;
        color: #FF5E7E;
    }
    
    .confidence {
        font-size: 18px;
        color: #887BB0;
    }
    </style>
""", unsafe_allow_html=True)

# Title and header
st.title("🎀 무슨 물건/손모양일까? 🎀")
st.write("카메라에 **텀블러, 종이컵, 가위, 주먹, 보** 중 하나를 보여주세요!")

# Load model & labels with caching to speed up performance
@st.cache_resource
def load_teachable_model():
    model = tf.keras.models.load_model('keras_model.h5', compile=False)
    with open('labels.txt', 'r', encoding='utf-8') as f:
        class_names = [line.strip() for line in f.readlines()]
    return model, class_names

try:
    model, class_names = load_teachable_model()
except Exception as e:
    st.error("⚠️ 모델(keras_model.h5) 또는 라벨(labels.txt) 파일을 찾지 못했습니다. 파일 위치를 확인해 주세요!")
    st.stop()

# Class emoji mapping for cuteness
EMOJI_MAP = {
    "텀블러": "🥤",
    "종이컵": "☕",
    "주먹": "✊",
    "가위": "✌️",
    "보": "🖐️"
}

# Camera input widget
img_file_buffer = st.camera_input("찰칵! 사진을 찍어보세요 📸")

if img_file_buffer is not None:
    # 1. Open and preprocess image
    image = Image.open(img_file_buffer).convert("RGB")
    
    # Teachable Machine default image size: 224x224
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    
    # Convert image to numpy array & normalize (-1 to 1)
    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1.0
    
    # Create the payload array for prediction
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array
    
    # 2. Predict using Keras model
    with st.spinner("두근두근... 무엇인지 분석 중이에요! 💭"):
        prediction = model.predict(data)
        index = np.argmax(prediction)
        
        # Format class name (remove index numbers from labels.txt if present, e.g. "0 텀블러" -> "텀블러")
        raw_class_name = class_names[index]
        clean_class_name = raw_class_name.split(' ', 1)[-1] if ' ' in raw_class_name else raw_class_name
        
        confidence_score = float(prediction[0][index])
        
        # Get matching emoji
        emoji = EMOJI_MAP.get(clean_class_name, "✨")

    # 3. Display Result Card
    st.markdown(f"""
        <div class="result-card">
            <div style="font-size: 50px;">{emoji}</div>
            <div class="class-name">이것은 '{clean_class_name}' 입니다!</div>
            <div class="confidence">확신도: <b>{confidence_score * 100:.1f}%</b></div>
        </div>
    """, unsafe_allow_html=True)
    
    st.balloons()