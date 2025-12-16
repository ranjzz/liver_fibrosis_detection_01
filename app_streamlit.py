import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import os

# ================== CONFIG ==================
CLASSES = ['F0', 'F1', 'F2', 'F3', 'F4']
STAGE_INFO = {
    "F0": "No fibrosis",
    "F1": "Mild fibrosis (early scarring)",
    "F2": "Moderate fibrosis",
    "F3": "Severe fibrosis (bridging)",
    "F4": "Cirrhosis (advanced stage)"
}
MODEL_PATH = "model/best_model.pth"
IMAGE_SIZE = 224

# ================== PAGE ==================
st.set_page_config(page_title="Liver Fibrosis AI", page_icon="🧬", layout="wide")

# ================== PREMIUM CSS ==================
st.markdown("""
<style>
body {
    background: url('https://images.unsplash.com/photo-1581093588401-22d5f6b7f7b7') no-repeat center center fixed;
    background-size: cover;
}
@keyframes fadeIn {from {opacity:0;} to {opacity:1;}}
.hero {
    background: linear-gradient(135deg,#667eea,#764ba2);
    padding: 35px;
    border-radius: 22px;
    color: white;
    animation: fadeIn 1.2s ease-in;
}
.hero h1 {font-size:42px; font-weight:800; text-align:center;}
.badge {
    padding: 8px 18px;
    border-radius: 999px;
    background: linear-gradient(135deg,#ff512f,#dd2476);
    color: white;
    font-weight: 700;
    font-size: 18px;
}
.footer {text-align:center; font-size:13px; color:#ffffff; margin-top:50px;}
</style>
""", unsafe_allow_html=True)

# ================== HERO ==================
st.markdown('''
<div class="hero">
  <h1>🧬 Liver Fibrosis Detection</h1>
</div>
''', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ================== SIDEBAR ==================
st.sidebar.header("⚙ Project Overview")
st.sidebar.markdown(
    "✔ Automated fibrosis staging (F0–F4)  \n"
    "✔ CNN‑based medical image analysis  \n"
    "✔ Probability‑aware predictions"
)

# ================== MODEL ==================
@st.cache_resource
def load_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    state = torch.load(MODEL_PATH, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    return model

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# ================== TRANSFORM ==================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ================== PREDICT ==================
def predict(img):
    img = img.convert("RGB")
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0].numpy()
        idx = int(torch.argmax(logits, dim=1))
    return CLASSES[idx], probs

# ================== MAIN ==================
left, right = st.columns([1,1.4])

with left:
    st.subheader("📤 Upload Medical Image")
    uploaded = st.file_uploader("Supported: JPG / PNG", type=["jpg","jpeg","png"])
    if uploaded:
        img = Image.open(uploaded)

        # ====== Validation check for preprocessed image ======
        if img.size != (IMAGE_SIZE, IMAGE_SIZE) or img.mode != "RGB":
            st.error("❌ Invalid image uploaded.")
            uploaded = None
        else:
            st.image(img, use_container_width=True)

with right:
    st.subheader("🧠 AI Diagnosis")
    if uploaded:
        with st.spinner("Running deep learning inference..."):
            stage, probs = predict(img)

        st.markdown(f"### Predicted Stage <span class='badge'>{stage}</span>", unsafe_allow_html=True)
        st.write(STAGE_INFO[stage])

        st.markdown("#### 🔬 Class Confidence")
        for s, p in zip(CLASSES, probs):
            st.write(f"{s} : {p*100:.1f}%")
            st.progress(float(p))
    else:
        st.info("Upload a valid preprocessed liver image to begin analysis")

# ================== FOOTER ==================
st.markdown("---")
st.markdown('<div class="footer">© 2025 Liver Fibrosis AI | Clinical ML Demo</div>', unsafe_allow_html=True)
