import streamlit as st
import numpy as np
from PIL import Image
import onnxruntime as ort

LABELS = [
    "dress", "hat", "longsleeve", "outwear",
    "pants", "shirt", "shoes", "shorts", "skirt", "t-shirt"
]

@st.cache_resource
def load_model():
    return ort.InferenceSession(
        "clothing_classifier_mobilenet_v2.onnx",
        providers=["CPUExecutionProvider"],
    )

def preprocess(img):
    img = img.convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return arr.transpose(2, 0, 1)[np.newaxis]

def predict(session, img):
    input_name  = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    logits = session.run([output_name], {input_name: preprocess(img)})[0][0]
    probs  = np.exp(logits) / np.exp(logits).sum()
    top3   = probs.argsort()[::-1][:3]
    return [(LABELS[i], float(probs[i])) for i in top3]

st.set_page_config(page_title="Clothes Classifier", page_icon="👗", layout="centered")
st.title("👗 Clothes Classifier")
st.caption("Upload a clothing image and the model will predict its category.")

session = load_model()
uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, use_container_width=True)
    with st.spinner("Classifying…"):
        results = predict(session, img)
    st.subheader("Results")
    for label, prob in results:
        st.progress(prob, text=f"**{label.capitalize()}** — {prob*100:.1f}%")
