from fastapi import FastAPI, File, UploadFile
import numpy as np
from PIL import Image
import onnxruntime as ort

app = FastAPI()

# Load ONNX model
session = ort.InferenceSession("clothing_classifier_mobilenet_v2.onnx")

# Class labels
classes = [
    "dress", "hat", "longsleeve", "outwear", "pants",
    "shirt", "shoes", "shorts", "skirt", "t-shirt"
]

# Image preprocessing
def preprocess(image):
    image = image.resize((224, 224))
    image = np.array(image).astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))  # HWC → CHW
    image = np.expand_dims(image, axis=0)
    return image

@app.get("/")
def home():
    return {"message": "Clothing classifier API running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")
    input_data = preprocess(image)

    outputs = session.run(None, {"input": input_data})
    pred = outputs[0]

    predicted_index = int(np.argmax(pred))
    predicted_label = classes[predicted_index]
    confidence = float(np.max(pred))

    return {
        "prediction_index": predicted_index,
        "prediction_label": predicted_label,
        "confidence": confidence
    }
