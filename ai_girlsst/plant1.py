from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from transformers import AutoModelForImageClassification
from PIL import Image
import torch
import torchvision.transforms as transforms
import io
import os

app = FastAPI()

# -------------------------------
# Настройка модели
# -------------------------------
MODEL_NAME = "mesabo/agri-plant-disease-resnet50"

model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------------------------------
# Endpoint: загруженное изображение
# -------------------------------
@app.post("/plant-disease")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)

    confidence, predicted_class = torch.max(probs, dim=1)
    label = model.config.id2label[predicted_class.item()]

    return {
        "disease": label,
        "confidence": float(confidence.item())
    }

# -------------------------------
# Endpoint: показать demo изображения
# -------------------------------
DEMO_FOLDER = "demo_images"

@app.get("/demo-list")
def list_demo_images():
    """Список demo изображений"""
    files = sorted(os.listdir(DEMO_FOLDER))
    return {"images": files}

@app.get("/demo-leaf/{filename}")
def get_demo_image(filename: str):
    """Вернуть demo изображение"""
    path = os.path.join(DEMO_FOLDER, filename)
    if os.path.exists(path):
        return FileResponse(path)
    return {"error": "File not found"}

# -------------------------------
# Endpoint: предсказание для demo изображения
# -------------------------------
@app.get("/demo-predict/{filename}")
def demo_predict(filename: str):
    """Предсказание для demo изображения"""
    path = os.path.join(DEMO_FOLDER, filename)
    if not os.path.exists(path):
        return {"error": "File not found"}

    image = Image.open(path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)

    confidence, predicted_class = torch.max(probs, dim=1)
    label = model.config.id2label[predicted_class.item()]

    return {
        "filename": filename,
        "disease": label,
        "confidence": float(confidence.item())
    }