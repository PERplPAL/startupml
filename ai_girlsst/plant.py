from fastapi import FastAPI, File, UploadFile
from transformers import AutoModelForImageClassification
from PIL import Image
import torch
import torchvision.transforms as transforms
import io

app = FastAPI()

MODEL_NAME = "mesabo/agri-plant-disease-resnet50"

model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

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