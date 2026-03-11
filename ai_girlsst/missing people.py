from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from PIL import Image
import face_recognition
import numpy as np
import os
import io

app = FastAPI()

DEMO_FOLDER = "demo_images"
DB_FOLDER = "database"
os.makedirs(DB_FOLDER, exist_ok=True)

# Словарь для embeddings: {filename: embedding}
embeddings_db = {}

# -------------------------------
# Endpoint: загрузка нового пропавшего
# -------------------------------
@app.post("/upload")
async def upload_person(file: UploadFile = File(...)):
    path = os.path.join(DB_FOLDER, file.filename)
    with open(path, "wb") as f:
        f.write(await file.read())

    image = face_recognition.load_image_file(path)
    encodings = face_recognition.face_encodings(image)
    if len(encodings) == 0:
        return {"error": "Лицо не найдено на фото"}
    
    embeddings_db[file.filename] = encodings[0]
    return {"message": f"{file.filename} загружен в базу."}

# -------------------------------
# Endpoint: поиск похожих лиц
# -------------------------------
@app.post("/search")
async def search_person(file: UploadFile = File(...)):
    query_bytes = await file.read()
    query_image = face_recognition.load_image_file(io.BytesIO(query_bytes))
    query_encodings = face_recognition.face_encodings(query_image)

    if len(query_encodings) == 0:
        return {"error": "Лицо не найдено на фото"}

    query_embedding = query_encodings[0]

    results = []
    for filename, emb in embeddings_db.items():
        similarity = np.dot(query_embedding, emb) / (np.linalg.norm(query_embedding)*np.linalg.norm(emb))
        results.append({"filename": filename, "similarity": float(similarity)})

    results = sorted(results, key=lambda x: x["similarity"], reverse=True)
    return {"results": results[:5]}  # топ-5 совпадений

# -------------------------------
# Demo
# -------------------------------
@app.get("/demo-list")
def list_demo_images():
    files = sorted(os.listdir(DEMO_FOLDER))
    return {"images": files}

@app.get("/demo-image/{filename}")
def get_demo_image(filename: str):
    path = os.path.join(DEMO_FOLDER, filename)
    if os.path.exists(path):
        return FileResponse(path)
    return {"error": "File not found"}

@app.get("/demo-predict/{filename}")
def demo_predict(filename: str):
    path = os.path.join(DEMO_FOLDER, filename)
    if not os.path.exists(path):
        return {"error": "File not found"}

    image = face_recognition.load_image_file(path)
    encodings = face_recognition.face_encodings(image)
    if len(encodings) == 0:
        return {"error": "Лицо не найдено на фото"}

    query_embedding = encodings[0]

    results = []
    for fname, emb in embeddings_db.items():
        similarity = np.dot(query_embedding, emb) / (np.linalg.norm(query_embedding)*np.linalg.norm(emb))
        results.append({"filename": fname, "similarity": float(similarity)})

    results = sorted(results, key=lambda x: x["similarity"], reverse=True)
    return {"results": results[:5]}