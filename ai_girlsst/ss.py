from datasets import load_dataset
import os

# загружаем датасет
dataset = load_dataset("GVJahnavi/PlantVillage_dataset")

# создаём папку для demo
os.makedirs("demo_images", exist_ok=True)

# сохраняем 5 первых картинок из train
for i in range(5):
    img = dataset["train"][i]["image"]  # PIL Image
    label = dataset["train"][i]["label"]
    filename = f"demo_images/leaf{i+1}.jpg"
    img.save(filename)
    print(f"Saved {filename} ({label})")