import gradio as gr
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# --- 1. Демо-данные ---
# Список рек (демо)
rivers = ["Иртыш", "Есиль", "Урал", "Чарын", "Сырдарья"]

# Генерируем случайные данные для уровня воды (0-1)
np.random.seed(42)
data = pd.DataFrame({
    "river": np.repeat(rivers, 12),  # 12 месяцев
    "month": list(range(1, 13)) * len(rivers),
    "precipitation": np.random.uniform(0, 50, 12*len(rivers)),  # мм осадков
    "temperature": np.random.uniform(-5, 35, 12*len(rivers)),    # °C
    "water_level": np.random.uniform(0.3, 0.9, 12*len(rivers))   # нормализованный уровень воды
})

# --- 2. Обучаем ML модель ---
X = data[["precipitation", "temperature", "month"]]
y = data["water_level"]
model = RandomForestRegressor(n_estimators=50, random_state=42)
model.fit(X, y)

# --- 3. Функция для прогноза ---
def predict_water(river, precipitation, temperature, month):
    pred = model.predict([[precipitation, temperature, month]])[0]
    # Цветовой индикатор риска засухи
    if pred < 0.4:
        risk = "⚠️ Высокий риск засухи"
    elif pred < 0.6:
        risk = "⚠️ Средний риск"
    else:
        risk = "💧 Уровень воды в норме"
    return f"{river} — прогноз уровня воды: {pred:.2f}\n{risk}"

# --- 4. Создаём интерфейс Gradio ---
with gr.Blocks() as demo:
    gr.Markdown("## 🌊 Kazakhstan Water Resources Demo")
    with gr.Row():
        river_input = gr.Dropdown(label="Выберите реку", choices=rivers)
        month_input = gr.Slider(1, 12, step=1, label="Месяц")
        precip_input = gr.Number(label="Осадки (мм)", value=20)
        temp_input = gr.Number(label="Температура (°C)", value=25)
    output = gr.Textbox(label="Прогноз")
    btn = gr.Button("Сделать прогноз")
    btn.click(predict_water, inputs=[river_input, precip_input, temp_input, month_input], outputs=output)

demo.launch()