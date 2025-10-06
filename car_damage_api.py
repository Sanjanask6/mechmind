import io
import torch
import uvicorn
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

# ================================
# 🚀 Configuration
# ================================

# Load YOLOv5 model (use your custom model path)
model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt', force_reload=True)

# Define cost mapping per damage type
part_cost_map = {
    'scratch': 3000,
    'dent': 7000-12000,
    'broken_glass': 5000,
    'crack': 2500-4500,
    'bumper_damage': 4000,
    'tier burst': 3000-6000,
    'windshield': 5000-8000
}

# ================================
# 🌐 FastAPI Setup
# ================================

app = FastAPI(title="Car Damage Detection API", version="1.0")

# Allow requests from any frontend (e.g., Flutter)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================================
# 📸 Prediction Endpoint
# ================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")

    # Inference
    results = model(image)
    detections_df = results.pandas().xyxy[0]

    # Format predictions
    predictions = detections_df.to_dict(orient="records")

    # Estimate repair cost
    estimated_cost = sum(part_cost_map.get(pred['name'], 0) for pred in predictions)

    return {
        "detections": predictions,
        "estimated_cost": estimated_cost
    }

# ================================
# ▶️ Run the API (for local testing)
# ================================

if __name__ == "__main__":
    uvicorn.run("car_damage_api:app", host="0.0.0.0", port=8000, reload=True)
