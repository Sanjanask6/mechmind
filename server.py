from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import pandas as pd
import shutil, os, uuid

app = FastAPI()
model = YOLO("best.pt")
price_df = pd.read_csv("car_parts_prices.csv")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict/")
async def predict(file: UploadFile, brand: str = Form(...), model_name: str = Form(...)):
    image_id = f"{uuid.uuid4()}.jpg"
    with open(image_id, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model(image_id)
    detected_parts = [model.names[int(cls)] for cls in results[0].boxes.cls]

    total = 0
    data = []

    for part in detected_parts:
        part_cap = part.strip().capitalize()
        match = price_df[
            (price_df["Brand"] == brand) &
            (price_df["Model"] == model_name) &
            (price_df["Part"] == part_cap)
        ]
        if not match.empty:
            price = int(match["Price"].values[0])
            severity = match["Severity"].values[0]
            data.append({"part": part_cap, "price": price, "severity": severity})
            total += price
        else:
            data.append({"part": part_cap, "price": None, "severity": "Unknown"})

    os.remove(image_id)

    return {"parts": data, "total_cost": total}
