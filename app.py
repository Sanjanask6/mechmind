from flask import Flask, request, jsonify
from ultralytics import YOLO
import pandas as pd
import os
import base64
from io import BytesIO
from PIL import Image
from supabase import create_client, Client
import uuid

app = Flask(__name__)

# Supabase config (replace with your actual values)
SUPABASE_URL = "https://mpxvizqfwjhkcztjjtys.supabase.co"  # <-- replace with your project URL
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Im1weHZpenFmd2poa2N6dGpqdHlzIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc0ODg1NDkwNywiZXhwIjoyMDY0NDMwOTA3fQ.GRdUhA72qyuZVKTenHolm5ciB-TIpfXNv3j3aiMPrJQ"             # <-- replace with your service role key
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Load model and CSV
model = YOLO("best.pt")
df = pd.read_csv("car_parts_prices.csv")

@app.route("/", methods=["GET"])
def root():
    return {"message": "Hello from MechMind Flask API"}

@app.route("/predict", methods=["POST"])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    # Get brand and model from form data
    brand = request.form.get('brand')
    model_name = request.form.get('model')

    file = request.files['file']
    file_path = "temp.jpg"
    file.save(file_path)

    results = model(file_path)
    detected = [model.names[int(cls)] for cls in results[0].boxes.cls]

    # Draw bounding boxes on the image
    annotated_img = results[0].plot()  # numpy array
    pil_img = Image.fromarray(annotated_img)
    # Save annotated image to a file with a unique name
    annotated_filename = f"annotated_{uuid.uuid4().hex}.jpg"
    annotated_img_path = annotated_filename
    pil_img.save(annotated_img_path, format="JPEG")

    # Upload to Supabase Storage
    with open(annotated_img_path, "rb") as f:
        storage_path = f"{annotated_filename}"
        supabase.storage.from_("annotated-images").upload(storage_path, f, {"content-type": "image/jpeg"})

    # Get the public URL
    public_url = f"{SUPABASE_URL}/storage/v1/object/public/annotated-images/{annotated_filename}"

    # Optionally, remove the local file after upload
    try:
        os.remove(annotated_img_path)
    except Exception:
        pass

    output = []
    total_cost = 0

    for part in detected:
        part_cap = part.capitalize()
        match = df[df["Part"] == part_cap]
        if not match.empty:
            price = int(match["Price"].values[0])
            severity = match["Severity"].values[0]
            output.append({
                "part": part_cap,
                "price": price,
                "severity": severity
            })
            total_cost += price
        else:
            output.append({
                "part": part_cap,
                "price": 0,
                "severity": "Unknown"
            })

    return jsonify({
        "brand": brand,
        "model": model_name,
        "detected_parts": output,
        "total_cost": total_cost,
        "annotated_image": public_url
    })

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
