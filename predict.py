"""FastAPI service: upload a solar-cell EL image, get the defect probability.

    uvicorn predict:app --host 0.0.0.0 --port 8080
"""
import io, json, os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODEL_DIR = os.getenv("MODEL_DIR", "models")
meta = json.load(open(f"{MODEL_DIR}/metadata.json"))
SIZE, THRESHOLD = meta["input_size"], meta["threshold"]
session = ort.InferenceSession(f"{MODEL_DIR}/model.onnx", providers=["CPUExecutionProvider"])

app = FastAPI(title="PV cell defect detection",
              description="Classifies electroluminescence images of solar cells as functional or defective.")


@app.get("/health")
def health():
    return {"status": "ok", "model": meta["model"], "threshold": THRESHOLD}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("L").resize((SIZE, SIZE))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Upload a valid image file (PNG or JPEG).")
    x = np.asarray(img, dtype=np.float32)[None, None]          # (1, 1, H, W), pixel values 0-255
    prob = float(session.run(None, {"image": x})[0][0])
    return {"defect_probability": round(prob, 4),
            "prediction": "defective" if prob >= THRESHOLD else "functional",
            "threshold": round(THRESHOLD, 4)}
