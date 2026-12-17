import json
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.predict import predict_image

router = APIRouter()

with open("api/recommendations.json") as f:
    recommendations = json.load(f)


@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        result = predict_image(tmp_path)
    finally:
        os.remove(tmp_path)

    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])

    disease = result["class"]
    return {
        "disease": disease,
        "confidence": result["confidence"],
        "recommendation": recommendations.get(disease, "No advice available"),
    }
