from fastapi import APIRouter, UploadFile
import shutil
import uuid
from src.predict import predict_image
import json

router = APIRouter()

with open("api/recommendations.json") as f:
    recommendations = json.load(f)

@router.post("/predict")
async def predict(file: UploadFile):
    temp_name = f"temp_{uuid.uuid4()}.jpg"
    with open(temp_name, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    disease = predict_image(temp_name)
    advice = recommendations.get(disease, "No advice available")

    return {
        "disease": disease,
        "recommendation": advice
    }
