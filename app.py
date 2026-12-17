from fastapi import FastAPI
from api.routes.predict import router as predict_router

app = FastAPI(title="Agro Scanner API")

app.include_router(predict_router, prefix="/api")

@app.get("/")
def home():
    return {"message": "Agro Scanner API is running"}
