from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from src.config import MODEL_PATH
from src.predict import load_model, predict_image

ROOT_DIR = Path(__file__).resolve().parent
INDEX_PATH = ROOT_DIR / "static" / "index.html"

app = FastAPI(title="Handwritten Digit Recognition")


@lru_cache(maxsize=1)
def get_model():
    return load_model()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX_PATH)


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict[str, int | float]:
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model not found. Train it first with: python -m src.train",
        )

    try:
        image = Image.open(file.file)
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc

    try:
        digit, confidence = predict_image(get_model(), image)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {"digit": digit, "confidence": confidence}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
