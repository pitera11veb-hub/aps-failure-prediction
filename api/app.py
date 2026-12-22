import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.predict import predict_dataframe


app = FastAPI(title="Scania APS Failure API")


class PredictionRequest(BaseModel):
    observations: list[dict[str, float | None]]


@app.post("/predict")
def predict(request: PredictionRequest):
    if not request.observations:
        raise HTTPException(
            status_code=400,
            detail="Przekaż przynajmniej jedną obserwację.",
        )

    try:
        X = pd.DataFrame(request.observations)
        predictions = predict_dataframe(X)
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Nie udało się wykonać predykcji: {error}",
        ) from error

    return {"predictions": predictions.tolist()}