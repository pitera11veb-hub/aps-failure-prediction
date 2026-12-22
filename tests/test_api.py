import pandas as pd
from fastapi.testclient import TestClient

import api.app as api_module


client = TestClient(api_module.app)


def test_predict_requires_observations():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_rejects_empty_observations():
    response = client.post("/predict", json={"observations": []})
    assert response.status_code == 400


def test_predict_returns_predictions(monkeypatch):
    def fake_predict(X):
        return pd.Series(["neg"] * len(X), index=X.index)

    monkeypatch.setattr(api_module, "predict_dataframe", fake_predict)

    response = client.post(
        "/predict",
        json={"observations": [{"aa_000": 10}]},
    )

    assert response.status_code == 200
    assert response.json() == {"predictions": ["neg"]}