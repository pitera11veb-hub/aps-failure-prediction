from pathlib import Path
import json

import joblib
import pandas as pd

from src.features import add_features


PROJECT_DIR = Path(__file__).resolve().parent.parent


def predict_dataframe(X):
    """Przewiduje klasy dla tabeli surowych pomiarów bez kolumny class."""
    model = joblib.load(PROJECT_DIR / "models" / "model.pkl")

    metadata_path = PROJECT_DIR / "models" / "metadata.json"
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    X = X.drop(columns=["class"], errors="ignore").copy()
    X = add_features(X)
    X = X.reindex(columns=metadata["input_features"])

    predictions = model.predict(X)
    return pd.Series(predictions, index=X.index, name="prediction")


def predict_csv(input_path, output_path):
    """Wczytuje plik APS, zapisuje przewidziane klasy do pliku CSV."""
    data = pd.read_csv(input_path, skiprows=20, na_values="na")
    predictions = predict_dataframe(data)

    result = pd.DataFrame({"prediction": predictions})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Przewiduje awarie APS z pliku CSV."
    )
    parser.add_argument("input_csv", help="Ścieżka do wejściowego pliku APS CSV")
    parser.add_argument("output_csv", help="Ścieżka do zapisu predykcji")
    args = parser.parse_args()

    wynik = predict_csv(args.input_csv, args.output_csv)
    print(f"Zapisano {len(wynik)} predykcji do: {args.output_csv}")