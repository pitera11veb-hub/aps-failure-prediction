from pathlib import Path
import json

import joblib
from sklearn.metrics import confusion_matrix

from src.prepare_data import load_config, load_training_data, split_training_data


PROJECT_DIR = Path(__file__).resolve().parent.parent


def main():
    config = load_config()

    X, y = load_training_data()
    _, X_val, _, y_val = split_training_data(X, y)

    model = joblib.load(PROJECT_DIR / "models" / "model.pkl")
    metadata_path = PROJECT_DIR / "models" / "metadata.json"
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    y_pred = model.predict(X_val)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=["neg", "pos"],
    ).ravel()

    cost = (
        fp * config["cost"]["false_positive"]
        + fn * config["cost"]["false_negative"]
    )

    results = {
        "model": "LogisticRegression",
        "best_C": metadata["best_C"],
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "cost": int(cost),
        "n_validation": int(len(y_val)),
    }

    print("Wynik na zbiorze walidacyjnym:")
    for name, value in results.items():
        print(f"{name}: {value}")

    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "validation_metrics.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    print("Raport zapisano w:", report_path)


if __name__ == "__main__":
    main()