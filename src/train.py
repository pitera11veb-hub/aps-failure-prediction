from pathlib import Path
import json

import joblib
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.prepare_data import load_config, load_training_data, split_training_data


PROJECT_DIR = Path(__file__).resolve().parent.parent


def koszt_bledow(
    y_true,
    y_pred,
    false_positive_cost,
    false_negative_cost,
):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=["neg", "pos"],
    ).ravel()

    return fp * false_positive_cost + fn * false_negative_cost


def main():
    config = load_config()

    X, y = load_training_data()
    X_train, X_val, y_train, y_val = split_training_data(X, y)

    lr_config = config["models"]["logistic_regression"]
    cost_config = config["cost"]
    cv_config = config["cross_validation"]

    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(
            class_weight=lr_config["class_weight"],
            max_iter=lr_config["max_iter"],
            random_state=config["random_state"],
        ),
    )

    scorer = make_scorer(
        koszt_bledow,
        greater_is_better=False,
        false_positive_cost=cost_config["false_positive"],
        false_negative_cost=cost_config["false_negative"],
    )

    cv = StratifiedKFold(
        n_splits=cv_config["n_splits"],
        shuffle=True,
        random_state=config["random_state"],
    )

    strojenie = GridSearchCV(
        estimator=model,
        param_grid={
            "logisticregression__C": lr_config["C_candidates"],
        },
        scoring=scorer,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )

    strojenie.fit(X_train, y_train)

    models_dir = PROJECT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(strojenie.best_estimator_, models_dir / "model.pkl")

    metadata = {
        "model": "LogisticRegression",
        "best_C": float(strojenie.best_params_["logisticregression__C"]),
        "best_cv_cost": float(-strojenie.best_score_),
        "validation_size": config["data"]["validation_size"],
        "random_state": config["random_state"],
        "input_features": list(X.columns),
    }

    with (models_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print("Najlepsze parametry:", strojenie.best_params_)
    print("Najniższy średni koszt CV:", round(-strojenie.best_score_, 1))
    print("Model zapisano w:", models_dir / "model.pkl")
    print("Metadane zapisano w:", models_dir / "metadata.json")


if __name__ == "__main__":
    main()