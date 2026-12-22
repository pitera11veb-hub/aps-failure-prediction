from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from src.features import add_features

PROJECT_DIR = Path(__file__).resolve().parent.parent


def load_config():
    """Wczytuje ustawienia projektu z config/config.yaml."""
    config_path = PROJECT_DIR / "config" / "config.yaml"

    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_training_data():
    """Wczytuje oficjalny zbiór treningowy."""
    train_path = (
        PROJECT_DIR / "data" / "raw" / "aps_failure_training_set.csv"
    )

    
    data = pd.read_csv(
        train_path,
        skiprows=20,
        na_values="na",
    )

    X = data.drop(columns="class")
    y = data["class"]
    X = add_features(X)

    processed_dir = PROJECT_DIR / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    processed_data = X.copy()
    processed_data["class"] = y
    processed_data.to_csv(
        processed_dir / "aps_failure_training_features.csv",
        index=False,
        na_rep="na",
    )

    return X, y


def split_training_data(X, y):
    """Dzieli dane na treningowe i walidacyjne z zachowaniem proporcji klas."""
    config = load_config()

    return train_test_split(
        X,
        y,
        test_size=config["data"]["validation_size"],
        random_state=config["random_state"],
        stratify=y,
    )