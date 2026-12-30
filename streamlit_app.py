import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.predict import predict_dataframe


st.set_page_config(page_title="Demo wykrywania awarii APS", page_icon="🚚")

PROJECT_DIR = Path(__file__).resolve().parent
DERIVED_FEATURES = {"missing_count", "missing_fraction"}


@st.cache_data
def load_raw_feature_names():
    metadata_path = PROJECT_DIR / "models" / "metadata.json"
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    return [
        name
        for name in metadata["input_features"]
        if name not in DERIVED_FEATURES
    ]


def prepare_input(data, raw_feature_names):
    """Validate numeric inputs and align them to the model's raw schema."""
    if data.empty:
        raise ValueError("Plik nie zawiera żadnych obserwacji.")

    data = data.drop(columns=["class"], errors="ignore").copy()
    unknown_columns = sorted(set(data.columns) - set(raw_feature_names))
    if unknown_columns:
        raise ValueError(
            "Nieznane kolumny: " + ", ".join(unknown_columns[:10])
        )

    data = data.reindex(columns=raw_feature_names)
    for column in data.columns:
        original = data[column]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & numeric.isna()
        if invalid.any():
            raise ValueError(
                f"Kolumna {column} zawiera wartości, które nie są liczbami."
            )
        nonfinite = numeric.notna() & ~np.isfinite(numeric)
        if nonfinite.any():
            raise ValueError(
                f"Kolumna {column} zawiera nieskończoną wartość."
            )
        if (numeric.dropna() < 0).any():
            raise ValueError(
                f"Kolumna {column} zawiera ujemny pomiar; oczekiwane są wartości >= 0."
            )
        data[column] = numeric

    return data


def show_predictions(data, raw_feature_names):
    try:
        prepared = prepare_input(data, raw_feature_names)
        predictions = predict_dataframe(prepared)
    except Exception as error:
        st.error(f"Nie udało się wykonać predykcji: {error}")
        return

    results = pd.DataFrame(
        {
            "Numer obserwacji": range(1, len(predictions) + 1),
            "Predykcja": predictions.to_numpy(),
            "Opis": predictions.map(
                {
                    "pos": "Awaria związana z APS — warto zacząć kontrolę od APS",
                    "neg": "Model nie wskazuje APS jako źródła awarii",
                }
            ).to_numpy(),
        }
    )

    st.subheader("Wynik modelu")
    st.dataframe(results, hide_index=True, use_container_width=True)

    positives = int((predictions == "pos").sum())
    negatives = int((predictions == "neg").sum())
    left, right = st.columns(2)
    left.metric("Wskazania APS (pos)", positives)
    right.metric("Pozostałe awarie (neg)", negatives)

    st.download_button(
        "Pobierz wyniki jako CSV",
        data=results.to_csv(index=False).encode("utf-8-sig"),
        file_name="predykcje_aps.csv",
        mime="text/csv",
    )


st.title("Demo modelu wykrywania awarii APS")
st.write(
    "Model ocenia, czy awaria ciężarówki może być związana z układem APS. "
    "Wynik ma pomóc ustalić kolejność kontroli; nie zastępuje diagnozy mechanika."
)

try:
    raw_feature_names = load_raw_feature_names()
except (OSError, KeyError, json.JSONDecodeError) as error:
    st.error(f"Nie można odczytać metadanych modelu: {error}")
    st.stop()

st.info(
    "To demonstracja edukacyjna. Brakujące pomiary są obsługiwane przez potok "
    "modelu. Przykład ręczny zawiera tylko trzy pomiary; pozostałe są traktowane "
    "jako brakujące."
)

tab_example, tab_csv = st.tabs(["Pojedynczy przykład", "Wgraj CSV"])

with tab_example:
    st.caption("Przykład demonstracyjny używany także w pokazie API.")
    with st.form("example_form"):
        aa_000 = st.number_input("aa_000", min_value=0.0, value=76698.0, step=1.0)
        ab_missing = st.checkbox("ab_000 — brak pomiaru", value=True)
        ab_000 = None
        if not ab_missing:
            ab_000 = st.number_input("ab_000", min_value=0.0, value=0.0, step=1.0)
        ad_000 = st.number_input("ad_000", min_value=0.0, value=280.0, step=1.0)
        run_example = st.form_submit_button("Uruchom predykcję", type="primary")

    if run_example:
        row = {name: None for name in raw_feature_names}
        row.update({"aa_000": aa_000, "ab_000": ab_000, "ad_000": ad_000})
        show_predictions(pd.DataFrame([row]), raw_feature_names)

with tab_csv:
    st.write(
        "Wgraj CSV z nazwami kolumn w pierwszym wierszu. Możesz użyć pliku "
        "UCI (również oryginalnego pliku z 20 wierszami opisu) albo własnego "
        "pliku z pomiarami. Kolumna `class`, jeśli występuje, zostanie pominięta."
    )
    uploaded_file = st.file_uploader("Plik z pomiarami", type=["csv"])

    if uploaded_file is not None and st.button("Przewidź dla wgranego pliku"):
        try:
            try:
                data = pd.read_csv(uploaded_file, na_values=["na", "NA"])
            except pd.errors.ParserError:
                uploaded_file.seek(0)
                data = pd.read_csv(
                    uploaded_file,
                    skiprows=20,
                    na_values=["na", "NA"],
                )
            if not set(data.columns).intersection(raw_feature_names):
                uploaded_file.seek(0)
                data = pd.read_csv(
                    uploaded_file,
                    skiprows=20,
                    na_values=["na", "NA"],
                )
            if not set(data.columns).intersection(raw_feature_names):
                raise ValueError(
                    "Nie znaleziono kolumn pomiarowych APS. Sprawdź nagłówki CSV."
                )
            show_predictions(data, raw_feature_names)
        except Exception as error:
            st.error(f"Nie udało się odczytać pliku: {error}")

st.caption(
    "`pos` oznacza awarię związaną z APS, a `neg` — awarię innego podzespołu."
)
