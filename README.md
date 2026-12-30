# Wykrywanie awarii układu APS w ciężarówkach Scania

Projekt klasyfikacyjny przewidujący, czy awaria ciężarówki jest związana z układem APS (Air Pressure System). Celem jest ograniczenie kosztownych przeoczeń awarii.

## Źródło danych

Dane pochodzą ze zbioru **APS Failure at Scania Trucks** z repozytorium UCI Machine Learning Repository:

- Strona zbioru: https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks
- DOI: https://doi.org/10.24432/C51S51

Dane są udostępnione na licencji CC BY 4.0. Przy ich wykorzystaniu należy podać źródło i autorstwo:

> UCI Machine Learning Repository, „APS Failure at Scania Trucks” (2016), DOI: 10.24432/C51S51.

## Opis danych

Dane dotyczą eksploatacji ciężarówek Scania i awarii związanych z układem pneumatycznym APS, który dostarcza sprężone powietrze między innymi do hamulców i zmiany biegów. Zbiór zawiera pomiary operacyjne oraz etykietę awarii. Brakujące wartości są zapisane jako `na`.

Zmienna docelowa `class` ma dwie wartości:

- `pos` — awaria związana z układem APS,
- `neg` — awaria niezwiązana z układem APS.

Oryginalny zbiór zawiera 170 zanonimizowanych zmiennych pomiarowych. Ich nazw nie interpretujemy technicznie, ponieważ zostały zanonimizowane.

## Pobieranie danych

Dane pobieramy z oficjalnego archiwum UCI, a nie ręcznie przez przeglądarkę. Skrypt `src/download_data.py` pobiera archiwum i zapisuje w `data/raw/` pliki treningowy, testowy oraz plik z opisem danych.

Przed wypakowaniem skrypt sprawdza sumę SHA-256 pobranego archiwum. Oczekiwana suma dla pliku z podanego źródła:

`5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89`

Jeśli suma się nie zgadza, skrypt przerywa działanie bez wypakowywania plików.

Surowe dane nie są edytowane. Katalogi `data/raw/` i `data/processed/` są wykluczone z repozytorium.

## Inżynieria cech

Na podstawie surowych pomiarów dodajemy dwie cechy opisujące braki danych w obserwacji:

- `missing_count` — liczba brakujących pomiarów,
- `missing_fraction` — udział brakujących pomiarów.

Cechy te wyliczamy przed uzupełnianiem braków. Następnie brakujące wartości są uzupełniane medianą w potoku przetwarzania danych.

## Podział danych i ocena

Oficjalny zbiór treningowy dzielimy na część treningową i walidacyjną z zachowaniem proporcji klas. Zbiór walidacyjny służy do porównywania modeli i wyboru parametrów. Oficjalny zbiór testowy wykorzystano wcześniej, przed dodaniem cech missing_count i missing_fraction. Po zakończeniu zmian test uruchomiono jeszcze jeden raz dla wersji końcowej. Model wybrano na podstawie walidacji; parametrów ani wyboru modelu nie zmieniano na podstawie wyników testu.


Koszt błędów liczymy według wzoru:

`10 × FP + 500 × FN`

gdzie `FP` oznacza fałszywy alarm, a `FN` — przeoczoną awarię. Przeoczenie awarii ma znacznie większy koszt niż fałszywy alarm.

## Wyniki modelowania

### Porównanie na zbiorze walidacyjnym

Po dodaniu cech `missing_count` i `missing_fraction` najniższy koszt uzyskała dostrojona regresja logistyczna z parametrem `C = 0.01`.

| Model | Koszt |
|---|---:|
| Regresja logistyczna po dostrojeniu (`C = 0.01`) | 10 020 |
| MLPClassifier | 13 860 |
| Random Forest | 21 530 |
| HistGradientBoosting | 24 710 |

Model wybrano na podstawie wyników walidacyjnych, a nie oficjalnego zbioru testowego.

### Ocena na oficjalnym zbiorze testowym

Poniższa tabela przedstawia wyniki wcześniejszego porównania na oficjalnym zbiorze testowym, przeprowadzonego przed dodaniem cech `missing_count` i `missing_fraction`:

| Model | TN | FP | FN | TP | Koszt |
|---|---:|---:|---:|---:|---:|
| Baseline | 15 625 | 0 | 375 | 0 | 187 500 |
| Logistic Regression (`C = 0.01`) | 15 215 | 410 | 20 | 355 | 14 100 |
| Random Forest | 15 575 | 50 | 97 | 278 | 49 000 |
| HistGradientBoosting | 15 602 | 23 | 94 | 281 | 47 230 |
| MLPClassifier | 15 431 | 194 | 46 | 329 | 24 940 |


Po dodaniu cech `missing_count` i `missing_fraction` oficjalny test uruchomiono jeden raz. Modeli nie zmieniano na podstawie tych wyników.

| Model | TN | FP | FN | TP | Koszt |
|---|---:|---:|---:|---:|---:|
| Baseline | 15 625 | 0 | 375 | 0 | 187 500 |
| Logistic Regression (C=0.01) | 15 215 | 410 | 20 | 355 | 14 100 |
| Random Forest | 15 567 | 58 | 101 | 274 | 51 080 |
| HistGradientBoosting | 15 595 | 30 | 100 | 275 | 50 300 |
| MLPClassifier | 15 473 | 152 | 47 | 328 | 25 020 |

## Ograniczenia projektu

- Zmienne opisujące pomiary są zanonimizowane, więc nie przypisujemy im interpretacji technicznej.
- Klasy są niezbalansowane, a dane zawierają braki.
- Zbiór pochodzi z UCI i nie gwarantuje takiej samej skuteczności w rzeczywistej eksploatacji ciężarówek.
- Oficjalny zbiór testowy oceniono dwukrotnie: wcześniej na wersji bez cech missing_count i missing_fraction, a następnie na wersji końcowej. Ponieważ ten sam zbiór był użyty w obu porównaniach, wyniku końcowego nie należy traktować jako całkowicie niezależnej oceny. 
## Karta modelu

- **Cel:** przewidywanie, czy awaria jest związana z układem APS.
- **Wybrany model:** dostrojona regresja logistyczna z `C = 0.01`.
- **Kryterium wyboru:** najniższy koszt błędów na zbiorze walidacyjnym.
- **Metadane:** `models/metadata.json` zapisuje nazwę modelu, najlepsze `C`, koszt CV, seed, rozmiar walidacji i listę cech wejściowych. SHA-256 archiwum danych jest sprawdzany przez `src/download_data.py`.
- **Użytkownicy:** projekt ma charakter edukacyjny i demonstracyjny.
- **Ograniczenia:** model może generować fałszywe alarmy i przeoczać awarie. Nie jest gotowy do samodzielnego podejmowania decyzji serwisowych.

## Uruchomienie

Notatniki należy uruchamiać w kolejności:

1. `01_EDA.ipynb`
2. `02_FEATURE_ENGINEERING.ipynb`
3. `03_MODELING.ipynb`

Wymagane pakiety i ich wersje znajdują się w `requirements.txt`. Parametry projektu, w tym ziarno losowe, koszty błędów i parametry modeli, znajdują się w `config/config.yaml`.
### Uruchomienie całego pipeline’u

W terminalu, w głównym katalogu projektu:

```bash
python3 -m pip install -r requirements.txt
make all
```

### Uruchomienie API

Po utworzeniu modelu uruchom w terminalu:

```bash
python3 -m uvicorn api.app:app --reload
```

Dokumentacja API będzie dostępna pod adresem `http://127.0.0.1:8000/docs`.

Endpoint `POST /predict` przyjmuje JSON z niepustą listą obserwacji. Przykładowe żądanie:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"observations": [{"aa_000": 10}]}'
```

### Demo modelu w Streamlit

Demo korzysta z tej samej funkcji predykcji i zapisanego modelu co API. Nie wymaga
uruchamiania serwera FastAPI.

Po zainstalowaniu pakietów i utworzeniu modelu uruchom w katalogu głównym projektu:

```bash
python3 -m streamlit run streamlit_app.py
```

Aplikacja otworzy się lokalnie w przeglądarce. Możesz uruchomić przykładową
predykcję z trzema pomiarami albo wgrać plik CSV. CSV powinien zawierać nazwy
kolumn pomiarowych w pierwszym wierszu; akceptowany jest również oryginalny plik
UCI z 20 wierszami opisu. Opcjonalna kolumna `class` jest pomijana. Brakujące
kolumny i wartości są obsługiwane przez potok modelu. Aplikacja odrzuca nieznane
kolumny, wartości nienumeryczne, nieskończone i ujemne. Wyniki można pobrać jako CSV.

Demo ma charakter edukacyjny. `pos` wskazuje awarię związaną z APS, ale wynik nie
zastępuje diagnozy mechanika.

### Testy

Testy API uruchomisz w katalogu głównym projektu:

```bash
python3 -m pytest
```

### Docker

Obraz API można zbudować i uruchomić poleceniami:

```bash
docker build -t scania-aps-api .
docker run --rm -p 8000:8000 scania-aps-api
```

Po uruchomieniu dokumentacja API będzie dostępna pod adresem `http://127.0.0.1:8000/docs`.
