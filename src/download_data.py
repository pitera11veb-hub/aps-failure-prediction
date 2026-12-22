from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import io
import shutil

url = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"

# Zapis do folderu Projekt końcowy/data/raw
project_dir = Path(__file__).resolve().parent.parent
raw_dir = project_dir / "data" / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)

with urlopen(url) as response:
    archive = response.read()

files_to_extract = [
    "aps_failure_training_set.csv",
    "aps_failure_test_set.csv",
    "aps_failure_description.txt",
]

with ZipFile(io.BytesIO(archive)) as zip_file:
    for filename in files_to_extract:
        match = next(
            (name for name in zip_file.namelist() if name.endswith(filename)),
            None,
        )
        if match is None:
            raise FileNotFoundError(f"Nie znaleziono {filename} w archiwum")

        with zip_file.open(match) as source:
            with (raw_dir / filename).open("wb") as destination:
                shutil.copyfileobj(source, destination)

print(f"Pliki zapisano w: {raw_dir}")