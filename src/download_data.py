import hashlib
import io
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

url = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"
expected_sha256 = "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89"

# Zapis do folderu Projekt końcowy/data/raw
project_dir = Path(__file__).resolve().parent.parent
raw_dir = project_dir / "data" / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)

with urlopen(url) as response:
    archive = response.read()

actual_sha256 = hashlib.sha256(archive).hexdigest()
if actual_sha256 != expected_sha256:
    raise ValueError(
        "Suma SHA-256 archiwum UCI jest niezgodna. "
        f"Oczekiwano {expected_sha256}, otrzymano {actual_sha256}."
    )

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
