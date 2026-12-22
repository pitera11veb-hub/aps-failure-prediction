PYTHON := python3

.PHONY: all data train evaluate test clean

all: data train evaluate test

data:
	$(PYTHON) -m src.download_data

train:
	$(PYTHON) -m src.train

evaluate:
	$(PYTHON) -m src.evaluate
test:
	$(PYTHON) -m pytest

clean:
	rm -f models/model.pkl models/metadata.json reports/validation_metrics.json

