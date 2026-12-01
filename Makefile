.PHONY: setup all data features baselines train evaluate dashboard test clean

setup:
	pip install -r requirements.txt

# Full pipeline: data -> features -> point model -> quantile model -> evaluation
all:
	python -m src.pipeline

data:
	python -m src.data_loader

features:
	python -m src.features

baselines:
	python -m src.baselines

train:
	python -m src.train_point_model
	python -m src.train_quantile_model

evaluate:
	python -m src.evaluation

dashboard:
	streamlit run app/dashboard.py

test:
	pytest -q

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache
