.PHONY: setup data features train evaluate dashboard test clean

setup:
	pip install -r requirements.txt

# --- Week 1: data ---
data:
	python -m src.data_loader

# --- Week 2: features ---
features:
	python -m src.features

# --- Weeks 3-4: modeling ---
train:
	python -m src.train_point_model
	python -m src.train_quantile_model

# --- Week 5: evaluation ---
evaluate:
	python -m src.evaluation

# --- Week 6: demo ---
dashboard:
	streamlit run app/dashboard.py

test:
	pytest -q

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache
