.PHONY: install generate-data preprocess train train-lstm evaluate ablations export benchmark \
        test test-cov lint format docker-train docker-mlflow clean

install:
	pip install -r requirements.txt -r requirements-dev.txt

generate-data:
	python data/synthetic/generate_ehr.py

preprocess:
	python scripts/preprocess.py --data-dir data/synthetic --output-dir data/processed

train:
	python scripts/train.py --config configs/base.yaml \
		--data-dir data/processed --output-dir checkpoints

train-lstm:
	python scripts/train.py --config configs/base.yaml \
		--override configs/lstm_baseline.yaml \
		--data-dir data/processed --output-dir checkpoints/lstm

evaluate:
	python scripts/evaluate.py --config configs/base.yaml \
		--checkpoint checkpoints/best.pt \
		--data-dir data/processed --output-dir reports

ablations:
	python scripts/run_ablations.py \
		--base-config configs/base.yaml \
		--ablation-dir configs/ablations \
		--data-dir data/processed \
		--output-dir ablation_results

export:
	python scripts/export_model.py \
		--checkpoint checkpoints/best.pt \
		--config configs/base.yaml \
		--output models/model.onnx \
		--verify

benchmark:
	python serving/benchmark.py \
		--checkpoint checkpoints/best.pt \
		--config configs/base.yaml \
		--data-dir data/processed

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

lint:
	ruff check src/ tests/ scripts/ serving/

format:
	ruff format src/ tests/ scripts/ serving/

docker-train:
	docker compose run train

docker-mlflow:
	docker compose up mlflow

docker-jupyter:
	docker compose up jupyter

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; \
	find . -name "*.pyc" -delete; \
	rm -rf .pytest_cache htmlcov .coverage
