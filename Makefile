.PHONY: help install install-dev test lint format clean train inference app examples

# Default target
help:
	@echo "Lumbar Spine Classification - Available Commands"
	@echo "=================================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install        Install dependencies"
	@echo "  make install-dev    Install dev dependencies"
	@echo "  make clean          Clean cache and build files"
	@echo ""
	@echo "Development:"
	@echo "  make lint           Run linters (flake8)"
	@echo "  make format         Format code (black)"
	@echo "  make test           Run tests"
	@echo ""
	@echo "Training & Inference:"
	@echo "  make train          Start training"
	@echo "  make inference      Run single image inference"
	@echo "  make app            Launch Streamlit app"
	@echo "  make examples       Run example scripts"
	@echo ""

# Installation
install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install pytest black flake8

# Code quality
lint:
	flake8 src/ --max-line-length=100 --exclude=__pycache__

format:
	black src/ --line-length=100

test:
	pytest tests/ -v

# Clean
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info

# Main commands
train:
	python src/train.py --csv data/sample_labels.csv --image-dir data/

train-custom:
	@read -p "Enter CSV path: " csv_path; \
	read -p "Enter image directory: " image_dir; \
	read -p "Enter number of epochs (default 50): " epochs; \
	epochs=$${epochs:-50}; \
	read -p "Enter batch size (default 32): " batch_size; \
	batch_size=$${batch_size:-32}; \
	python src/train.py --csv $$csv_path --image-dir $$image_dir --epochs $$epochs --batch-size $$batch_size

inference:
	@read -p "Enter image path: " image_path; \
	python src/inference.py --image $$image_path --model outputs/models/best_model.pt

app:
	streamlit run src/app.py

examples:
	python examples.py

# Development utilities
venv:
	python -m venv venv

activate:
	@echo "To activate virtual environment, run:"
	@echo "  source venv/bin/activate  (Linux/Mac)"
	@echo "  venv\\Scripts\\activate    (Windows)"
