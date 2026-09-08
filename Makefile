.PHONY: help create-env setup prepare-data run-classification run-generation clean clean-env

ENV_NAME ?= dwbench
PYTHON_VERSION ?= 3.10
PYTHON ?= python

help:
	@echo "DWBench commands"
	@echo ""
	@echo "  make create-env          Create the Conda environment"
	@echo "  make setup               Install Python dependencies"
	@echo "  make prepare-data        Download and prepare CIFAR-10/100"
	@echo "  make run-classification  Run the classification example"
	@echo "  make run-generation      Run the generation example"
	@echo "  make clean               Remove local outputs"
	@echo "  make clean-env           Remove the Conda environment"

create-env:
	conda create -n $(ENV_NAME) python=$(PYTHON_VERSION) -y
	@echo "Activate it with: conda activate $(ENV_NAME)"

setup:
	$(PYTHON) -m pip install -r requirements.txt

prepare-data:
	$(PYTHON) samples/convert_to_imagefolder.py

run-classification: prepare-data
	$(PYTHON) samples/classification_task_sample.py

run-generation:
	$(PYTHON) samples/generation_task_sample.py

clean:
	rm -rf outputs

clean-env:
	conda remove -n $(ENV_NAME) --all -y
