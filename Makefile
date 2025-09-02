SHELL := powershell.exe
.SHELLFLAGS := -NoProfile -Command

PY := .venv\Scripts\python.exe
CFG := configs\default.yaml

.PHONY: setup toy train eval infer

setup:
	uv venv .venv --clear
	uv add -r requirements.txt
	uv pip install -e .
	$(PY) -m pre_commit install

toy:
	$(PY) scripts\make_toy_dataset.py

train:
	$(PY) -m shmml.train --config $(CFG)

eval:
	$(PY) -u -m shmml.evaluate --config $(CFG)

infer:
	$(PY) -u -m shmml.infer --config $(CFG)
	
