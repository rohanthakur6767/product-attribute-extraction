# Convenience targets. On Windows without `make`, run the commands directly
# (see README.md > Quickstart).

.PHONY: install train evaluate serve test demo

install:
	pip install -r requirements.txt

train:
	python -m attrex.train

evaluate:
	python -m attrex.evaluate

serve:
	python -m uvicorn attrex.api:app --reload

test:
	pytest -q

demo:
	python scripts/demo.py
