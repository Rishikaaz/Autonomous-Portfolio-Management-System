.PHONY: install test run docker-run

install:
	python -m pip install -r requirements.txt

test:
	pytest -v

run:
	python -m src.main

docker-run:
	docker build -t yubi-apms . && docker run --rm yubi-apms
