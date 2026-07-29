# Real Time Fraud Detection — common tasks.
# Windows: run these under Git Bash, or copy the commands directly.

DOCKER_NAMESPACE ?= abhishekthreddy
VERSION          ?= 2.0.0
API_IMAGE        := $(DOCKER_NAMESPACE)/fraud-api
FLINK_IMAGE      := $(DOCKER_NAMESPACE)/fraud-flink-consumer

.PHONY: help data features train test build up down logs push demo

help:
	@echo "make data      - build engineered splits (processed/)"
	@echo "make features  - build the Feast offline parquet"
	@echo "make train     - train + persist the XGBoost model"
	@echo "make test      - score the held-out test set"
	@echo "make build     - build the API and Flink images"
	@echo "make up        - start the full stack"
	@echo "make demo      - stream test transactions through Kafka"
	@echo "make down      - stop the stack (keeps volumes)"
	@echo "make push      - push images to Docker Hub (run 'docker login' first)"

data:
	python src/feature_engineering.py

features:
	python src/build_feature_store.py

train:
	python src/train_xgboost.py

test:
	python src/test_xgboost.py

build:
	docker build -f docker/api/Dockerfile -t $(API_IMAGE):$(VERSION) .
	docker build -t $(FLINK_IMAGE):$(VERSION) docker/flink-consumer

up:
	docker compose up -d --build
	@echo "API      -> http://localhost:8000/docs"
	@echo "Grafana  -> http://localhost:3000"
	@echo "Prometheus -> http://localhost:9090"

demo:
	python src/kafka_producer.py --skip 4000 --limit 4000 --rate 0

logs:
	docker compose logs -f flink-consumer

down:
	docker compose stop

# Requires: docker login
push: build
	docker tag $(API_IMAGE):$(VERSION)   $(API_IMAGE):latest
	docker tag $(FLINK_IMAGE):$(VERSION) $(FLINK_IMAGE):latest
	docker push $(API_IMAGE):$(VERSION)
	docker push $(API_IMAGE):latest
	docker push $(FLINK_IMAGE):$(VERSION)
	docker push $(FLINK_IMAGE):latest
