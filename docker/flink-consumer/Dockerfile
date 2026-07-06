# PyFlink consumer: reads the 'transactions' topic, scores each event
# through the FastAPI model service, writes results to 'predictions'.
# Runs as a local Flink mini-cluster inside the container.
# bookworm pinned: trixie-based images no longer ship openjdk-17
FROM python:3.11-slim-bookworm

RUN apt-get update && \
    apt-get install -y --no-install-recommends openjdk-17-jre-headless curl && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir apache-flink==1.20.0

# Kafka connector (matches Flink 1.20)
RUN mkdir -p /opt/connectors && \
    curl -fsSL -o /opt/connectors/flink-sql-connector-kafka-3.3.0-1.20.jar \
    https://repo.maven.apache.org/maven2/org/apache/flink/flink-sql-connector-kafka/3.3.0-1.20/flink-sql-connector-kafka-3.3.0-1.20.jar

WORKDIR /app
COPY consumer_job.py .

CMD ["python", "consumer_job.py"]
