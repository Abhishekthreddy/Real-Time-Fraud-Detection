"""PyFlink streaming job: Kafka 'transactions' -> FastAPI scoring -> Kafka 'predictions'.

Each Kafka message is a JSON transaction (raw fields, optionally with the true
Class label for demo comparison). The job strips the label, POSTs the payload
to the FastAPI /predict endpoint, and emits an enriched result event.
"""
import json
import os
import time
import urllib.error
import urllib.request

from pyflink.common import Types, WatermarkStrategy
from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.kafka import (
    KafkaOffsetsInitializer,
    KafkaRecordSerializationSchema,
    KafkaSink,
    KafkaSource,
)

BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "kafka:19092")
SOURCE_TOPIC = os.environ.get("SOURCE_TOPIC", "transactions")
SINK_TOPIC = os.environ.get("SINK_TOPIC", "predictions")
API_URL = os.environ.get("API_URL", "http://host.docker.internal:8000/predict")
CONNECTOR_JAR = "file:///opt/connectors/flink-sql-connector-kafka-3.3.0-1.20.jar"


def score(raw: str) -> str:
    tx = json.loads(raw)
    true_label = tx.pop("Class", None)
    tx_id = tx.pop("tx_id", None)

    body = json.dumps(tx).encode()
    # Retry transient network failures (Docker host-gateway can drop
    # connections under burst load).
    last_err = None
    for attempt in range(3):
        req = urllib.request.Request(
            API_URL, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                pred = json.loads(r.read())
            result = {
                "tx_id": tx_id,
                "amount": tx.get("Amount"),
                "fraud_probability": pred["fraud_probability"],
                "is_fraud": pred["is_fraud"],
                "true_label": true_label,
            }
            if true_label is not None:
                result["correct"] = bool(pred["is_fraud"]) == bool(true_label)
            return json.dumps(result)
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
            last_err = e
            time.sleep(0.2 * (attempt + 1))
    return json.dumps(
        {"tx_id": tx_id, "amount": tx.get("Amount"), "error": str(last_err)}
    )


def main():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.add_jars(CONNECTOR_JAR)
    env.set_parallelism(1)  # keep event order for the demo

    source = (
        KafkaSource.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_topics(SOURCE_TOPIC)
        .set_group_id("fraud-flink-consumer")
        .set_starting_offsets(KafkaOffsetsInitializer.earliest())
        .set_value_only_deserializer(SimpleStringSchema())
        .build()
    )

    sink = (
        KafkaSink.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_record_serializer(
            KafkaRecordSerializationSchema.builder()
            .set_topic(SINK_TOPIC)
            .set_value_serialization_schema(SimpleStringSchema())
            .build()
        )
        .build()
    )

    stream = (
        env.from_source(source, WatermarkStrategy.no_watermarks(), "kafka-transactions")
        .map(score, output_type=Types.STRING())
    )
    stream.print()      # visible in `docker logs fraud-flink-consumer`
    stream.sink_to(sink)

    env.execute("fraud-scoring-pipeline")


if __name__ == "__main__":
    main()
