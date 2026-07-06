"""Kafka producer: streams held-out test transactions into the 'transactions' topic.

Each message is one transaction as JSON: the raw model inputs (Time, V1-V28,
Amount), prev_time (so the consumer/API can derive time_delta), the true Class
label (for demo accuracy tracking downstream), and a tx_id.

Run from the project root (Kafka must be up, see docker-compose.yml):
    python src/kafka_producer.py --limit 100 --rate 20
"""
import argparse
import json
import time

import pandas as pd
from kafka import KafkaProducer

BASE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--topic", default="transactions")
    ap.add_argument("--skip", type=int, default=0, help="Rows to skip from the start")
    ap.add_argument("--limit", type=int, default=None, help="Max rows to send (default: all)")
    ap.add_argument("--rate", type=float, default=50.0, help="Messages per second (0 = unthrottled)")
    args = ap.parse_args()

    test = pd.read_csv("processed/test.csv").sort_values("Time").reset_index(drop=True)
    if args.skip:
        test = test.iloc[args.skip:]
    if args.limit:
        test = test.head(args.limit)

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        value_serializer=lambda v: json.dumps(v).encode(),
        key_serializer=lambda k: str(k).encode(),
        linger_ms=10,
    )

    print(f"Streaming {len(test):,} transactions -> topic '{args.topic}' "
          f"@ {args.rate:.0f} msg/s ({args.bootstrap})")

    delay = 1.0 / args.rate if args.rate > 0 else 0
    prev_time = None
    sent = fraud_count = 0
    t0 = time.time()

    for idx, row in test.iterrows():
        msg = {c: float(row[c]) for c in BASE_COLS}
        msg["prev_time"] = prev_time if prev_time is not None else float(row["Time"])
        msg["Class"] = int(row["Class"])
        msg["tx_id"] = int(idx)
        prev_time = float(row["Time"])

        producer.send(args.topic, key=idx, value=msg)
        sent += 1
        fraud_count += int(row["Class"])
        if sent % 500 == 0:
            print(f"  sent {sent:,} ({fraud_count} fraud)")
        if delay:
            time.sleep(delay)

    producer.flush()
    elapsed = time.time() - t0
    print(f"Done: {sent:,} messages ({fraud_count} fraud) in {elapsed:.1f}s "
          f"({sent/elapsed:.0f} msg/s actual)")


if __name__ == "__main__":
    main()
