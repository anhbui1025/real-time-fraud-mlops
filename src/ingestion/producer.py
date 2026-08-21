import json
import os
import random
import time
from datetime import datetime, timezone

from confluent_kafka import Producer
from faker import Faker

from src.shared.schema import LabeledTransaction

fake = Faker()


def generate_transaction() -> LabeledTransaction:
    amount = round(random.uniform(1, 2_000), 2)
    merchant = random.choice([fake.company(), "QuickCash", "GlobalDigital"])
    location = random.choice(["US", "US", "US", "GB", "CA", "NG"])
    fraud_probability = 0.01
    if amount > 1_200:
        fraud_probability += 0.18
    if merchant in {"QuickCash", "GlobalDigital"}:
        fraud_probability += 0.12
    if location == "NG":
        fraud_probability += 0.12
    return LabeledTransaction(
        transaction_id=fake.uuid4(),
        user_id=random.randint(1000, 9999),
        amount=amount,
        currency="USD",
        merchant=merchant,
        timestamp=datetime.now(timezone.utc),
        location=location,
        is_fraud=int(random.random() < fraud_probability),
    )


def main() -> None:
    producer = Producer({"bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")})
    topic = os.getenv("KAFKA_TOPIC", "transactions.raw")
    while True:
        transaction = generate_transaction()
        producer.produce(topic, key=transaction.transaction_id, value=transaction.model_dump_json())
        producer.poll(0)
        time.sleep(0.2)


if __name__ == "__main__":
    main()

