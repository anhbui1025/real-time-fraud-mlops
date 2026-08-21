#!/usr/bin/env bash
set -euo pipefail

echo "Health"
curl -fsS http://localhost:8000/health
echo
echo "Model metrics"
curl -fsS http://localhost:8000/model/metrics
echo
echo "Low-risk transaction"
curl -fsS -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"transaction_id":"demo-low","user_id":1234,"amount":50,"currency":"USD","merchant":"Amazon","timestamp":"2025-04-01T14:00:00Z","location":"US"}'
echo
echo "High-risk transaction"
curl -fsS -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"transaction_id":"demo-high","user_id":5678,"amount":900,"currency":"USD","merchant":"QuickCash","timestamp":"2025-04-01T23:30:00Z","location":"NG"}'
echo
