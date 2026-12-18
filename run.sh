#!/usr/bin/env bash
# One-click: trains if needed, then launches the app.   Usage: bash run.sh
set -e
[ -f data/notices_seed.csv ] || python -m src.make_seed_data
[ -f models/classifier.joblib ] || python -m src.train --data data/notices_seed.csv
streamlit run app.py
