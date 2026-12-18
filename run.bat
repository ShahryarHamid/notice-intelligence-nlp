@echo off
if not exist data\notices_seed.csv python -m src.make_seed_data
if not exist models\classifier.joblib python -m src.train --data data/notices_seed.csv
streamlit run app.py
