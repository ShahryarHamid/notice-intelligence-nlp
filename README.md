# University Notice Intelligence System (NLP Project)
Classifies university notices (NB / Logistic Regression + BoW / TF-IDF), extracts dates / deadlines / actions / audience
with transparent rules (regex + NLTK POS), retrieves similar notices (TF-IDF + cosine), Streamlit frontend.

## Run it
```
pip install -r requirements.txt
streamlit run app.py          # trained model + outputs are already included
```
Windows: double-click `run.bat`. Mac/Linux: `bash run.sh`. (First run downloads NLTK data automatically.)
If joblib complains about a scikit-learn version, just retrain: `python -m src.train`.

## Pipeline commands (run from this folder)
| Step | Command |
|---|---|
| Generate synthetic demo data | `python -m src.make_seed_data` |
| Train + compare 6 models, save best | `python -m src.train --data data/notices_seed.csv` |
| Evaluate extraction (test split) | `python -m src.evaluate_extraction` |
| Evaluate retrieval (P@5) | `python -m src.evaluate_retrieval` |
| Frontend | `streamlit run app.py` |

## IMPORTANT - about the data
`data/notices_seed.csv` (500 notices) is **SYNTHETIC**, generated from templates. It lets the system run and be demoed,
but it is **not** the self-collected real corpus your proposal promises. Classification scores on it are near-perfect
because templated text is easy; do not present them as real-world performance.

To get real results (recommended before the report/demo):
1. Copy 300-500 real public notices (university websites / Facebook pages / portals) into `data/real_notices_template.csv`
   (columns: id, source, url, text, category, dates, action, audience, ambiguous - see the example row).
   `dates` = ISO dates joined with `|`; `ambiguous` = 1 if timing is vague ("next week").
2. `python -m src.train --data data/real_notices_template.csv`
3. `python -m src.evaluate_extraction` and `python -m src.evaluate_retrieval` (edit QUERIES in evaluate_retrieval.py to match your data).
4. Report the numbers from step 3 and say in the report which data you used.
Only the classification text + category are needed to train; dates/action/audience columns are only for extraction evaluation.

## Layout
```
app.py                Streamlit frontend
src/                  preprocess, extract (rules), retrieve, train, evaluate_*, make_seed_data
data/                 synthetic seed corpus + real-data template
models/               trained classifier
outputs/              metrics, confusion matrices, error logs
```
