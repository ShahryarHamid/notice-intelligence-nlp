"""Precision@5 for TF-IDF cosine retrieval. Relevance = notice in the query's target category AND containing
>=1 required keyword (stem match). EDIT QUERIES below for your real corpus and re-label relevance by hand if you can."""
import json, re
import pandas as pd
from .retrieve import NoticeRetriever

QUERIES = [  # (query, relevant category, keywords that must appear)
    ("when does the mid-term exam start", "Exams", ["exam"]),
    ("roll number slip collection", "Exams", ["roll"]),
    ("assignment submission deadline on LMS", "Assignments/Projects", ["assignment"]),
    ("project proposal presentation", "Assignments/Projects", ["proposal"]),
    ("fee challan last date", "Fees", ["fee"]),
    ("late fee fine installment", "Fees", ["fee"]),
    ("class rescheduled timetable change", "Classes/Timetable", ["class", "timetable"]),
    ("hackathon registration", "Events", ["hackathon"]),
    ("career fair seminar", "Events", ["career", "seminar"]),
    ("scholarship application", "General/Administration", ["scholarship"]),
    ("office closed holiday", "General/Administration", ["closed"]),
]
df = pd.read_csv("outputs/corpus_with_splits.csv")
retr = NoticeRetriever(df["text"])
rows = []
for q, cat, kws in QUERIES:
    hits = retr.search(q, k=5)
    rel = [int(df.iloc[i]["category"] == cat and any(re.search(k, df.iloc[i]["text"], re.I) for k in kws)) for i, _ in hits]
    rows.append({"query": q, "target_category": cat, "relevant_in_top5": sum(rel), "precision_at_5": sum(rel) / 5})
res = pd.DataFrame(rows); res.to_csv("outputs/retrieval_eval.csv", index=False)
print(res.to_string(index=False)); print("\nMean P@5:", round(res["precision_at_5"].mean(), 4))
json.dump({"mean_precision_at_5": round(res["precision_at_5"].mean(), 4)}, open("outputs/retrieval_eval.json", "w"))
