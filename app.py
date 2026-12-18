"""University Notice Intelligence System - Streamlit frontend v3 (Bahria navy & gold theme).
Run:  streamlit run app.py        (needs `python -m src.train` once; the zip already includes a trained model)"""
import html, io, json, os, datetime as dt
import joblib, numpy as np, pandas as pd, streamlit as st
from src.extract import extract_all, find_date_spans, TIME_RE, MONEY_RE, VAGUE_RE, DEADLINE_CUE, EVENT_CUE
from src.preprocess import preprocess, tokenize, sentences
from src.retrieve import NoticeRetriever

st.set_page_config(page_title="Notice Intelligence | Bahria University", page_icon="🎓", layout="wide")
NAVY, GOLD = "#0b2a55", "#c9a227"

# ═════════════════════════════ STYLE ═════════════════════════════
st.markdown("""
<style>
:root{--navy:#0b2a55;--navy2:#123c7a;--gold:#c9a227;--ink:#14213d;--mut:#64748b;--line:#e2e8f0;--card:#fff}
.block-container{padding-top:1.2rem;max-width:1240px}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes grow{from{width:0}}
.hero{position:relative;overflow:hidden;border-radius:20px;padding:1.7rem 2rem;margin-bottom:1.1rem;color:#fff;
  background:radial-gradient(circle at 85% 20%,rgba(201,162,39,.30),transparent 45%),linear-gradient(120deg,#071a38 0%,#0b2a55 55%,#15458f 100%);
  box-shadow:0 10px 30px rgba(11,42,85,.28);animation:rise .5s}
.hero:after{content:"";position:absolute;right:-40px;top:-40px;width:220px;height:220px;border-radius:50%;border:30px solid rgba(201,162,39,.12)}
.hero .uni{font-size:.78rem;letter-spacing:.18em;text-transform:uppercase;color:var(--gold);font-weight:700}
.hero h1{margin:.25rem 0 .2rem;font-size:2.15rem;font-weight:800;color:#fff;letter-spacing:-.5px}
.hero h1 span{color:var(--gold)}
.hero p{margin:0;opacity:.9;max-width:760px;font-size:1.0rem}
.badges{margin-top:.9rem}
.badge{display:inline-block;padding:.22rem .75rem;border-radius:999px;font-size:.76rem;font-weight:700;margin:.15rem .3rem .15rem 0;
  background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.25);color:#fff}
.badge.g{background:var(--gold);color:#0b2a55;border-color:var(--gold)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem;margin-bottom:1rem}
.stat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:.8rem 1rem;border-top:4px solid var(--gold);animation:rise .5s}
.stat .v{font-size:1.5rem;font-weight:800;color:var(--navy);line-height:1.1}
.stat .l{font-size:.74rem;text-transform:uppercase;letter-spacing:.08em;color:var(--mut);font-weight:700}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:1.05rem 1.25rem;margin-bottom:.85rem;
  box-shadow:0 2px 10px rgba(11,42,85,.05);animation:rise .45s}
.card h4{margin:0 0 .7rem;font-size:.78rem;text-transform:uppercase;letter-spacing:.1em;color:var(--navy);font-weight:800;
  border-left:4px solid var(--gold);padding-left:.55rem}
.pipe{display:flex;gap:.4rem;flex-wrap:wrap;margin:.2rem 0 1rem}
.step{flex:1;min-width:130px;background:#fff;border:1px solid var(--line);border-radius:12px;padding:.5rem .7rem;position:relative}
.step.done{border-color:var(--navy);background:linear-gradient(180deg,#fff,#eef3fb)}
.step .n{position:absolute;top:-9px;left:10px;background:var(--navy);color:#fff;border-radius:999px;font-size:.68rem;font-weight:800;padding:0 .45rem}
.step.done .n{background:var(--gold);color:var(--navy)}
.step b{font-size:.8rem;color:var(--navy)}
.step small{display:block;color:var(--mut);font-size:.72rem;line-height:1.25}
.ringwrap{display:flex;gap:1.1rem;align-items:center}
.ring{--p:0;--c:#16a34a;width:112px;height:112px;border-radius:50%;flex-shrink:0;display:flex;align-items:center;justify-content:center;
  background:conic-gradient(var(--c) calc(var(--p)*1%),#e5e9f2 0)}
.ring div{width:84px;height:84px;border-radius:50%;background:#fff;display:flex;align-items:center;justify-content:center;
  font-weight:800;font-size:1.35rem;color:var(--navy)}
.cat{font-size:1.65rem;font-weight:800;color:var(--navy);line-height:1.1}
.sub{color:var(--mut);font-size:.88rem;margin-top:.25rem}
.bar-row{display:flex;align-items:center;gap:.6rem;margin:.3rem 0;font-size:.84rem}
.bar-lbl{width:150px;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar-bg{flex:1;height:10px;border-radius:9px;background:#e9eef6;overflow:hidden}
.bar-fg{height:100%;border-radius:9px;background:linear-gradient(90deg,#4f7cc4,#15458f);animation:grow .8s}
.bar-fg.top{background:linear-gradient(90deg,#e0b83a,#c9a227)}
.bar-pct{width:44px;text-align:right;font-variant-numeric:tabular-nums;color:var(--mut)}
.chip{display:inline-block;padding:.24rem .72rem;border-radius:999px;font-size:.82rem;font-weight:600;margin:.15rem .25rem .15rem 0}
.chip.aud{background:#e8effa;color:#0b2a55;border:1px solid #b9cdee}
.chip.time{background:#e0f2fe;color:#075985;border:1px solid #bae6fd}
.chip.vague{background:#fef3c7;color:#92400e;border:1px solid #fcd34d}
.chip.money{background:#dcfce7;color:#166534;border:1px solid #86efac}
.chip.why{background:#fff7dd;color:#7a5b00;border:1px solid #f0d675}
.tl{position:relative;margin-left:.5rem;padding-left:1.3rem;border-left:3px solid #d6e0f0}
.tl .item{position:relative;display:flex;gap:.9rem;align-items:center;padding:.55rem .8rem;margin:.55rem 0;border-radius:12px;
  background:#f8fafd;border:1px solid var(--line)}
.tl .item:before{content:"";position:absolute;left:-1.82rem;top:50%;width:13px;height:13px;border-radius:50%;background:var(--gold);
  border:3px solid #fff;box-shadow:0 0 0 2px var(--navy);transform:translateY(-50%)}
.big{min-width:60px;text-align:center;border-radius:10px;padding:.35rem .2rem;font-weight:800;line-height:1.05;color:#fff;font-size:1.25rem}
.big small{display:block;font-size:.66rem;font-weight:700;opacity:.9;letter-spacing:.07em}
.big.deadline{background:linear-gradient(135deg,#dc2626,#f97316)}
.big.event{background:linear-gradient(135deg,#0b2a55,#15458f)}
.big.date{background:linear-gradient(135deg,#64748b,#94a3b8)}
.role{font-weight:700;font-size:.95rem;color:var(--ink)}
.meta{font-size:.8rem;color:var(--mut)}
.tag{font-size:.68rem;padding:.1rem .5rem;border-radius:6px;margin-left:.45rem;font-weight:800}
.tag.warn{background:#fef3c7;color:#92400e}.tag.soon{background:#fee2e2;color:#b91c1c}.tag.ok{background:#dcfce7;color:#166534}
.hl{line-height:1.95;font-size:1rem;white-space:pre-wrap;color:var(--ink)}
mark{padding:.08rem .3rem;border-radius:6px;color:inherit;font-weight:600}
mark.d-deadline{background:#fecaca;box-shadow:inset 0 -2px 0 #dc2626}
mark.d-event{background:#c7d8f5;box-shadow:inset 0 -2px 0 #15458f}
mark.d-date{background:#e2e8f0;box-shadow:inset 0 -2px 0 #94a3b8}
mark.m-time{background:#bae6fd;box-shadow:inset 0 -2px 0 #0284c7}
mark.m-money{background:#bbf7d0;box-shadow:inset 0 -2px 0 #16a34a}
mark.m-vague{background:#fde68a;box-shadow:inset 0 -2px 0 #d97706}
mark.m-aud{background:#e9d5ff;box-shadow:inset 0 -2px 0 #9333ea}
mark.m-act{background:#99f6e4;box-shadow:inset 0 -2px 0 #0d9488}
.legend span{margin-right:.8rem;font-size:.78rem}
.action{display:flex;gap:.65rem;padding:.5rem .1rem;border-bottom:1px dashed var(--line)}
.action:last-child{border-bottom:none}
.action .n{background:var(--navy);color:var(--gold);border-radius:50%;width:23px;height:23px;display:flex;align-items:center;
  justify-content:center;font-size:.75rem;font-weight:800;flex-shrink:0;margin-top:2px}
.sim{border-left:4px solid var(--gold);padding:.55rem .95rem;margin:.5rem 0;border-radius:0 12px 12px 0;background:#fff;border-top:1px solid var(--line);
  border-right:1px solid var(--line);border-bottom:1px solid var(--line)}
.sim .h{font-size:.8rem;font-weight:800;color:var(--navy);margin-bottom:.15rem}
.summary{background:linear-gradient(120deg,#fff9e6,#fff);border:1px solid #f0d675;border-radius:16px;padding:1rem 1.25rem;margin-bottom:.85rem;
  color:var(--ink);font-size:1.02rem;line-height:1.6;animation:rise .4s}
.summary b{color:var(--navy)}
.warnbox{background:#fff7ed;border:1px solid #fdba74;color:#9a3412;border-radius:12px;padding:.6rem .9rem;font-size:.86rem;margin:.4rem 0}
.foot{color:var(--mut);font-size:.78rem;text-align:center;margin:2rem 0 .5rem}
div.stButton>button[kind="primary"]{background:linear-gradient(120deg,#0b2a55,#15458f);border:none;font-weight:700;border-radius:12px;padding:.55rem 1rem}
div.stButton>button[kind="primary"]:hover{background:linear-gradient(120deg,#c9a227,#e0b83a);color:#0b2a55}
div.stButton>button{border-radius:10px}
button[data-baseweb="tab"]{font-weight:700}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#071a38,#0b2a55);}
section[data-testid="stSidebar"] *{color:#e8eefb}
section[data-testid="stSidebar"] .stButton>button{background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.2);color:#fff;text-align:left}
.sb-brand{font-size:1.15rem;font-weight:800;color:#fff}.sb-brand span{color:var(--gold)}
.sb-card{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.15);border-radius:12px;padding:.6rem .8rem;margin:.5rem 0;font-size:.82rem}
@media(max-width:800px){.stats{grid-template-columns:repeat(2,1fr)}}
</style>
""", unsafe_allow_html=True)

# ═════════════════════════════ LOAD ═════════════════════════════
if not os.path.exists("models/classifier.joblib"):
    st.error("Model not found. Run `python -m src.train` first."); st.stop()

@st.cache_resource(show_spinner="Loading model and search index…")
def load():
    clf = joblib.load("models/classifier.joblib")
    corpus = pd.read_csv("outputs/corpus_with_splits.csv")
    return clf, corpus, NoticeRetriever(corpus["text"])

@st.cache_data(show_spinner=False)
def corpus_dates(_corpus, n):
    rows = []
    for _, r in _corpus.iterrows():
        for d in extract_all(r["text"])["dates"]:
            if d["iso"].startswith("--"): continue
            rows.append({"date": d["iso"], "role": d["role"], "category": r["category"],
                         "notice": r["text"][:160].replace("\n", " ") + "…", "ambiguous": d["ambiguous"]})
    return pd.DataFrame(rows)

def jload(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

clf, corpus, retr = load()
pipe = clf["pipeline"]
ext_eval, ret_eval = jload("outputs/extraction_eval.json"), jload("outputs/retrieval_eval.json")
final_rep = jload("outputs/final_report.json")
IS_SYNTH = "source" in corpus and set(corpus["source"].astype(str).unique()) <= {"SYNTHETIC"}

SAMPLES = {
    "📝 Exam datesheet": "Notice: The mid-term examinations for all BS CS students will be held from 12-16 January 2027 at 9:00 AM in the Main Auditorium. The date sheet is attached. Students must collect their roll number slips from the examination cell by 5 January 2027. Candidates without admit cards will not be allowed to appear in the paper.",
    "💰 Fee challan": "Accounts Office: All BS AI students of Semester 5 are required to pay the Spring 2027 semester fee at any designated bank branch by 20 December 2026. A late fee of Rs. 500 per day will be charged after the due date. Please submit the paid challan copy to the accounts office. Defaulters will not be allowed to sit in the examination.",
    "📚 Assignment": "Assignment 2 of Natural Language Processing is assigned to BS AI students of Semester 5. Students must submit the assignment on the LMS on or before 15 December 2026. Late submissions will not be accepted. Project proposal presentations will take place on 22 December 2026.",
    "🎉 Event": "The School of Artificial Intelligence is organizing a hackathon on 03/02/2027 at 10:00 AM in Seminar Hall. All students are invited to register through the Google form. Certificates will be awarded to all participants.",
    "⚠️ Vague timing": "All final year students are informed that the viva voce for the project will be held next week. The revised schedule will be announced soon. Students are requested to contact their supervisor for details.",
}

# ═════════════════════════════ HELPERS ═════════════════════════════
def read_upload(f):
    if f.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        txt = "\n".join((p.extract_text() or "") for p in PdfReader(f).pages)
        if not txt.strip(): st.warning("No text found - scanned/image PDFs are out of scope.")
        return txt
    return f.read().decode("utf-8", errors="ignore")

def esc(x): return html.escape(str(x))
def pretty(iso): return dt.date.fromisoformat(iso).strftime("%d %b %Y")
def date_role(text, start):
    before = text[max(0, start - 45):start]
    return "deadline" if DEADLINE_CUE.search(before) else "event" if EVENT_CUE.search(before) else "date"

def highlight(text, out):
    spans = [(d["start"], d["end"], "d-" + date_role(text, d["start"]), 3) for d in find_date_spans(text)]
    spans += [(m.start(), m.end(), "m-time", 3) for m in TIME_RE.finditer(text)]
    spans += [(m.start(), m.end(), "m-money", 3) for m in MONEY_RE.finditer(text)]
    spans += [(m.start(), m.end(), "m-vague", 3) for m in VAGUE_RE.finditer(text)]
    for phrase, cls in [(a, "m-aud") for a in out["audience"][:3]] + [(a, "m-act") for a in out["actions"]]:
        i = text.lower().find(phrase.lower())
        if i >= 0: spans.append((i, i + len(phrase), cls, 1))
    spans.sort(key=lambda s: (s[0], -s[3], -(s[1] - s[0])))
    res, pos = [], 0
    for s, e, cls, _ in spans:
        if s < pos: continue
        res.append(esc(text[pos:s])); res.append('<mark class="%s">%s</mark>' % (cls, esc(text[s:e]))); pos = e
    res.append(esc(text[pos:]))
    return "".join(res)

def bars(proba, classes):
    top = int(proba.argmax()); rows = []
    for i, (c, p) in sorted(enumerate(zip(classes, proba)), key=lambda x: -x[1][1]):
        rows.append('<div class="bar-row"><div class="bar-lbl">%s</div><div class="bar-bg"><div class="bar-fg %s" style="width:%.1f%%"></div></div>'
                    '<div class="bar-pct">%.0f%%</div></div>' % (esc(c), "top" if i == top else "", p * 100, p * 100))
    return "".join(rows)

def explain(clean, pred_idx, k=8):
    """Top terms pushing the model toward the predicted class (works for NB and LR)."""
    vec, c = pipe.named_steps["vec"], pipe.named_steps["clf"]
    X = vec.transform([clean]).toarray()[0]
    W = c.coef_ if hasattr(c, "coef_") and c.coef_.shape[0] == len(c.classes_) else c.feature_log_prob_
    idx = np.nonzero(X)[0]
    if len(idx) == 0: return [], 0
    others = np.delete(W[:, idx], pred_idx, axis=0).mean(axis=0)
    contrib = X[idx] * (W[pred_idx, idx] - others)
    names = vec.get_feature_names_out()[idx]
    order = np.argsort(-contrib)[:k]
    mx = max(contrib[order[0]], 1e-9)
    return [(names[j], max(contrib[j], 0) / mx) for j in order if contrib[j] > 0], len(idx)

def date_card(d):
    role = {"event date": "event"}.get(d["role"], d["role"])
    label = {"deadline": "Deadline", "event": "Event date", "date": "Date"}[role]
    tags = ""
    if d["iso"].startswith("--"):
        mon, day = int(d["iso"][2:4]), int(d["iso"][5:7])
    else:
        yr, mon, day = int(d["iso"][:4]), int(d["iso"][5:7]), int(d["iso"][8:10])
        delta = (dt.date(yr, mon, day) - dt.date.today()).days
        tags += ('<span class="tag warn">%dd ago</span>' % -delta if delta < 0 else
                 '<span class="tag soon">in %dd</span>' % delta if delta <= 7 else '<span class="tag ok">in %dd</span>' % delta)
    if d["ambiguous"]: tags += '<span class="tag warn">⚠ verify</span>'
    mname = dt.date(2000, mon, 1).strftime("%b").upper()
    note = " · " + esc(d["note"]) if d["note"] else ""
    return ('<div class="item"><div class="big %s"><small>%s</small>%d</div><div><div class="role">%s%s</div>'
            '<div class="meta">“%s” → %s%s</div></div></div>' % (role, mname, day, label, tags, esc(d["text"]), d["iso"], note))

def make_summary(best, out):
    s = "This looks like a <b>%s</b> notice" % esc(best)
    if out["audience"]: s += " for <b>%s</b>" % esc(out["audience"][0])
    s += "."
    if out["actions"]:
        s += " <b>What to do:</b> " + "; ".join(esc(a) for a in out["actions"][:3]) + "."
    full = sorted([d for d in out["dates"] if not d["iso"].startswith("--")], key=lambda d: d["iso"])
    dl = [d for d in full if d["role"] == "deadline"] or full
    if dl:
        d = dl[0]; delta = (dt.date.fromisoformat(d["iso"]) - dt.date.today()).days
        when = "in %d days" % delta if delta > 0 else "today" if delta == 0 else "%d days ago" % -delta
        s += " <b>Key date:</b> %s (%s, %s)." % (pretty(d["iso"]), esc(d["role"]), when)
    elif out["dates"]: s += " <b>Date found without a year</b> - check the official notice."
    else: s += " <b>No explicit date</b> was found."
    if out["vague_time_phrases"]:
        s += " ⚠ Vague timing (%s) - not guessed, please verify." % esc(", ".join(sorted(set(v.lower() for v in out["vague_time_phrases"]))))
    return s

def make_ics(out, best):
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    desc = " | ".join(out["actions"][:3]).replace(",", "\\,").replace(";", "\\;")
    ev = []
    for n, d in enumerate(out["dates"]):
        if d["iso"].startswith("--"): continue
        day = dt.date.fromisoformat(d["iso"]); nxt = day + dt.timedelta(days=1)
        ev += ["BEGIN:VEVENT", "UID:notice-%d-%s@bahria-nlp" % (n, d["iso"]), "DTSTAMP:" + now,
               "DTSTART;VALUE=DATE:" + day.strftime("%Y%m%d"), "DTEND;VALUE=DATE:" + nxt.strftime("%Y%m%d"),
               "SUMMARY:%s: %s notice" % (d["role"].title(), best.replace(",", "\\,")), "DESCRIPTION:" + desc, "END:VEVENT"]
    return "\r\n".join(["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Notice Intelligence//EN"] + ev + ["END:VCALENDAR"]) if ev else ""

def analyze(text):
    clean = preprocess(text); proba = pipe.predict_proba([clean])[0]; classes = list(pipe.classes_)
    return dict(clean=clean, proba=proba, classes=classes, best=classes[int(proba.argmax())], out=extract_all(text))

def load_text(t):
    st.session_state.text = t; st.session_state.run = True
def remember(text, best, conf):
    h = st.session_state.setdefault("hist", [])
    if not h or h[0]["text"] != text: h.insert(0, {"text": text, "cat": best, "conf": conf}); del h[6:]

# ═════════════════════════════ SIDEBAR ═════════════════════════════
with st.sidebar:
    st.markdown('<div class="sb-brand">⚓ Notice <span>Intelligence</span></div><div style="font-size:.75rem;opacity:.75">Bahria University · School of AI</div>', unsafe_allow_html=True)
    acc = None
    if final_rep:
        acc = final_rep["classification_report"].get("accuracy")
    st.markdown('<div class="sb-card"><b>Model</b><br>%s<br><b>Corpus</b><br>%d notices · %d categories<br><b>Data</b><br>%s</div>'
                % (esc(clf["name"]), len(corpus), corpus["category"].nunique(), "⚠ SYNTHETIC demo data" if IS_SYNTH else "Self-collected corpus"), unsafe_allow_html=True)
    st.markdown('<div class="sb-card"><b>How to use</b><br>1. Paste or upload a notice<br>2. Click <i>Analyze</i><br>3. Read the summary, add dates to your calendar</div>', unsafe_allow_html=True)
    if st.session_state.get("hist"):
        st.markdown("**Recent analyses**")
        for n, h in enumerate(st.session_state["hist"]):
            st.button("%s · %.0f%%" % (h["cat"], h["conf"] * 100), key="h%d" % n, on_click=load_text, args=(h["text"],))
    st.markdown('<div style="font-size:.72rem;opacity:.7;margin-top:1rem">Shahryar Hamid · Muneeb ur Rehman Mirza<br>NLP Semester Project · Fall 2026</div>', unsafe_allow_html=True)

# ═════════════════════════════ HERO ═════════════════════════════
st.markdown('<div class="hero"><div class="uni">Bahria University · School of Artificial Intelligence</div>'
            '<h1>University Notice <span>Intelligence</span></h1>'
            '<p>Paste any notice and get its category, deadlines, required actions and target audience - using explainable NLP, no black-box APIs. '
            'Assistive only: the official notice is always the authority.</p>'
            '<div class="badges"><span class="badge g">NLP · Fall 2026</span><span class="badge">TF-IDF</span><span class="badge">Naive Bayes / Logistic Regression</span>'
            '<span class="badge">POS + Regex rules</span><span class="badge">Cosine retrieval</span></div></div>', unsafe_allow_html=True)

cnt_dates = len(corpus_dates(corpus, len(corpus)))
mf1 = ext_eval["dates"]["f1"] if ext_eval else None
st.markdown('<div class="stats"><div class="stat"><div class="v">%d</div><div class="l">Notices indexed</div></div>'
            '<div class="stat"><div class="v">%d</div><div class="l">Categories</div></div>'
            '<div class="stat"><div class="v">%d</div><div class="l">Dates extracted</div></div>'
            '<div class="stat"><div class="v">%s</div><div class="l">Test accuracy</div></div></div>'
            % (len(corpus), corpus["category"].nunique(), cnt_dates, ("%.0f%%" % (acc * 100)) if acc else "-"), unsafe_allow_html=True)
if IS_SYNTH:
    st.markdown('<div class="warnbox">⚠ <b>Demo mode:</b> the stored corpus is synthetic, so scores shown here are inflated. '
                'Replace <code>data/notices_seed.csv</code> with real notices and retrain before reporting results.</div>', unsafe_allow_html=True)

tabs = st.tabs(["🔍 Analyze", "📦 Batch", "🗂 Search", "📅 Calendar", "📊 Insights", "ℹ️ About"])

# ═════════════════════════════ ANALYZE ═════════════════════════════
with tabs[0]:
    st.session_state.setdefault("text", "")
    st.markdown("**Quick samples**")
    cols = st.columns(len(SAMPLES))
    for col, (name, body) in zip(cols, SAMPLES.items()):
        col.button(name, key="s_" + name, on_click=load_text, args=(body,), width="stretch")
    up = st.file_uploader("…or upload a .txt / text-based .pdf", type=["txt", "pdf"])
    if up and st.session_state.get("_up") != up.name:
        st.session_state._up = up.name; st.session_state.text = read_upload(up); st.session_state.run = True
    text = st.text_area("Notice text", key="text", height=170, placeholder="Paste a university notice here…")
    go = st.button("✨ Analyze notice", type="primary", width="stretch")

    if (go or st.session_state.pop("run", False)) and text.strip():
        R = analyze(text); out, best, proba, classes, clean = R["out"], R["best"], R["proba"], R["classes"], R["clean"]
        conf = float(proba.max()); remember(text, best, conf)
        terms, nfeat = explain(clean, int(proba.argmax()))
        ntok = len(tokenize(text))

        steps = [("Input", "%d chars" % len(text)), ("Preprocess", "%d sentences · %d tokens → %d terms" % (len(sentences(text)), ntok, len(clean.split()))),
                 ("Features", "%d TF-IDF features" % nfeat), ("Classify", esc(clf["name"])),
                 ("Extract", "%d dates · %d actions · %d audience" % (len(out["dates"]), len(out["actions"]), len(out["audience"]))),
                 ("Retrieve", "cosine similarity")]
        st.markdown('<div class="pipe">' + "".join('<div class="step done"><span class="n">%d</span><b>%s</b><small>%s</small></div>' % (i + 1, a, b)
                    for i, (a, b) in enumerate(steps)) + "</div>", unsafe_allow_html=True)

        st.markdown('<div class="summary">📌 ' + make_summary(best, out) + "</div>", unsafe_allow_html=True)

        c1, c2 = st.columns([1.05, 1.2])
        with c1:
            col = "#16a34a" if conf >= .7 else "#d97706" if conf >= .5 else "#dc2626"
            lvl = "High confidence" if conf >= .7 else "Medium confidence" if conf >= .5 else "Low confidence - verify manually"
            st.markdown('<div class="card"><h4>Predicted category</h4><div class="ringwrap"><div class="ring" style="--p:%.0f;--c:%s"><div>%.0f%%</div></div>'
                        '<div><div class="cat">%s</div><div class="sub">%s</div></div></div></div>' % (conf * 100, col, conf * 100, esc(best), lvl), unsafe_allow_html=True)
            why = "".join('<span class="chip why">%s <small>%.0f%%</small></span>' % (esc(t), w * 100) for t, w in terms) or "<i>No strong terms.</i>"
            st.markdown('<div class="card"><h4>Why this category? (top terms)</h4>%s<div class="sub" style="margin-top:.4rem">Stemmed words that pushed the model toward “%s”.</div></div>' % (why, esc(best)), unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="card"><h4>Class probabilities</h4>%s</div>' % bars(proba, classes), unsafe_allow_html=True)

        st.markdown('<div class="card"><h4>Notice with detected entities</h4><div class="hl">%s</div><hr style="border:none;border-top:1px solid #e2e8f0;margin:.8rem 0 .5rem">'
                    '<div class="legend"><span><mark class="d-deadline">deadline</mark></span><span><mark class="d-event">event date</mark></span><span><mark class="d-date">date</mark></span>'
                    '<span><mark class="m-time">time</mark></span><span><mark class="m-money">amount</mark></span><span><mark class="m-vague">vague timing</mark></span>'
                    '<span><mark class="m-aud">audience</mark></span><span><mark class="m-act">action</mark></span></div></div>' % highlight(text, out), unsafe_allow_html=True)

        a, b = st.columns(2)
        with a:
            body = "".join(date_card(d) for d in sorted(out["dates"], key=lambda d: d["iso"])) or "<i>No explicit dates found.</i>"
            st.markdown('<div class="card"><h4>📅 Dates & deadlines timeline</h4><div class="tl">%s</div></div>' % body, unsafe_allow_html=True)
            extra = "".join('<span class="chip time">🕒 %s</span>' % esc(t) for t in out["times"]) + "".join('<span class="chip money">💰 %s</span>' % esc(m.group(0)) for m in MONEY_RE.finditer(text))
            if extra: st.markdown('<div class="card"><h4>Times & amounts</h4>%s</div>' % extra, unsafe_allow_html=True)
            if out["vague_time_phrases"]:
                chips = "".join('<span class="chip vague">⚠ %s</span>' % esc(v) for v in sorted(set(x.lower() for x in out["vague_time_phrases"])))
                st.markdown('<div class="card"><h4>Vague timing - flagged, not guessed</h4>%s</div>' % chips, unsafe_allow_html=True)
        with b:
            acts = "".join('<div class="action"><div class="n">%d</div><div>%s</div></div>' % (i, esc(x[0].upper() + x[1:])) for i, x in enumerate(out["actions"], 1)) or "<i>No explicit actions found.</i>"
            st.markdown('<div class="card"><h4>✅ Required actions</h4>%s</div>' % acts, unsafe_allow_html=True)
            aud = "".join('<span class="chip aud">👥 %s</span>' % esc(x) for x in out["audience"]) or "<i>No target audience found.</i>"
            st.markdown('<div class="card"><h4>🎯 Target audience</h4>%s</div>' % aud, unsafe_allow_html=True)

        d1, d2, d3 = st.columns(3)
        ics = make_ics(out, best)
        if ics: d1.download_button("📆 Add dates to calendar (.ics)", ics, "notice_dates.ics", "text/calendar", width="stretch")
        d2.download_button("⬇ Result as JSON", json.dumps({"category": best, "confidence": round(conf, 4), "probabilities": dict(zip(classes, [round(float(x), 4) for x in proba])), **out}, indent=2),
                           "notice_analysis.json", "application/json", width="stretch")
        d3.download_button("📝 Plain-text summary", html.unescape(make_summary(best, out).replace("<b>", "").replace("</b>", "")), "notice_summary.txt", width="stretch")

        st.markdown("#### 🔗 Similar stored notices")
        sims = retr.search(text, k=5)
        for i, s in sims:
            r = corpus.iloc[i]
            st.markdown('<div class="sim"><div class="h">%s · cosine %.2f</div>%s%s</div>' % (esc(r["category"]), s, esc(r["text"][:320]), "…" if len(r["text"]) > 320 else ""), unsafe_allow_html=True)
        if not sims: st.caption("No similar notices found.")

        with st.expander("🧪 Preprocessing, step by step (for your report)"):
            raw = sentences(text)
            st.markdown("**1. Sentence tokenization** (%d sentences)" % len(raw)); st.code("\n".join("[%d] %s" % (i + 1, " ".join(s.split())) for i, s in enumerate(raw)))
            st.markdown("**2. Word tokens** - lowercased, punctuation stripped, dates / times / amounts masked"); st.code(" | ".join(tokenize(text)))
            st.markdown("**3. Stopwords removed + Porter stemming** - what the classifier sees"); st.code(clean)
    elif go:
        st.info("Paste some notice text first.")

# ═════════════════════════════ BATCH ═════════════════════════════
with tabs[1]:
    st.markdown("Classify many notices at once. Paste notices separated by a line containing only `---`, or upload a CSV with a **text** column.")
    bu = st.file_uploader("CSV with a 'text' column (optional)", type=["csv"], key="bcsv")
    btxt = st.text_area("Notices (separate with ---)", height=160, key="btxt", placeholder="Notice one…\n---\nNotice two…")
    if st.button("Run batch", type="primary"):
        items = []
        if bu is not None:
            dfu = pd.read_csv(bu)
            if "text" in dfu.columns: items = dfu["text"].dropna().astype(str).tolist()
            else: st.error("CSV needs a 'text' column.")
        if btxt.strip(): items += [x.strip() for x in btxt.split("\n---") if x.strip()]
        if items:
            P = pipe.predict_proba([preprocess(t) for t in items]); cls = list(pipe.classes_); rows = []
            for t, p in zip(items, P):
                o = extract_all(t); dls = [d["iso"] for d in o["dates"] if d["role"] == "deadline"]
                rows.append({"category": cls[int(p.argmax())], "confidence": round(float(p.max()), 3), "deadlines": ", ".join(dls),
                             "n_dates": len(o["dates"]), "n_actions": len(o["actions"]), "audience": o["audience"][0] if o["audience"] else "",
                             "vague_timing": bool(o["vague_time_phrases"]), "preview": t[:110].replace("\n", " ") + "…"})
            bdf = pd.DataFrame(rows)
            m1, m2, m3 = st.columns(3); m1.metric("Notices", len(bdf)); m2.metric("Avg confidence", "%.0f%%" % (bdf["confidence"].mean() * 100)); m3.metric("Need review (<50%)", int((bdf["confidence"] < .5).sum()))
            st.bar_chart(bdf["category"].value_counts(), color="#0b2a55")
            st.dataframe(bdf, hide_index=True, width="stretch")
            st.download_button("⬇ Download results (CSV)", bdf.to_csv(index=False), "batch_results.csv", "text/csv")
        elif bu is None: st.info("Add some notices first.")

# ═════════════════════════════ SEARCH ═════════════════════════════
with tabs[2]:
    q = st.text_input("🔎 Search stored notices", placeholder="e.g. fee challan last date, hackathon registration, roll number slip")
    f1, f2 = st.columns([3, 1])
    cat = f1.multiselect("Filter by category", sorted(corpus["category"].unique()))
    k = f2.slider("Results", 3, 15, 5)
    if q:
        mask = corpus["category"].isin(cat).values if cat else None
        res = retr.search(q, k=k, mask=mask)
        st.caption("%d results · TF-IDF + cosine similarity" % len(res))
        for i, s in res:
            r = corpus.iloc[i]
            st.markdown('<div class="sim"><div class="h">%s · cosine %.3f · %s</div>%s</div>' % (esc(r["category"]), s, esc(r.get("source", "")), esc(r["text"])), unsafe_allow_html=True)
        if not res: st.info("No matches.")
    else: st.caption("Type a query. Ranking uses TF-IDF vectors and cosine similarity (uni+bigrams).")

# ═════════════════════════════ CALENDAR ═════════════════════════════
with tabs[3]:
    allrows = corpus_dates(corpus, len(corpus))
    ref = st.date_input("Show dates on/after", dt.date.today())
    if len(allrows):
        allrows = allrows.assign(_d=pd.to_datetime(allrows["date"]).dt.date)
        sel = allrows[allrows["_d"] >= ref]
        n30 = int(((allrows["_d"] >= ref) & (allrows["_d"] <= ref + dt.timedelta(days=30)) & (allrows["role"] == "deadline")).sum())
        m1, m2, m3 = st.columns(3); m1.metric("Upcoming dates", len(sel)); m2.metric("Deadlines in next 30 days", n30); m3.metric("Flagged ambiguous", int(sel["ambiguous"].sum()))
        c1, c2 = st.columns(2)
        roles = c1.multiselect("Role", sorted(sel["role"].unique()), default=list(sel["role"].unique()))
        cats = c2.multiselect("Category ", sorted(sel["category"].unique()))
        sel = sel[sel["role"].isin(roles)]
        if cats: sel = sel[sel["category"].isin(cats)]
        if len(sel):
            st.bar_chart(sel.assign(month=pd.to_datetime(sel["date"]).dt.strftime("%Y-%m")).groupby("month").size(), color="#c9a227")
            st.dataframe(sel.drop(columns="_d").sort_values("date"), hide_index=True, width="stretch")
        else: st.info("No upcoming dates match.")
    else: st.info("No dates in the stored corpus.")

# ═════════════════════════════ INSIGHTS ═════════════════════════════
with tabs[4]:
    if IS_SYNTH: st.markdown('<div class="warnbox">⚠ These metrics come from the <b>synthetic</b> corpus. Retrain on real notices before reporting.</div>', unsafe_allow_html=True)
    m = st.columns(4)
    if ext_eval:
        m[0].metric("Date extraction F1", "%.2f" % ext_eval["dates"]["f1"]); m[1].metric("Action F1 (token)", "%.2f" % ext_eval["action_token_level"]["f1"])
        m[2].metric("Audience F1 (token)", "%.2f" % ext_eval["audience_token_level"]["f1"])
    if ret_eval: m[3].metric("Retrieval P@5", "%.2f" % ret_eval["mean_precision_at_5"])
    l, r = st.columns(2)
    if os.path.exists("outputs/category_distribution.csv"):
        cd = pd.read_csv("outputs/category_distribution.csv", index_col=0); l.subheader("Category distribution"); l.bar_chart(cd["count"], color="#0b2a55")
    if os.path.exists("outputs/model_comparison.csv"):
        mc = pd.read_csv("outputs/model_comparison.csv"); r.subheader("Model comparison (test macro-F1)"); r.bar_chart(mc.set_index("model")["macro_F1"], color="#c9a227", horizontal=True)
        st.subheader("Full comparison table"); st.dataframe(mc, hide_index=True, width="stretch")
    if os.path.exists("outputs/top_terms_per_class.csv"): st.subheader("Top terms per class (explainability)"); st.dataframe(pd.read_csv("outputs/top_terms_per_class.csv"), hide_index=True, width="stretch")
    if os.path.exists("outputs/confusion_matrices.png"):
        with st.expander("Confusion matrices (all 6 models)"): st.image("outputs/confusion_matrices.png")
    if os.path.exists("outputs/extraction_errors.csv"):
        with st.expander("Extraction error log (for error analysis)"): st.dataframe(pd.read_csv("outputs/extraction_errors.csv"), hide_index=True, width="stretch")

# ═════════════════════════════ ABOUT ═════════════════════════════
with tabs[5]:
    st.markdown('<div class="card"><h4>Project</h4><b>University Notice Intelligence System</b> - an NLP-based approach to automatic notice classification, information extraction and deadline retrieval.<br>'
                'Bahria University · BS Artificial Intelligence · Semester 5 · Natural Language Processing, Fall 2026<br><br>'
                '<b>Team:</b> Shahryar Hamid (09-136242-046) · Muneeb ur Rehman Mirza (09-136242-039)</div>', unsafe_allow_html=True)
    st.subheader("Mapping project to course topics")
    st.table(pd.DataFrame([
        ["Text preprocessing", "Sentence/word tokenization, case normalization, punctuation handling, stopword removal, Porter stemming (src/preprocess.py)"],
        ["TF-IDF / Vector Space Models", "Feature representation for classification and notice search"],
        ["N-grams and frequency patterns", "Unigram and bigram features (e.g. “date sheet”, “fee submission”)"],
        ["Cosine similarity", "Ranking of stored notices against a query (src/retrieve.py)"],
        ["POS tagging / rule-based NLP", "Action and audience phrases via NLTK POS tags + regex rules; date regex (src/extract.py)"],
        ["Statistical classification & evaluation", "Naive Bayes, Logistic Regression; accuracy, P/R/F1, confusion matrix (src/train.py)"]], columns=["Course topic", "Implementation"]))
    st.subheader("Scope and limitations")
    st.markdown("- English notices only; scanned/image PDFs and handwriting are out of scope.\n- Extracts **explicit** dates, actions and audience; vague or implied timing is flagged, never guessed.\n"
                "- Assistive tool - the official notice is always the authority.\n- No GPT/Gemini-style APIs or transformer black boxes: every step is inspectable.")

st.markdown('<div class="foot">Bahria University · School of Artificial Intelligence · NLP Semester Project Fall 2026 · Verify against the official notice</div>', unsafe_allow_html=True)
