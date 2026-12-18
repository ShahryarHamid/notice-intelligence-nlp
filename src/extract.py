"""Rule-based information extraction: dates, deadlines, actions, audience.
Transparent regex + POS-informed rules (NLTK). No ML, no APIs."""
import re
import datetime as dt
import nltk
from nltk.tokenize import sent_tokenize, TreebankWordTokenizer

# ---------- NLTK resources (download once, quietly) ----------
for _pkg, _path in [("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
                    ("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet"),
                    ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
                    ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng")]:
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_pkg, quiet=True)

MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7,
          "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
M = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

RANGE_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:-|–|to)\s*(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({M})\b\.?(?:,?\s*(\d{{4}}))?", re.I)
DMY_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({M})\b\.?(?:,?\s*(\d{{4}}))?", re.I)
MDY_RE = re.compile(rf"\b({M})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s*(\d{{4}}))?", re.I)
NUM_RE = re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4}|\d{2})\b")
ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s?(?:a\.?m\.?|p\.?m\.?)\b|\b(?:[01]?\d|2[0-3]):[0-5]\d\b", re.I)
MONEY_RE = re.compile(r"\b(?:rs\.?|pkr)\s*\d[\d,]*", re.I)

VAGUE_RE = re.compile(r"\b(?:today|tomorrow|tonight|yesterday|next\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
                      r"this\s+(?:week|month|friday|monday)|(?:in\s+the\s+)?coming\s+(?:days|weeks)|soon|shortly|"
                      r"end\s+of\s+(?:the\s+)?(?:month|week|semester)|(?:will|to)\s+be\s+(?:announced|notified|intimated)(?:\s+later)?|"
                      r"as\s+per\s+schedule|in\s+due\s+course)\b", re.I)

DEADLINE_CUE = re.compile(r"(?:\bby\b|\bbefore\b|\buntil\b|\btill\b|\bon or before\b|\blast date\b|\bdeadline\b|\bdue\b|\bno later than\b|\bnot later than\b)[^.;]{0,30}$", re.I)
EVENT_CUE = re.compile(r"(?:commence|start|begin|held|conducted|scheduled|take place|organi[sz]ing|resume|rescheduled)[^.;]{0,30}$", re.I)


def _mk(day, month, year):
    try:
        return dt.date(year, month, day)
    except (ValueError, TypeError):
        return None


def _month(tok):
    return MONTHS[tok.lower()[:3]]


def find_date_spans(text):
    """Return list of dicts {start,end,text,month,day,year,ambiguous,note} (non-overlapping)."""
    cands = []
    for m in RANGE_RE.finditer(text):
        d1, d2, mon, yr = m.groups()
        for d in (d1, d2):
            cands.append((m.start(), m.end(), m.group(0), _month(mon), int(d), int(yr) if yr else None, False, "range"))
    for rx, kind in ((DMY_RE, "dmy"), (MDY_RE, "mdy")):
        for m in rx.finditer(text):
            g = m.groups()
            mon, d, yr = (g[1], g[0], g[2]) if kind == "dmy" else (g[0], g[1], g[2])
            if mon == "may":  # lowercase 'may' is a modal verb, not the month
                continue
            cands.append((m.start(), m.end(), m.group(0), _month(mon), int(d), int(yr) if yr else None, False, kind))
    for m in ISO_RE.finditer(text):
        y, mo, d = map(int, m.groups())
        cands.append((m.start(), m.end(), m.group(0), mo, d, y, False, "iso"))
    for m in NUM_RE.finditer(text):
        a, b, y = m.groups()
        a, b = int(a), int(b)
        y = int(y) + 2000 if len(y) == 2 else int(y)
        amb = False
        if a > 12:
            d, mo = a, b
        elif b > 12:
            mo, d = a, b
        else:
            d, mo, amb = a, b, a != b  # assume DD/MM, flag if it could be read both ways
        cands.append((m.start(), m.end(), m.group(0), mo, d, y, amb, "numeric"))
    # drop overlaps: keep longest / earliest; range entries share one span so keep both dates
    cands.sort(key=lambda c: (c[0], -(c[1] - c[0])))
    out, last_end, last_span = [], -1, None
    for c in cands:
        span = (c[0], c[1])
        if span == last_span or c[0] >= last_end:
            out.append(c)
            last_end, last_span = max(last_end, c[1]), span
    res = []
    for s, e, t, mo, d, y, amb, kind in out:
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            continue
        note = []
        if y is None:
            amb = True
            note.append("year not stated")
        if kind == "numeric" and amb and y:
            note.append("DD/MM vs MM/DD ambiguous (assumed DD/MM)")
        if y is not None and _mk(d, mo, y) is None:
            continue
        res.append({"start": s, "end": e, "text": t.rstrip(". "), "month": mo, "day": d, "year": y,
                    "iso": f"{y:04d}-{mo:02d}-{d:02d}" if y else f"--{mo:02d}-{d:02d}",
                    "ambiguous": amb, "note": "; ".join(note)})
    return res


def mask_entities(text):
    """Replace dates/times/money with placeholder tokens (helps classifier generalise)."""
    spans = sorted({(d["start"], d["end"]) for d in find_date_spans(text)}, reverse=True)
    for s, e in spans:
        text = text[:s] + " datetoken " + text[e:]
    text = TIME_RE.sub(" timetoken ", text)
    text = MONEY_RE.sub(" amounttoken ", text)
    return text


def extract_dates(text):
    dates = []
    for d in find_date_spans(text):
        before = text[max(0, d["start"] - 45):d["start"]]
        if DEADLINE_CUE.search(before):
            role = "deadline"
        elif EVENT_CUE.search(before):
            role = "event date"
        else:
            role = "date"
        dd = {k: d[k] for k in ("text", "iso", "ambiguous", "note")}
        dd["role"] = role
        dates.append(dd)
    return dates


def extract_times(text):
    return [m.group(0) for m in TIME_RE.finditer(text)]


def extract_vague(text):
    return [m.group(0) for m in VAGUE_RE.finditer(text)]


# ---------- actions ----------
ACTION_VERBS = {"submit", "pay", "collect", "report", "register", "attend", "upload", "email", "contact", "apply",
                "bring", "check", "download", "update", "return", "clear", "present", "participate", "send",
                "fill", "visit", "renew", "complete", "ensure", "note", "appear", "deposit", "enroll", "enrol",
                "verify", "provide", "follow", "reach", "confirm", "obtain", "get", "be", "take", "make"}
CUE_RE = re.compile(r"\b(?:must|should|shall|need(?:s)?\s+to|have\s+to|has\s+to|"
                    r"(?:are|is)\s+(?:hereby\s+)?(?:required|requested|advised|directed|instructed|asked|expected|invited|encouraged|informed)\s+to|please)\s+"
                    r"(?:also\s+|kindly\s+|immediately\s+|strictly\s+)?", re.I)
TAIL_RE = re.compile(rf"\s+(?:on or before|on|by|before|until|till|at)\s+(?:the\s+)?(?:\d|{M}\b|next|tomorrow|today|[a-z]*day\b).*$", re.I)
_tok = TreebankWordTokenizer()


def _clean_phrase(p):
    p = re.split(r"[;,.]\s|[;,]$|\.$", p)[0]
    p = TAIL_RE.sub("", p).strip(" ,.;:")
    return p


def extract_actions(text):
    actions = []
    for sent in sent_tokenize(text):
        s = " ".join(sent.split())
        found = False
        for m in CUE_RE.finditer(s):
            phrase = _clean_phrase(s[m.end():])
            words = phrase.split()
            if not words or len(words) > 18:
                continue
            tags = nltk.pos_tag(words[:3])  # POS check: phrase should open with a verb
            if tags[0][1].startswith("VB") or words[0].lower() in ACTION_VERBS:
                actions.append(phrase)
                found = True
        if not found:  # imperative sentence, e.g. "Submit the form by 5 May."
            first = s.split()[0].lower().strip(",:") if s.split() else ""
            if first in ACTION_VERBS and first not in {"be", "get", "take", "make", "note"}:
                phrase = _clean_phrase(s)
                if 1 < len(phrase.split()) <= 18:
                    actions.append(phrase[0].lower() + phrase[1:])
    seen, out = set(), []
    for a in actions:
        if a.lower() not in seen:
            seen.add(a.lower())
            out.append(a)
    return out


# ---------- audience ----------
PROG_RE = re.compile(r"\b(?:all\s+)?(?:BS|BBA|MBA|MS|MSc|BSc|PhD|BCS)\b(?:\s*\(?(?:AI|CS|SE|IT|EE|CE|DS)\)?)?")
SEM_RE = re.compile(r"\b(?:semester\s+\d{1,2}|\d{1,2}(?:st|nd|rd|th)\s+semester)\b", re.I)
BATCH_RE = re.compile(r"\bbatch\s+\d{4}\b|\b(?:fall|spring)\s+\d{4}\s+batch\b", re.I)
SEC_RE = re.compile(r"\bsection\s+[A-Z]\b|\(Section\s+[A-Z]\)")
AUD_NOUNS = {"students", "candidates", "faculty", "members", "staff", "participants", "scholars", "applicants", "teachers"}
_chunker = nltk.RegexpParser(r"AUD: {<DT|PDT>?<DT|JJ.*|CD|NN|NNP|NNPS>*<NNS|NNPS|NN>}")


def extract_audience(text):
    """POS-chunk noun phrases ending in a group noun + regex for program/semester/batch/section.
    Returns list of phrases, most specific first."""
    results = []
    for sent in sent_tokenize(text):
        s = " ".join(sent.split())
        spans = [(m.start(), m.end(), "prog") for m in PROG_RE.finditer(s)]
        spans += [(m.start(), m.end(), "sem") for m in SEM_RE.finditer(s)]
        spans += [(m.start(), m.end(), "batch") for m in BATCH_RE.finditer(s)]
        spans += [(m.start(), m.end(), "sec") for m in SEC_RE.finditer(s)]
        offs = list(_tok.span_tokenize(s))
        toks = [s[a:b] for a, b in offs]
        if toks:
            tree = _chunker.parse(nltk.pos_tag(toks))
            i = 0
            for node in tree:
                if isinstance(node, nltk.Tree):
                    n = len(node.leaves())
                    if node.leaves()[-1][0].lower() in AUD_NOUNS:
                        spans.append((offs[i][0], offs[i + n - 1][1], "group"))
                    i += n
                else:
                    i += 1
        spans.sort()
        merged = []
        for a, b, k in spans:
            if merged and a - merged[-1][1] <= 5:
                merged[-1][1] = max(merged[-1][1], b)
                merged[-1][2].add(k)
            else:
                merged.append([a, b, {k}])
        for a, b, kinds in merged:
            phrase = s[a:b].strip(" ,.;")
            phrase = re.sub(r"^(?:the|these|those)\s+", "", phrase, flags=re.I)
            results.append((len(kinds), -len(results), phrase))
    results.sort(key=lambda r: (-r[0], -r[1]))
    seen, out = set(), []
    for _, _, p in sorted(results, key=lambda r: (-r[0], -r[1])):
        if p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return out


def extract_all(text):
    return {"dates": extract_dates(text), "times": extract_times(text), "vague_time_phrases": extract_vague(text),
            "actions": extract_actions(text), "audience": extract_audience(text)}
