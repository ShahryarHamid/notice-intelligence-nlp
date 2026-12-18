"""Text preprocessing: tokenization, normalisation, stopwords, stemming/lemmatisation.
Raw text is never modified on disk; cleaned text is a separate column."""
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from .extract import mask_entities

_STOP = set(stopwords.words("english")) - {"no", "not"}
_stem, _lem = PorterStemmer(), WordNetLemmatizer()


def sentences(text):
    return sent_tokenize(text)


def tokenize(text, mask=True):
    """case-normalise, mask dates/times/money, strip punctuation, word-tokenize."""
    if mask:
        text = mask_entities(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [t for t in word_tokenize(text) if len(t) > 1 and not t.isdigit()]


def preprocess(text, mode="stem", mask=True, remove_stop=True):
    """mode: 'stem' | 'lemma' | 'none'. Returns a space-joined string for the vectorizers."""
    toks = tokenize(text, mask)
    if remove_stop:
        toks = [t for t in toks if t not in _STOP]
    if mode == "stem":
        toks = [_stem.stem(t) for t in toks]
    elif mode == "lemma":
        toks = [_lem.lemmatize(t) for t in toks]
    return " ".join(toks)
