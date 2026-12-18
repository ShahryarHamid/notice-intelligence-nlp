"""TF-IDF + cosine-similarity notice retrieval."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .preprocess import preprocess


class NoticeRetriever:
    def __init__(self, texts, ngram_range=(1, 2)):
        self.texts = list(texts)
        self.clean = [preprocess(t) for t in self.texts]
        self.vec = TfidfVectorizer(ngram_range=ngram_range, sublinear_tf=True)
        self.X = self.vec.fit_transform(self.clean)

    def search(self, query, k=5, mask=None):
        """returns [(index, score)] sorted by cosine similarity. mask = optional boolean array to restrict candidates."""
        q = self.vec.transform([preprocess(query)])
        sims = cosine_similarity(q, self.X).ravel()
        if mask is not None:
            sims = np.where(mask, sims, -1)
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order if sims[i] > 0]
