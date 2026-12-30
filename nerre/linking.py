"""Link a mention to a MeSH identifier."""
import pickle
from collections import Counter, defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer


class EntityLinker:
    """Dictionary lookup first, then closest name by character n-grams."""

    def __init__(self, threshold=0.6):
        self.threshold = threshold

    def fit(self, docs):
        seen = defaultdict(Counter)
        for doc in docs:
            for e in doc["entities"]:
                if e["id"] != "-1":
                    seen[(e["type"], e["text"].lower())][e["id"].split("|")[0]] += 1
        self.table = {key: c.most_common(1)[0][0] for key, c in seen.items()}
        self.index = {}
        for kind in ("Chemical", "Disease"):
            names = [n for k, n in self.table if k == kind]
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            self.index[kind] = (names, vec, vec.fit_transform(names))
        return self

    def link(self, mention, kind):
        name = mention.lower()
        if (kind, name) in self.table:
            return self.table[(kind, name)], 1.0
        names, vec, matrix = self.index[kind]
        sims = (matrix @ vec.transform([name]).T).toarray().ravel()
        best = int(sims.argmax())
        if sims[best] < self.threshold:
            return "NIL", float(sims[best])
        return self.table[(kind, names[best])], float(sims[best])

    def evaluate(self, docs):
        total = correct = linked = 0
        for doc in docs:
            for e in doc["entities"]:
                if e["id"] == "-1":
                    continue
                pred, _ = self.link(e["text"], e["type"])
                total += 1
                linked += pred != "NIL"
                correct += pred in e["id"].split("|")
        return {"accuracy": round(correct / total, 4), "coverage": round(linked / total, 4),
                "mentions": total}

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)
