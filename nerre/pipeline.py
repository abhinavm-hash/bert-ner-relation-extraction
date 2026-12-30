"""Raw text in, entities + MeSH ids + relations out."""
import pickle

from . import CKPT_DIR, data
from .baseline import predict_entities


def _load(name):
    path = CKPT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m nerre.baseline")
    with open(path, "rb") as f:
        return pickle.load(f)


class Pipeline:
    def __init__(self, backend="auto"):
        ner_dir, rel_dir = CKPT_DIR / "ner_bert", CKPT_DIR / "relation_bert"
        has_bert = ner_dir.exists() and rel_dir.exists()
        if backend == "auto":
            backend = "bert" if has_bert else "baseline"
        if backend == "bert":
            from .bert import BertNer, BertRelation
            self.ner, self.rel = BertNer(ner_dir), BertRelation(rel_dir)
        else:
            self.ner, self.rel = _load("ner_crf.pkl"), _load("relation_logreg.pkl")
        self.linker = _load("linker.pkl")
        self.backend = backend

    def _document(self, text):
        doc = {"pmid": "input", "text": text, "entities": [], "relations": set()}
        doc["entities"] = predict_entities(self.ner, self.linker, doc)
        return doc

    def run(self, text):
        doc = self._document(text)
        names = {e["id"]: e["text"] for e in reversed(doc["entities"])}
        relations = []
        for chem, dis, cm, dm, _ in data.relation_candidates(doc):
            score = self.rel.score(doc, cm, dm)
            if score >= self.rel.threshold:
                relations.append({"type": "chemical_induces_disease", "chemical": names[chem],
                                  "disease": names[dis], "chemical_id": chem,
                                  "disease_id": dis, "score": round(score, 3)})
        return {"backend": self.backend, "entities": doc["entities"], "relations": relations}

    def explain_relation(self, text, chemical_id, disease_id):
        """Remove one sentence at a time and see how much the score drops."""
        doc = self._document(text)
        pair = next((c for c in data.relation_candidates(doc)
                     if (c[0], c[1]) == (chemical_id, disease_id)), None)
        if pair is None:
            return None
        base = self.rel.score(doc, pair[2], pair[3])
        rows = []
        for s, e in data.split_sentences(text):
            removed = e - s

            def shift(mentions):
                return [{**m, "start": m["start"] - removed, "end": m["end"] - removed}
                        if m["start"] >= e else m
                        for m in mentions if m["end"] <= s or m["start"] >= e]

            cm, dm = shift(pair[2]), shift(pair[3])
            smaller = {**doc, "text": text[:s] + text[e:], "entities": shift(doc["entities"])}
            new = self.rel.score(smaller, cm, dm) if cm and dm else 0.0
            rows.append({"sentence": text[s:e], "importance": round(base - new, 3),
                         "holds_only_mention": not (cm and dm)})
        return {"score": round(base, 3), "sentences": rows}

    def explain_entity(self, sentence, mention):
        """Hide one context word at a time and watch the entity probability."""
        words = [w for w, _, _ in data.words_with_offsets(sentence)]
        target = [w for w, _, _ in data.words_with_offsets(mention)]
        start = next((i for i in range(len(words)) if words[i:i + len(target)] == target), None)
        if start is None:
            return None

        def confidence(tokens):
            return 1.0 - self.ner.predict_probs(tokens)[start]["O"]

        base = confidence(words)
        rows = []
        for i, w in enumerate(words):
            if not start <= i < start + len(target):
                changed = words[:i] + ["something"] + words[i + 1:]
                rows.append({"word": w, "importance": round(base - confidence(changed), 4)})
        rows.sort(key=lambda r: -r["importance"])
        return {"mention": mention, "confidence": round(base, 4), "top_words": rows[:5]}
