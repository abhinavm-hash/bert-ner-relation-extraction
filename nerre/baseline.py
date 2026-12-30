"""Classical models used as a comparison for BERT: CRF (NER) and logistic regression (RE)."""
import json
import pickle
import re
import time

import sklearn_crfsuite
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from . import CKPT_DIR, RESULT_DIR, data
from .linking import EntityLinker
from .metrics import ner_scores, set_scores


def shape(word):
    return re.sub(r"\d", "d", re.sub(r"[a-z]", "x", re.sub(r"[A-Z]", "X", word)))[:8]


def word_features(words, i):
    w = words[i]
    feats = {"w": w.lower(), "shape": shape(w), "pre3": w[:3].lower(),
             "suf2": w[-2:].lower(), "suf3": w[-3:].lower(), "suf4": w[-4:].lower(),
             "upper": w.isupper(), "title": w.istitle(), "digit": w.isdigit()}
    for off in (-2, -1, 1, 2):
        j = i + off
        if 0 <= j < len(words):
            feats[f"{off}:w"] = words[j].lower()
            feats[f"{off}:shape"] = shape(words[j])
        else:
            feats[f"{off}:edge"] = True
    return feats


class CrfNer:
    name = "crf"

    def fit(self, sentences):
        x = [[word_features(w, i) for i in range(len(w))] for w, _ in sentences]
        y = [t for _, t in sentences]
        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1,
                                        max_iterations=120, all_possible_transitions=True)
        self.crf.fit(x, y)
        return self

    def predict_probs(self, words):
        """One {tag: probability} dict per word."""
        return self.crf.predict_marginals_single([word_features(words, i) for i in range(len(words))])

    def predict(self, words):
        return self.crf.predict_single([word_features(words, i) for i in range(len(words))])


def relation_features(doc, chem_mentions, dis_mentions):
    text = doc["text"]
    sentences = data.split_sentences(text, doc["entities"])

    def sent_of(ent):
        return next((i for i, (s, e) in enumerate(sentences) if s <= ent["start"] < e), 0)

    c, d = min(((c, d) for c in chem_mentions for d in dis_mentions),
               key=lambda p: abs(p[0]["start"] - p[1]["start"]))
    gap = abs(sent_of(c) - sent_of(d))
    left, right = sorted((c, d), key=lambda e: e["start"])
    title_end = sentences[0][1]
    feats = {
        "same_sentence": gap == 0,
        "sentence_gap": min(gap, 5),
        "distance": min(abs(c["start"] - d["start"]) / 500, 3),
        "chem_first": c["start"] < d["start"],
        "chem_count": min(len(chem_mentions), 6) / 6,
        "dis_count": min(len(dis_mentions), 6) / 6,
        "chem_in_title": any(m["start"] < title_end for m in chem_mentions),
        "dis_in_title": any(m["start"] < title_end for m in dis_mentions),
    }
    if gap == 0:
        for w in re.findall(r"[a-z]+", text[left["end"]:right["start"]].lower())[:30]:
            feats["between=" + w] = 1
        for w in re.findall(r"[a-z]+", text[max(0, left["start"] - 60):left["start"]].lower())[-5:]:
            feats["before=" + w] = 1
    return feats


class LogRegRelation:
    name = "logreg"

    def fit(self, train, dev):
        x, y = self._matrix(train)
        self.model = make_pipeline(DictVectorizer(),
                                   LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced"))
        self.model.fit(x, y)
        # pick the decision threshold on the dev set
        dx, dy = self._matrix(dev)
        probs = self.model.predict_proba(dx)[:, 1]
        gold = {i for i, v in enumerate(dy) if v}
        self.threshold = max((t / 100 for t in range(20, 90, 2)),
                             key=lambda t: set_scores(gold, {i for i, p in enumerate(probs) if p >= t})["f1"])
        return self

    def _matrix(self, docs):
        x, y = [], []
        for doc in docs:
            for _, _, cm, dm, label in data.relation_candidates(doc):
                x.append(relation_features(doc, cm, dm))
                y.append(label)
        return x, y

    def score(self, doc, chem_mentions, dis_mentions):
        feats = relation_features(doc, chem_mentions, dis_mentions)
        return float(self.model.predict_proba([feats])[0, 1])


def gold_triples(docs):
    return {(d["pmid"], c, x) for d in docs for c, x in d["relations"]}


def predict_triples(model, docs):
    out = set()
    for doc in docs:
        for chem, dis, cm, dm, _ in data.relation_candidates(doc):
            if model.score(doc, cm, dm) >= model.threshold:
                out.add((doc["pmid"], chem, dis))
    return out


def predict_entities(ner, linker, doc):
    """Run NER and linking on raw text and return entities with character offsets."""
    entities = []
    for s, e in data.split_sentences(doc["text"]):
        words = data.words_with_offsets(doc["text"][s:e], s)
        if not words:
            continue
        tags = ner.predict([w for w, _, _ in words])
        for a, b, kind in sorted(data.spans_from_tags(tags)):
            start, end = words[a][1], words[b - 1][2]
            mention = doc["text"][start:end]
            ident, _ = linker.link(mention, kind)
            entities.append({"start": start, "end": end, "text": mention, "type": kind, "id": ident})
    return entities


def main():
    started = time.time()
    data.download()
    train, dev, test = (data.load(s) for s in ("train", "dev", "test"))
    CKPT_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)

    train_s, dev_s, test_s = data.to_bio(train), data.to_bio(dev), data.to_bio(test)
    stats = {}
    for name, docs, sents in (("train", train, train_s), ("dev", dev, dev_s), ("test", test, test_s)):
        stats[name] = {"documents": len(docs), "sentences": len(sents),
                       "chemicals": sum(e["type"] == "Chemical" for d in docs for e in d["entities"]),
                       "diseases": sum(e["type"] == "Disease" for d in docs for e in d["entities"]),
                       "relations": sum(len(d["relations"]) for d in docs)}

    # Ablation: does mention replacement help the CRF?
    results = {"dataset": stats, "ner": {}, "relation": {}}
    for label, sents in (("plain", train_s), ("augmented", data.augment(train_s))):
        print(f"Training CRF ({label}) on {len(sents)} sentences ...")
        model = CrfNer().fit(sents)
        dev_f1 = ner_scores([t for _, t in dev_s], [model.predict(w) for w, _ in dev_s])
        results["ner"][label] = {"dev": dev_f1, "model": model}
    best = max(("plain", "augmented"), key=lambda k: results["ner"][k]["dev"]["Overall"]["f1"])
    ner = results["ner"][best]["model"]
    pred = [ner.predict(w) for w, _ in test_s]
    results["ner"] = {"chosen": best,
                      "dev": {k: v["dev"] for k, v in results["ner"].items()},
                      "test": ner_scores([t for _, t in test_s], pred)}

    print("Fitting entity linker ...")
    linker = EntityLinker().fit(train + dev)
    results["linking"] = linker.evaluate(test)

    print("Training relation classifier ...")
    rel = LogRegRelation().fit(train, dev)
    gold = gold_triples(test)
    results["relation"]["gold_entities"] = set_scores(gold, predict_triples(rel, test))
    predicted_docs = [{**d, "entities": predict_entities(ner, linker, d)} for d in test]
    results["relation"]["end_to_end"] = set_scores(gold, predict_triples(rel, predicted_docs))
    results["relation"]["threshold"] = rel.threshold

    with open(CKPT_DIR / "ner_crf.pkl", "wb") as f:
        pickle.dump(ner, f)
    with open(CKPT_DIR / "relation_logreg.pkl", "wb") as f:
        pickle.dump(rel, f)
    linker.save(CKPT_DIR / "linker.pkl")
    results["train_seconds"] = round(time.time() - started)
    (RESULT_DIR / "baseline.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    # import through the package so pickled classes are not tied to __main__
    from nerre.baseline import main as run
    run()
