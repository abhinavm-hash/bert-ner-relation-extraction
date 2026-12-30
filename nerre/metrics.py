"""Exact-match precision, recall and F1."""
from .data import spans_from_tags


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def ner_scores(gold, pred):
    counts = {k: [0, 0, 0] for k in ("Chemical", "Disease", "Overall")}
    for g_tags, p_tags in zip(gold, pred):
        g, p = spans_from_tags(g_tags), spans_from_tags(p_tags)
        for i, group in enumerate((g & p, p - g, g - p)):
            for _, _, kind in group:
                counts[kind][i] += 1
                counts["Overall"][i] += 1
    return {k: prf(*v) for k, v in counts.items()}


def set_scores(gold, pred):
    return prf(len(gold & pred), len(pred - gold), len(gold - pred))
