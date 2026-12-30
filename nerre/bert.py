"""Fine-tune BERT for token classification (NER) and for relation classification."""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoModelForTokenClassification,
                          AutoTokenizer, get_linear_schedule_with_warmup)

from . import CKPT_DIR, LABELS, RESULT_DIR, data
from .baseline import gold_triples, predict_entities, predict_triples
from .linking import EntityLinker
from .metrics import ner_scores, set_scores

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MARKERS = ["[CHEM]", "[/CHEM]", "[DIS]", "[/DIS]"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit(model, train_items, collate, evaluate, save, args):
    """Shared training loop: AdamW, warmup, clipping, early stopping on dev F1."""
    loader = DataLoader(train_items, batch_size=args.batch, shuffle=True, collate_fn=collate)
    steps = len(loader) * args.epochs
    no_decay = ("bias", "LayerNorm.weight")
    params = list(model.named_parameters())
    optim = torch.optim.AdamW(
        [{"params": [p for n, p in params if not n.endswith(no_decay)], "weight_decay": 0.01},
         {"params": [p for n, p in params if n.endswith(no_decay)], "weight_decay": 0.0}],
        lr=args.lr)
    sched = get_linear_schedule_with_warmup(optim, math.ceil(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    model.to(DEVICE)
    best, bad, history = -1.0, 0, []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            optim.zero_grad()
            total += loss.item()
        f1 = evaluate()
        history.append({"epoch": epoch + 1, "loss": round(total / len(loader), 4), "dev_f1": f1})
        print(history[-1])
        if f1 > best:
            best, bad = f1, 0
            save()
        else:
            bad += 1
            if bad >= 2:
                break
    return history


def save_model(model, tokenizer, path, extra=None):
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    torch.save(model.state_dict(), path / "state_dict.pt")
    if extra:
        (path / "extra.json").write_text(json.dumps(extra))


class BertNer:
    name = "bert"

    def __init__(self, path_or_name, train_mode=False):
        self.tok = AutoTokenizer.from_pretrained(path_or_name)
        kwargs = {}
        if train_mode:
            kwargs = dict(num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
                          label2id={l: i for i, l in enumerate(LABELS)})
        self.model = AutoModelForTokenClassification.from_pretrained(path_or_name, **kwargs)
        self.model.to(DEVICE).eval()

    def encode(self, words):
        return self.tok(words, is_split_into_words=True, truncation=True, max_length=256)

    def collate(self, batch):
        encs, labels = [], []
        for words, tags in batch:
            enc = self.encode(words)
            prev, ids = None, []
            for wid in enc.word_ids():
                # only the first sub-token of a word carries the label
                ids.append(-100 if wid is None or wid == prev else LABELS.index(tags[wid]))
                prev = wid
            encs.append(dict(enc))
            labels.append(ids)
        out = self.tok.pad(encs, return_tensors="pt")
        width = out["input_ids"].shape[1]
        out["labels"] = torch.tensor([l + [-100] * (width - len(l)) for l in labels])
        return out

    @torch.no_grad()
    def predict_probs(self, words):
        result = []
        for start in range(0, len(words), 100):   # long inputs are processed in chunks
            chunk = words[start:start + 100]
            enc = self.tok(chunk, is_split_into_words=True, truncation=True,
                           max_length=512, return_tensors="pt")
            probs = self.model(**enc.to(DEVICE)).logits[0].softmax(-1).cpu().tolist()
            rows = [dict.fromkeys(LABELS, 0.0) | {"O": 1.0} for _ in chunk]
            seen = set()
            for pos, wid in enumerate(enc.word_ids()):
                if wid is not None and wid not in seen:
                    seen.add(wid)
                    rows[wid] = dict(zip(LABELS, probs[pos]))
            result += rows
        return result

    def predict(self, words):
        return [max(p, key=p.get) for p in self.predict_probs(words)]


def mark(doc, chem_mentions, dis_mentions):
    """Wrap the two candidate entities in marker tokens."""
    inserts = []
    for mentions, tag in ((chem_mentions, "CHEM"), (dis_mentions, "DIS")):
        for m in mentions:
            inserts += [(m["start"], 1, f"[{tag}] "), (m["end"], 0, f" [/{tag}]")]
    text = doc["text"]
    for pos, _, token in sorted(inserts, reverse=True):
        text = text[:pos] + token + text[pos:]
    return text


class BertRelation:
    name = "bert"

    def __init__(self, path_or_name, train_mode=False):
        self.tok = AutoTokenizer.from_pretrained(path_or_name)
        kwargs = {"num_labels": 2} if train_mode else {}
        self.model = AutoModelForSequenceClassification.from_pretrained(path_or_name, **kwargs)
        if train_mode:
            self.tok.add_special_tokens({"additional_special_tokens": MARKERS})
            self.model.resize_token_embeddings(len(self.tok))
        extra = None if train_mode else json.loads(open(f"{path_or_name}/extra.json").read())
        self.threshold = extra["threshold"] if extra else 0.5
        self.model.to(DEVICE).eval()

    def collate(self, batch):
        out = self.tok([t for t, _ in batch], truncation=True, max_length=512,
                       padding=True, return_tensors="pt")
        out["labels"] = torch.tensor([y for _, y in batch])
        return out

    @torch.no_grad()
    def probs(self, texts, batch=32):
        self.model.eval()
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(texts[i:i + batch], truncation=True, max_length=512,
                           padding=True, return_tensors="pt").to(DEVICE)
            out += self.model(**enc).logits.softmax(-1)[:, 1].cpu().tolist()
        return out

    def score(self, doc, chem_mentions, dis_mentions):
        return self.probs([mark(doc, chem_mentions, dis_mentions)])[0]


def relation_items(docs):
    return [(mark(d, cm, dm), y) for d in docs for _, _, cm, dm, y in data.relation_candidates(d)]


def train_ner(args, train, dev, test):
    train_s, dev_s, test_s = (data.to_bio(x) for x in (train, dev, test))
    if args.augment:
        train_s = data.augment(train_s)
    ner = BertNer(args.model, train_mode=True)
    path = CKPT_DIR / "ner_bert"

    def evaluate(sents=dev_s):
        ner.model.eval()
        pred = [ner.predict(w) for w, _ in sents]
        return ner_scores([t for _, t in sents], pred)["Overall"]["f1"]

    history = fit(ner.model, train_s, ner.collate, evaluate,
                  lambda: save_model(ner.model, ner.tok, path), args)
    best = BertNer(path)
    pred = [best.predict(w) for w, _ in test_s]
    return {"history": history, "test": ner_scores([t for _, t in test_s], pred)}


def train_relation(args, train, dev, test):
    rel = BertRelation(args.model, train_mode=True)
    path = CKPT_DIR / "relation_bert"
    dev_items = relation_items(dev)
    gold = {i for i, (_, y) in enumerate(dev_items) if y}

    def best_threshold():
        probs = rel.probs([t for t, _ in dev_items])
        scored = [(set_scores(gold, {i for i, p in enumerate(probs) if p >= t / 100})["f1"], t / 100)
                  for t in range(10, 91, 5)]
        return max(scored)

    def evaluate():
        f1, rel.threshold = best_threshold()
        return f1

    history = fit(rel.model, relation_items(train), rel.collate, evaluate,
                  lambda: save_model(rel.model, rel.tok, path, {"threshold": rel.threshold}), args)
    best = BertRelation(path)
    return {"history": history, "threshold": best.threshold,
            "gold_entities": set_scores(gold_triples(test), predict_triples(best, test))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["ner", "relation", "all"], default="all")
    ap.add_argument("--model", default="bert-base-cased")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--limit", type=int, help="use only N documents (quick check)")
    args = ap.parse_args()

    set_seed()
    data.download()
    train, dev, test = (data.load(s)[:args.limit] for s in ("train", "dev", "test"))
    CKPT_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)
    out_file = RESULT_DIR / "bert.json"
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    results.update(model=args.model, device=DEVICE, augment=args.augment)
    start = time.time()

    if args.task in ("ner", "all"):
        results["ner"] = train_ner(args, train, dev, test)
        out_file.write_text(json.dumps(results, indent=2))
    if args.task in ("relation", "all"):
        results["relation"] = train_relation(args, train, dev, test)

    ner_path, rel_path = CKPT_DIR / "ner_bert", CKPT_DIR / "relation_bert"
    if ner_path.exists() and rel_path.exists():
        ner, rel = BertNer(ner_path), BertRelation(rel_path)
        linker = EntityLinker().fit(train + dev)
        predicted = [{**d, "entities": predict_entities(ner, linker, d)} for d in test]
        results["relation"]["end_to_end"] = set_scores(gold_triples(test), predict_triples(rel, predicted))
    results["minutes"] = round((time.time() - start) / 60, 1)
    out_file.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
