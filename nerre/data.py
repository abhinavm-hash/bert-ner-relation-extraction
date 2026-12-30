"""Download and prepare the BC5CDR corpus (PubTator format)."""
import io
import random
import re
import urllib.request
import zipfile
from collections import defaultdict

from . import DATA_DIR

URL = "https://raw.githubusercontent.com/JHnlp/BioCreative-V-CDR-Corpus/master/CDR_Data.zip"
FILES = {"train": "CDR_TrainingSet", "dev": "CDR_DevelopmentSet", "test": "CDR_TestSet"}
WORD_RE = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")


def download():
    DATA_DIR.mkdir(exist_ok=True)
    if all((DATA_DIR / f"{s}.txt").exists() for s in FILES):
        return
    print("Downloading BC5CDR ...")
    raw = urllib.request.urlopen(URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for split, stem in FILES.items():
            name = next(n for n in z.namelist()
                        if n.endswith(f"{stem}.PubTator.txt") and "__MACOSX" not in n)
            (DATA_DIR / f"{split}.txt").write_bytes(z.read(name))


def load(split):
    """Return a list of documents with their entities and chemical-disease relations."""
    blocks = (DATA_DIR / f"{split}.txt").read_text(encoding="utf-8").strip().split("\n\n")
    docs = []
    for block in blocks:
        title, abstract, entities, relations = "", "", [], set()
        pmid = ""
        for line in block.split("\n"):
            if "|t|" in line:
                pmid, title = line.split("|t|", 1)
            elif "|a|" in line:
                abstract = line.split("|a|", 1)[1]
            else:
                parts = line.split("\t")
                if len(parts) >= 4 and parts[1] == "CID":
                    relations.add((parts[2], parts[3]))
                elif len(parts) >= 6:
                    entities.append({"start": int(parts[1]), "end": int(parts[2]),
                                     "text": parts[3], "type": parts[4], "id": parts[5]})
        entities.sort(key=lambda e: e["start"])
        docs.append({"pmid": pmid, "text": f"{title} {abstract}",
                     "entities": entities, "relations": relations})
    return docs


def split_sentences(text, entities=()):
    """Return (start, end) offsets. Never cuts through an annotated entity."""
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.?!])\s+(?=[A-Z(])", text):
        if any(e["start"] < m.start() < e["end"] for e in entities):
            continue
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def words_with_offsets(text, base=0):
    return [(m.group(), base + m.start(), base + m.end()) for m in WORD_RE.finditer(text)]


def to_bio(docs):
    """Turn documents into sentences of (words, tags)."""
    sentences = []
    for doc in docs:
        for s, e in split_sentences(doc["text"], doc["entities"]):
            words = words_with_offsets(doc["text"][s:e], s)
            tags = ["O"] * len(words)
            for ent in doc["entities"]:
                inside = [i for i, (_, a, b) in enumerate(words)
                          if a < ent["end"] and b > ent["start"]]
                if inside and all(tags[i] == "O" for i in inside):
                    tags[inside[0]] = "B-" + ent["type"]
                    for i in inside[1:]:
                        tags[i] = "I-" + ent["type"]
            if words:
                sentences.append(([w for w, _, _ in words], tags))
    return sentences


def spans_from_tags(tags):
    """BIO tags -> set of (first_word, last_word + 1, type)."""
    spans, start, kind = [], None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        if start is not None and tag != "I-" + kind:
            spans.append((start, i, kind))
            start = None
        if tag != "O" and start is None:
            start, kind = i, tag[2:]
    return set(spans)


def augment(sentences, ratio=0.3, seed=13):
    """Mention replacement: swap an entity for another one of the same type."""
    rng = random.Random(seed)
    pool = defaultdict(list)
    for words, tags in sentences:
        for a, b, kind in sorted(spans_from_tags(tags)):
            pool[kind].append(words[a:b])
    with_entities = [s for s in sentences if any(t != "O" for t in s[1])]
    extra = []
    for words, tags in rng.sample(with_entities, int(len(with_entities) * ratio)):
        a, b, kind = rng.choice(sorted(spans_from_tags(tags)))
        new = rng.choice(pool[kind])
        new_tags = ["B-" + kind] + ["I-" + kind] * (len(new) - 1)
        extra.append((words[:a] + new + words[b:], tags[:a] + new_tags + tags[b:]))
    return sentences + extra


def relation_candidates(doc):
    """Every (chemical id, disease id) pair in a document, with its mentions."""
    groups = {"Chemical": defaultdict(list), "Disease": defaultdict(list)}
    for ent in doc["entities"]:
        for ident in ent["id"].split("|"):
            if ident and ident not in ("-1", "NIL"):
                groups[ent["type"]][ident].append(ent)
    for chem, chem_mentions in groups["Chemical"].items():
        for dis, dis_mentions in groups["Disease"].items():
            label = int((chem, dis) in doc.get("relations", set()))
            yield chem, dis, chem_mentions, dis_mentions, label
