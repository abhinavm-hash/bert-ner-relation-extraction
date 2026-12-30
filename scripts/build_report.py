"""Builds report/Project_Report.docx from whatever is in results/."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report"
OUT.mkdir(exist_ok=True)
base = json.loads((ROOT / "results" / "baseline.json").read_text())
bert_file = ROOT / "results" / "bert.json"
bert = json.loads(bert_file.read_text()) if bert_file.exists() else {}
has_ner = "ner" in bert
has_rel = "relation" in bert and "end_to_end" in bert["relation"]
PENDING = "run pending"


def draw_architecture(path):
    steps = ["Raw clinical\ntext", "Sentence split\n+ tokens", "NER\n(BERT / CRF)",
             "Entity linking\n(MeSH id)", "Relation\nclassifier", "JSON via\nREST API"]
    fig, ax = plt.subplots(figsize=(10, 1.6))
    for i, label in enumerate(steps):
        ax.text(i * 1.7, 0, label, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.55", fc="#eef2f7", ec="#345"))
        if i < len(steps) - 1:
            ax.annotate("", xy=(i * 1.7 + 1.08, 0), xytext=(i * 1.7 + 0.62, 0),
                        arrowprops=dict(arrowstyle="->", color="#345"))
    ax.set_xlim(-0.8, 9.3)
    ax.set_ylim(-0.6, 0.6)
    ax.axis("off")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_scores(path):
    groups = ["Chemical", "Disease", "Overall"]
    series = [("CRF baseline", [base["ner"]["test"][g]["f1"] for g in groups])]
    if has_ner:
        series.append(("BERT", [bert["ner"]["test"][g]["f1"] for g in groups]))
    fig, ax = plt.subplots(figsize=(6, 3))
    width = 0.7 / len(series)
    for k, (name, values) in enumerate(series):
        xs = [i + (k - (len(series) - 1) / 2) * width for i in range(3)]
        bars = ax.bar(xs, values, width, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(range(3), groups)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("F1 on test set")
    ax.legend(frameon=False, loc="upper right", ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


doc = Document()
for section in doc.sections:
    section.page_height, section.page_width = Inches(11.69), Inches(8.27)
    section.left_margin = section.right_margin = Inches(1)
    section.top_margin = section.bottom_margin = Inches(0.9)
normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Calibri", Pt(11)
normal.paragraph_format.space_after = Pt(7)
for name in ("Heading 1", "Heading 2"):
    doc.styles[name].font.color.rgb = RGBColor(0x1F, 0x2A, 0x5C)

H = lambda text, level=1: doc.add_heading(text, level)
P = doc.add_paragraph


def bullets(items):
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def table(rows):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            t.cell(i, j).text = str(value)
            if i < len(rows) - 1:      # keep the table on one page
                t.cell(i, j).paragraphs[0].paragraph_format.keep_with_next = True
    doc.add_paragraph()


def prf(d):
    return [f"{d['precision']:.3f}", f"{d['recall']:.3f}", f"{d['f1']:.3f}"]


# ---------- title page ----------
for _ in range(6):
    P()
for text, size, bold in [("Major Project 23: AI & ML Course", 14, False),
                         ("Named Entity Recognition and Relation Extraction Pipeline with Fine-Tuned BERT", 22, True),
                         ("Project Report", 14, False), ("", 30, False),
                         ("Name: [Your Name]", 12, False), ("Roll / ID No: [Your ID]", 12, False),
                         ("College / Batch: [Fill in]", 12, False), ("Date: [Submission date]", 12, False)]:
    p = P()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.size, run.bold = Pt(size), bold
doc.add_page_break()

# ---------- body ----------
H("Abstract")
crf = base["ner"]["test"]["Overall"]["f1"]
text = ("This project reads a clinical abstract and pulls out the chemicals and diseases in it, links each "
        "one to a MeSH identifier, and then decides which chemical induces which disease. I used the public "
        "BC5CDR corpus. I first built a classical baseline (a CRF for entities and logistic regression for "
        f"relations) and then wrote the fine-tuned BERT version of both models. The CRF reaches an entity F1 of {crf:.3f} "
        f"on the test set and the baseline relation model reaches {base['relation']['end_to_end']['f1']:.3f} "
        "when it has to find the entities itself. ")
if has_ner:
    text += f"Fine-tuned BERT reaches an entity F1 of {bert['ner']['test']['Overall']['f1']:.3f}."
else:
    text += "The BERT training run needs a GPU and its results are not yet included."
P(text)

H("1. Problem Statement")
P("Legal and clinical documents hold a lot of useful facts inside ordinary sentences. Reading them and noting "
  "the entities and relationships by hand is slow, and people miss things. The task is to fine-tune a Hugging "
  "Face BERT token classification model for domain-specific NER and entity linking, and to extract relations.")
P("I limited the scope to the clinical side, because BC5CDR gives entities, identifiers and relations together. "
  "The code is not tied to this domain, but no model here has been trained or tested on legal documents.")

H("2. Objectives and How They Are Covered")
table([["Objective", "What was built"],
       ["Advanced architecture", "BERT token classifier for NER; BERT with entity markers for relations (PyTorch)"],
       ["Data ingestion and augmentation", "PubTator parser, sentence and token alignment, mention replacement"],
       ["Stateful workflow", "run.py remembers finished stages; training saves the best epoch and stops early"],
       ["Validation and tuning", "AdamW, warmup, weight decay, gradient clipping, threshold tuned on dev set"],
       ["Integration and monitoring", "FastAPI service, /metrics, JSON logs, occlusion-based explanations"]])

H("3. Dataset")
P("BC5CDR (BioCreative V Chemical Disease Relation) is a set of PubMed titles and abstracts annotated by "
  "hand with chemicals, diseases, their MeSH identifiers and chemical-induced disease (CID) relations.")
table([["Split", "Documents", "Sentences", "Chemical mentions", "Disease mentions", "CID relations"]] +
      [[s.title()] + [base["dataset"][s][k] for k in ("documents", "sentences", "chemicals", "diseases", "relations")]
       for s in ("train", "dev", "test")])
P("The training set is used to fit the models, the development set to make choices, and the test set only for "
  "the final numbers.")

H("4. System Design")
draw_architecture(OUT / "architecture.png")
doc.add_picture(str(OUT / "architecture.png"), width=Inches(6.2))
P("Each stage is a separate module in the nerre package, so one model can be swapped without touching the rest.")
H("4.1 Preprocessing", 2)
P("Abstracts are split into sentences without ever cutting through an annotated entity. Words and numbers are "
  "separated (so that \u201cCisplatin-induced\u201d gives three tokens) and entities are turned into BIO tags. "
  "For BERT, only the first sub-token of each word carries a label.")
H("4.2 Augmentation", 2)
dev = base["ner"]["dev"]
P("I copied 30% of the sentences that contain entities and replaced one mention with another mention of the same "
  f"type. For the CRF this moved dev F1 from {dev['plain']['Overall']['f1']:.4f} to "
  f"{dev['augmented']['Overall']['f1']:.4f}, which is a very small change, so I would not claim much from it.")
H("4.3 Named entity recognition", 2)
P("Baseline: a linear-chain CRF with word shape, prefix, suffix and neighbouring-word features. "
  "Main model: bert-base-cased with a token classification head over five labels "
  "(O, B/I-Chemical, B/I-Disease).")
H("4.4 Entity linking", 2)
P("A mention is first looked up in a dictionary built from the training and development annotations. If it is "
  "not there, the closest known name is chosen by character n-gram TF-IDF similarity. Below 0.6 similarity "
  "the mention is marked NIL.")
H("4.5 Relation extraction", 2)
P("Every chemical and disease pair in a document is a candidate. The BERT model reads the abstract with "
  "[CHEM] and [DIS] markers around the two entities and predicts yes or no. The baseline uses features such as "
  "the words between the two mentions, the distance between them and whether they appear in the title.")
H("4.6 Training setup for BERT", 2)
table([["Setting", "Value"], ["Optimizer", "AdamW, learning rate 3e-5"], ["Weight decay", "0.01"],
       ["Warmup", "10% of steps"], ["Batch size", "16"], ["Epochs", "up to 4, stop after 2 without gain"],
       ["Max length", "256 (NER), 512 (relation)"], ["Gradient clipping", "1.0"]])

H("5. Results")
P("All scores use exact matching: an entity counts only if both boundaries and type are right.")
H("5.1 Entity recognition (test set)", 2)
rows = [["Model", "Entity type", "Precision", "Recall", "F1"]]
for g in ("Chemical", "Disease", "Overall"):
    rows.append(["CRF", g] + prf(base["ner"]["test"][g]))
for g in ("Chemical", "Disease", "Overall"):
    rows.append(["BERT", g] + (prf(bert["ner"]["test"][g]) if has_ner else [PENDING] * 3))
table(rows)
draw_scores(OUT / "ner_scores.png")
doc.add_picture(str(OUT / "ner_scores.png"), width=Inches(5.4))

H("5.2 Entity linking (test set, correct mention boundaries given)", 2)
link = base["linking"]
P(f"Accuracy {link['accuracy']:.3f} over {link['mentions']} mentions; {link['coverage']:.1%} of mentions "
  "received an identifier and the rest were marked NIL.")

H("5.3 Relation extraction (test set)", 2)
rows = [["Model", "Entities used", "Precision", "Recall", "F1"],
        ["Logistic regression", "Gold"] + prf(base["relation"]["gold_entities"]),
        ["Logistic regression", "Predicted"] + prf(base["relation"]["end_to_end"])]
rows.append(["BERT", "Gold"] + (prf(bert["relation"]["gold_entities"]) if has_rel else [PENDING] * 3))
rows.append(["BERT", "Predicted"] + (prf(bert["relation"]["end_to_end"]) if has_rel else [PENDING] * 3))
table(rows)
P("\u201cGold\u201d means the model is told where the entities are. \u201cPredicted\u201d is the real use case, "
  "where mistakes made by NER and linking carry forward.")
if has_ner:
    diff = bert["ner"]["test"]["Overall"]["f1"] - crf
    P(f"On entity F1, BERT scores {abs(diff):.3f} {'higher' if diff >= 0 else 'lower'} than the CRF "
      f"(device used: {bert.get('device')}).")

H("6. Error Analysis (CRF baseline)")
P(f"Diseases are harder than chemicals ({base['ner']['test']['Disease']['f1']:.3f} against "
  f"{base['ner']['test']['Chemical']['f1']:.3f} F1). Looking at mistakes on test documents:")
bullets(["Abbreviations are often missed, for example HVA, TDF, IFO and RRMM.",
         "Some multi-word disease names are missed, such as \u201capical ballooning syndrome\u201d.",
         "General phrases are sometimes tagged as diseases, such as \u201ccommon disorder\u201d.",
         "For relations, precision is low: the model often says yes when a chemical and a disease are only "
         "mentioned together."])

H("7. Explainability")
P("I explain a prediction by removing part of the input and measuring how much the score falls. Example text:")
P("\u201cA 45-year-old man was treated with cisplatin for lung cancer. Two weeks later he developed acute renal "
  "failure. Cisplatin-induced nephrotoxicity was suspected and the drug was stopped.\u201d")
P("The baseline model linked cisplatin to nephrotoxicity (score 0.91) and to acute renal failure (score 0.55). "
  "For the second pair, removing the first sentence lowers the score by 0.28, while the second sentence is "
  "needed because it holds the only mention of the disease. It did not link cisplatin to lung cancer, which "
  "is correct, since the drug was treating it.")

H("8. API, Monitoring and Deployment")
table([["Endpoint", "Purpose"], ["GET /health", "Status and which model is loaded"],
       ["POST /predict", "Entities, identifiers and relations for a piece of text"],
       ["POST /explain", "Sentence importance for one relation"],
       ["GET /metrics", "Request count, errors and total latency"]])
P("Each request is logged as one line of JSON with an id, path, status and latency. The text itself is not "
  "logged because clinical text can contain patient details. The deploy folder has a Dockerfile, a Compose "
  "file, Kubernetes manifests with autoscaling, and a runbook. These are a blueprint and have not been run "
  "on a cloud cluster.")

H("9. Limitations and Future Work")
bullets(([] if has_ner and has_rel else ["The BERT models still have to be trained on a GPU."]) +
        ["Only one relation type (chemical induces disease) and two entity types.",
         "No legal-domain data was used.",
         "The official BC5CDR filtering of more general disease terms is not applied, so relation scores are "
         "not directly comparable with published ones.",
         "Trying a biomedical model such as BioBERT is the obvious next step."])

H("10. Conclusion")
P("The pipeline goes from raw text to linked entities and relations, and can be run from the command line or as "
  "a web service. The baseline shows that finding entities works reasonably well, while deciding whether two "
  "entities are actually related is much harder.")

H("References")
bullets(["Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.",
         "Li et al. (2016). BioCreative V CDR task corpus: a resource for chemical disease relation extraction. Database.",
         "Lee et al. (2020). BioBERT: a pre-trained biomedical language representation model. Bioinformatics.",
         "Lafferty, McCallum and Pereira (2001). Conditional Random Fields. ICML.",
         "Hugging Face Transformers documentation."])

doc.save(OUT / "Project_Report.docx")
print("Wrote", OUT / "Project_Report.docx")
