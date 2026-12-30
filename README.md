# Clinical NER and Relation Extraction with BERT

Major Project 23, AI & ML course.

Finds chemicals and diseases in clinical text, links them to MeSH ids and detects
chemical-induced-disease relations. Data: BC5CDR.

## Quick start
    pip install -r requirements.txt
    python run.py                 # download data, train baselines, build report
    uvicorn nerre.api:app         # open http://localhost:8000/docs
    pytest -q

If a saved `.pkl` model will not load on your machine (different library version), run
`python -m nerre.baseline` to train it again (about a minute).

## Fine-tuning BERT
Needs a GPU. Easiest way: open `notebooks/train_bert_colab.ipynb` in Google Colab.
On your own GPU machine: `python run.py --bert`.

After BERT training the pipeline uses the BERT models automatically and the report
is rebuilt with their scores.

`run.py` rebuilds `report/Project_Report.docx` every time, so type your name into the
report only after the last run (or edit `scripts/build_report.py`).

## Layout
    nerre/          data, metrics, linking, baseline, bert, pipeline, api
    scripts/        report builder
    notebooks/      Colab training notebook
    checkpoints/    trained models
    results/        scores as JSON
    deploy/         Dockerfile, compose, Kubernetes, runbook
    report/         project report
    tests/          unit and API tests

## Current test-set results (baseline)
| Task | F1 |
|---|---|
| Entity recognition (CRF) | 0.791 |
| Relation extraction, gold entities | 0.504 |
| Relation extraction, end to end | 0.384 |

BERT scores are written to `results/bert.json` once you train it.
