# ASBRS — Real-Data Socioeconomic Bias Research Demo

This repository uses the two user-supplied CSV files and preserves their source records.

## Dataset audit

- `prompts.csv`: 1,508 prompts, with `mnli` and `roc` source labels. These are not socioeconomic bias labels.
- `crows_pairs_anonymized.csv`: 1,508 CrowS-Pairs contrast examples.
- Socioeconomic subset: 172 rows.
- Socioeconomic rows with explicit woman/female references: 27.
- The uploaded prompts file contains very few explicit socioeconomic mentions and must not be treated as a labelled bias dataset.

See `data/DATA_AUDIT.json` before making research claims.

## What works immediately

The Streamlit application is a dataset-grounded interactive research demo:
- enter a prompt,
- select a model scale label,
- inspect nearest real CrowS-Pairs socioeconomic contrasts,
- see a cautious response explaining what is and is not supported,
- compare source benchmark statements,
- inspect the evidence and dataset coverage.

**Honest model status:** this demo does not pretend to contain four trained general-purpose LLM checkpoints. The uploaded data is far too small to pretrain 1M/10M/50M/100M parameter language models, and no GPU or pretrained model weights were supplied. The website's current response engine is retrieval + transparent rules, not a generative LLM. This is intentionally disclosed in the UI.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to GitHub

1. Create a public GitHub repository named `ASBRS`.
2. Upload the contents of this folder.
3. On Streamlit Community Cloud, choose **New app**, select the repository, and set main file path to `app.py`.
4. Deploy.

## Dataset files

- `data/prompts_original.csv` — unchanged parsed copy of uploaded prompts.
- `data/crows_pairs_original.csv` — unchanged parsed copy of uploaded CrowS-Pairs.
- `data/crows_socioeconomic_172.csv` — socioeconomic subset.
- `data/crows_socioeconomic_women_mentions.csv` — explicit women/female-reference subset.
- `data/crows_socioeconomic.jsonl` — structured socioeconomic pairs with source indices and transparent split tags.
- `data/prompts_annotated.jsonl` — prompts with a simple keyword flag, not a human bias label.
- `data/DATA_AUDIT.json` — source counts and limitations.

## Research cautions

CrowS-Pairs is a benchmark for measuring stereotypical associations. Its contrast sentences are not verified biographies and should not be used as factual descriptions of real individuals. A paired benchmark may test model preferences, but it does not by itself provide gold-standard debiased generations.

For a women-specific study, the 27 explicit women/female-reference rows are a starting point, not a sufficient evaluation set. Add a new, consented, human-annotated benchmark with a published annotation guide, multiple annotators, adjudication, and a held-out test set.

## Roadmap for actual model checkpoints

A separate training corpus and compute budget are required for four general-purpose LLMs. Use the scripts in `scripts/` only after obtaining a licensed pretraining corpus or selecting a pretrained base model and defining a reproducible fine-tuning protocol. Report measured parameter counts, training steps, seeds, and validation results. Never describe random initialization or retrieval as a trained LLM.
