# Evaluating the Impact of API Documentation Retrieval on Small Language Models Under Incomplete User Instructions

Code and data for my M599 Master's dissertation (Gisma University of Applied Sciences, December 2026).

## What this project studies

When a user asks a small language model to call an API but leaves out a required value
("book a hotel *sometime in September*"), does the model ask a clarifying question, or does it
invent the missing value and call the API anyway? And does giving the model API documentation
through retrieval (RAG) change that behaviour?

**Design:** 4 local models × 3 documentation conditions × 278 test instructions = 3,336 runs.

- **Models** (run locally with [Ollama](https://ollama.com)): qwen2.5:3b, llama3.2:3b, gemma3:4b, qwen2.5:7b
- **Documentation conditions:** `no_rag` (API names only), `rag` (top-3 documents from embedding
  retrieval), `oracle` (the correct document; upper bound)
- **Instruction types:** complete (model should call), missing (one required value absent, should ask),
  ambiguous (one value replaced by a vague phrase, should ask)
- **Datasets:** A (derived from API-Bank, 8 test APIs, 66 instructions) and
  B (generated with ChatGPT, which was approved by Supervisor, reviewed and verified manually, 24 APIs, 212 instructions)

## Repository layout

```
api_docs/all_apis.json          API documentation extracted from API-Bank
data/build_dataset.py           builds Dataset A from an API-Bank checkout
data/synthetic_data.py          prompts for + validation of Dataset B (ChatGPT-generated)
data/test_set_draft.json        Dataset A (instructions + ground truth)
data/test_set_synthetic.json    Dataset B (instructions + ground truth)
data/*_review_checked.*         manual review sheets for both datasets
data/excluded_tasks.json        8 ambiguous tasks removed after review
data/retrieval.py               embedding retrieval (sentence-transformers + FAISS), Recall@k
data/run_experiment.py          runs all models x conditions against Ollama, scores every call
data/analysis.py                statistical analysis: tables with 95% cluster-bootstrap intervals
data/figures.py                 charts (called by analysis.py)
synthetic/                      generation prompts, raw ChatGPT output, generation record
results/exp_prompt-v3_results.csv   full results (one row per call)
results/exp_prompt-v3_raw_log.jsonl raw model outputs
results/analysis/               final tables (CSV), report and figures
```

## Reproducing the results

Requires Python 3.12, [Ollama](https://ollama.com) with the four models pulled, and ~8 GB RAM
for the 7B model.

```bash
pip install sentence-transformers faiss-cpu pandas matplotlib

# 1. retrieval quality (downloads the all-MiniLM-L6-v2 embedding model on first run)
python data/retrieval.py

# 2. experiments (resumable; ~1.5-2.5 h per model)
python data/run_experiment.py --models qwen2.5:3b,llama3.2:3b,gemma3:4b,qwen2.5:7b

# 3. quick result tables
python data/run_experiment.py --report

# 4. full statistical analysis -> results/analysis/
python data/analysis.py
```

Reproducibility: prompt frozen at v3, temperature 0, seed 42 (dataset construction and
bootstrap), fixed model digests logged per call in the results CSV.

To rebuild Dataset A from scratch, clone [API-Bank](https://github.com/AlibabaResearch/DAMO-ConvAI)
and run `python data/build_dataset.py <path-to-api-bank>`.

## Data provenance and licences

- Dataset A is derived from **API-Bank** (Li et al., 2023, EMNLP), released in the
  AlibabaResearch/DAMO-ConvAI repository; the `api-bank` directory carries the Apache License 2.0.
  No personal data; no human participants.
- Dataset B was generated with **ChatGPT** (free web version) and validated by script
  (`data/synthetic_data.py validate`) plus manual review; the full generation record is in
  `synthetic/generation_record.txt`.

