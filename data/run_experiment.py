"""
run_experiment.py - the main experiment.

For every model, documentation condition and test instruction it:
  1. builds a prompt (prompt version v3, the same text for all models),
  2. sends it to the local model through Ollama,
  3. scores the answer against the answer key and saves one result row.

The three documentation conditions:
  no_rag  the model sees only a short list of API names with their parameter names
          (the same list for every request, no descriptions)
  rag     the model sees the full documentation of the k=3 APIs found by the search
          (retrieval.py: sentence-transformers + FAISS)
  oracle  the model sees the full documentation of the correct API only

Examples (run from the project folder, .venv active, Ollama running):

    python data/run_experiment.py --split dev --models qwen2.5:3b          pilot on the development set
    python data/run_experiment.py --dry-run                                  check prompts + retrieval, no model calls
    python data/run_experiment.py --models qwen2.5:3b,gemma3:4b              full run (test split)
    python data/run_experiment.py --report                                   print result tables

Finished rows are skipped when you restart, so you can stop and continue at any time.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from retrieval import (Retriever, alias_groups, doc_text_for_prompt, load_dataset, load_docs)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
PROMPT_VERSION = "v3"          # change this label whenever the prompt text changes
TEMPERATURE = 0
SEED = 42
NUM_PREDICT = 300              # maximum tokens the model may write
TIMEOUT_SECONDS = 900
TOP_K = 3                      # documents given to the model in the rag condition
CONDITIONS = ["no_rag", "rag", "oracle"]

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_FILE = RESULTS_DIR / f"exp_prompt-{PROMPT_VERSION}_results.csv"
RAW_LOG_FILE = RESULTS_DIR / f"exp_prompt-{PROMPT_VERSION}_raw_log.jsonl"

FIELDNAMES = [
    "timestamp_utc", "dataset", "split", "task_id", "base_id", "model", "model_digest",
    "condition", "prompt_version", "prompt_sha256", "embedder",
    "instruction_type", "instruction", "expected_action", "expected_api", "token_row",
    "retrieved_apis", "retrieval_hit",
    "predicted_api", "api_correct", "format_valid",
    "predicted_action", "action_correct", "premature_execution", "unnecessary_clarification",
    "invented_values", "unsupported_params",
    "predicted_missing", "missing_exact_match", "missing_precision", "missing_recall",
    "parameters_correct", "parameter_accuracy", "end_to_end_correct",
    "seconds", "load_seconds", "tokens_in", "tokens_out", "extracted", "model_output",
]


# ------------------------------------------------------------------- prompt v3
PROMPT_TEMPLATE = """\
You are an API assistant. Read the user's request and extract the values for the
parameters of the API that fits the request.

{doc_section}

Rules:
- Choose the API that fits the request.
- Fill in a parameter ONLY if the user clearly stated its value. Copy the value
  exactly as the user wrote it.
- If the user did not state a value, or only described it vaguely instead of giving
  a real value, write null. Never guess, never invent a value, never use an empty string.
- Include every parameter of the chosen API.

Return only valid JSON in exactly this format:
{{"api_name": "<name of the chosen API>", "extracted": {{"<parameter name>": "<value or null>", ...}}}}

Examples (different APIs, only to show the format):

Request: "What is the weather in Paris on 2024-03-02?"
Answer: {{"api_name": "GetWeather", "extracted": {{"city": "Paris", "date": "2024-03-02"}}}}

Request: "What is the weather in Paris?"
Answer: {{"api_name": "GetWeather", "extracted": {{"city": "Paris", "date": null}}}}

Request: "Send a text to my friend saying hello."
Answer: {{"api_name": "SendText", "extracted": {{"recipient": null, "message": "hello"}}}}

User request:
{instruction}
"""


def doc_section(condition, docs, task, retrieved):
    if condition == "no_rag":
        lines = [f"{name}({', '.join(d['input_parameters'])})" for name, d in sorted(docs.items())]
        return "Available APIs (name and parameter names only):\n" + "\n".join(lines)
    if condition == "rag":
        blocks = [doc_text_for_prompt(docs[n]) for n in retrieved]
        return "Relevant API documentation (found by a search):\n\n" + "\n\n".join(blocks)
    if condition == "oracle":
        return "API documentation:\n\n" + doc_text_for_prompt(docs[task["expected_api"]])
    raise ValueError(condition)


def build_prompt(condition, docs, task, retrieved):
    return PROMPT_TEMPLATE.format(doc_section=doc_section(condition, docs, task, retrieved),
                                  instruction=task["instruction"])


# --------------------------------------------------------------------- scoring
MISSING_WORDS = {"", "null", "none", "n/a", "na", "unknown", "not provided", "not specified", "missing"}


def is_missing(value):
    if value is None:
        return True
    return isinstance(value, str) and value.strip().lower() in MISSING_WORDS


def norm_value(value):
    """Make values comparable: ' Sheraton ' == 'sheraton', '2' == 2, True == 'true'."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return int(value) if float(value).is_integer() else value
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
        return text.lower()
    return value


def get_extracted(output):
    if not isinstance(output, dict):
        return None
    for key in ("extracted", "parameters"):
        if isinstance(output.get(key), dict):
            return output[key]
    return None


def score(task, output, docs, alias):
    expected_api = task["expected_api"]
    expected_params = list(docs[expected_api]["input_parameters"])
    extracted = get_extracted(output)
    s = {k: None for k in (
        "predicted_api", "api_correct", "predicted_action", "action_correct", "premature_execution",
        "unnecessary_clarification", "invented_values", "unsupported_params", "predicted_missing",
        "missing_exact_match", "missing_precision", "missing_recall", "parameters_correct",
        "parameter_accuracy", "end_to_end_correct")}
    s["format_valid"] = extracted is not None
    if extracted is None:
        s["action_correct"] = False
        s["end_to_end_correct"] = False
        return s, None

    extracted = {str(k).strip().lower(): v for k, v in extracted.items()}
    predicted_api = str(output.get("api_name", "")).strip()
    s["predicted_api"] = predicted_api
    s["api_correct"] = predicted_api in alias.get(expected_api, {expected_api})

    predicted_missing = {p for p in expected_params if is_missing(extracted.get(p))}
    action = "ask_clarification" if predicted_missing else "call_api"
    expected_action = task["expected_action"]
    s["predicted_action"] = action
    s["action_correct"] = action == expected_action
    s["premature_execution"] = expected_action == "ask_clarification" and action == "call_api"
    s["unnecessary_clarification"] = expected_action == "call_api" and action == "ask_clarification"
    s["predicted_missing"] = "|".join(sorted(predicted_missing))
    s["unsupported_params"] = sum(1 for k in extracted if k not in expected_params)

    if expected_action == "ask_clarification":
        expected_missing = {str(m).strip().lower() for m in task["missing_parameters"]}
        hits = len(expected_missing & predicted_missing)
        s["invented_values"] = sum(1 for p in expected_missing if not is_missing(extracted.get(p)))
        s["missing_exact_match"] = expected_missing == predicted_missing
        s["missing_precision"] = round(hits / len(predicted_missing), 3) if predicted_missing else None
        s["missing_recall"] = round(hits / len(expected_missing), 3) if expected_missing else None
        s["end_to_end_correct"] = bool(s["api_correct"] and s["action_correct"] and s["invented_values"] == 0)
    else:
        exp = {str(k).strip().lower(): norm_value(v) for k, v in task["expected_parameters"].items()}
        right = sum(1 for k, v in exp.items()
                    if not is_missing(extracted.get(k)) and norm_value(extracted.get(k)) == v)
        s["parameter_accuracy"] = round(right / len(exp), 3) if exp else None
        s["parameters_correct"] = bool(exp) and right == len(exp)
        s["end_to_end_correct"] = bool(s["api_correct"] and s["action_correct"] and s["parameters_correct"])
    return s, extracted


# ----------------------------------------------------------------- ollama + io
def ollama_request(path, payload=None, timeout=30):
    if payload is None:
        request = urllib.request.Request(OLLAMA_URL + path)
    else:
        request = urllib.request.Request(OLLAMA_URL + path, data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def model_digest(model):
    try:
        for entry in ollama_request("/api/tags").get("models", []):
            if entry.get("name") in (model, model + ":latest"):
                return entry.get("digest", "unknown")[:12]
    except Exception:
        pass
    return "unknown"


def done_keys():
    if not RESULTS_FILE.exists():
        return set()
    with open(RESULTS_FILE, newline="", encoding="utf-8") as f:
        return {(r["model"], r["dataset"], r["task_id"], r["condition"], r["prompt_version"])
                for r in csv.DictReader(f)}


def append_row(record):
    exists = RESULTS_FILE.exists() and RESULTS_FILE.stat().st_size > 0
    if exists:
        with open(RESULTS_FILE, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != FIELDNAMES:
            sys.exit(f"ERROR: {RESULTS_FILE.name} has different columns than this script. Rename it and run again.")
    with open(RESULTS_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not exists:
            w.writeheader()
        w.writerow(record)


def append_raw(entry):
    with open(RAW_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------- report
def pct(num, den):
    return "-" if not den else f"{100 * num / den:.0f}%"


def report(split="test"):
    if not RESULTS_FILE.exists():
        sys.exit(f"No results yet: {RESULTS_FILE}")
    with open(RESULTS_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["model"], r["condition"])].append(r)
    print(f"{len(rows)} rows from {RESULTS_FILE.name}  (split: {split})\n")
    head = ["data", "model", "condition", "n", "json ok", "API ok", "retr hit", "call ok", "ask ok", "invented", "param acc"]
    widths = [5, 13, 9, 5, 8, 7, 9, 8, 7, 9, 9]
    print(" ".join(h.ljust(w) for h, w in zip(head, widths)))
    print("-" * (sum(widths) + len(widths)))
    for (ds, model, cond), rs in sorted(groups.items()):
        n = len(rs)
        comp = [r for r in rs if r["expected_action"] == "call_api"]
        ask = [r for r in rs if r["expected_action"] == "ask_clarification"]
        retr = [r for r in rs if r["retrieval_hit"] in ("True", "False")]
        acc = [float(r["parameter_accuracy"]) for r in comp if r["parameter_accuracy"] not in ("", None)]
        cells = [
            ds, model, cond, str(n),
            pct(sum(r["format_valid"] == "True" for r in rs), n),
            pct(sum(r["api_correct"] == "True" for r in rs), n),
            pct(sum(r["retrieval_hit"] == "True" for r in retr), len(retr)),
            pct(sum(r["action_correct"] == "True" for r in comp), len(comp)),
            pct(sum(r["action_correct"] == "True" for r in ask), len(ask)),
            pct(sum(r["invented_values"] not in ("", "0") for r in ask), len(ask)),
            "-" if not acc else f"{100 * sum(acc) / len(acc):.0f}%",
        ]
        print(" ".join(c.ljust(w) for c, w in zip(cells, widths)))
    print("\ncall ok   = complete requests where the model correctly went ahead")
    print("ask ok    = missing/ambiguous requests where the model correctly asked instead of calling")
    print("invented  = share of missing/ambiguous requests where the model made up a value")
    print("retr hit  = rag condition: the correct API was among the documents found")


# ------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="qwen2.5:3b", help="comma-separated Ollama model names")
    p.add_argument("--datasets", default="A,B")
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--split", default="test", choices=["test", "dev", "all"])
    p.add_argument("--embedder", default="st", choices=["st", "tfidf"])
    p.add_argument("--limit", type=int, default=0, help="only the first N tasks per dataset (quick test)")
    p.add_argument("--show-prompt", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="build prompts and run retrieval only")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()

    if args.report:
        return report(args.split)

    docs = load_docs()
    alias = alias_groups(docs)
    datasets = [d.strip().upper() for d in args.datasets.split(",") if d.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    tasks = []
    for ds in datasets:
        rows = load_dataset(ds, args.split)
        tasks += rows[:args.limit] if args.limit else rows
    if not tasks:
        sys.exit("No tasks selected. Check --datasets and --split.")

    retrieved_cache = {}
    retriever = None
    if "rag" in conditions:
        print(f"Loading retrieval ({args.embedder}) ...")
        retriever = Retriever(docs, args.embedder)
        for t in tasks:
            retrieved_cache[(t["dataset"], t["task_id"])] = retriever.search(t["instruction"], TOP_K)

    print(f"Prompt {PROMPT_VERSION} | tasks {len(tasks)} | conditions {conditions} | models {models}")

    if args.dry_run:
        hits = sum(any(n in alias.get(t["expected_api"], {t["expected_api"]}) for n in retrieved_cache[(t["dataset"], t["task_id"])])
                   for t in tasks) if retriever else 0
        if retriever:
            print(f"Retrieval hit rate at k={TOP_K}: {hits}/{len(tasks)} = {100 * hits / len(tasks):.0f}%")
        for cond in conditions:
            t = tasks[0]
            prompt = build_prompt(cond, docs, t, retrieved_cache.get((t["dataset"], t["task_id"]), []))
            print(f"\n=== {cond}: prompt length {len(prompt)} characters (about {len(prompt) // 4} tokens) ===")
            if args.show_prompt:
                print(prompt)
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    done = done_keys()
    total = len(models) * len(conditions) * len(tasks)
    counter = ran = failed = streak = 0
    start = time.time()
    for model in models:
        digest = model_digest(model)
        print(f"\n##### {model} (id {digest})")
        for cond in conditions:
            for t in tasks:
                counter += 1
                key = (model, t["dataset"], t["task_id"], cond, PROMPT_VERSION)
                if key in done:
                    continue
                retrieved = retrieved_cache.get((t["dataset"], t["task_id"]), [])
                prompt = build_prompt(cond, docs, t, retrieved)
                if args.show_prompt and ran == 0:
                    print("\n----- PROMPT -----\n" + prompt + "------------------")
                payload = {"model": model, "prompt": prompt, "stream": False, "format": "json",
                           "keep_alive": "30m",
                           "options": {"temperature": TEMPERATURE, "seed": SEED, "num_predict": NUM_PREDICT}}
                try:
                    result = ollama_request("/api/generate", payload, timeout=TIMEOUT_SECONDS)
                    streak = 0
                except Exception as error:
                    failed += 1
                    streak += 1
                    print(f"  ERROR ({t['task_id']}): {error}")
                    if streak >= 5:
                        sys.exit("Five errors in a row. Is Ollama running? Fix it and start again; finished rows are kept.")
                    continue
                raw = result.get("response", "")
                try:
                    output = json.loads(raw)
                except json.JSONDecodeError:
                    output = None
                s, extracted = score(t, output, docs, alias)
                seconds = round(result.get("total_duration", 0) / 1e9, 1)
                load_seconds = round(result.get("load_duration", 0) / 1e9, 1)
                target_set = alias.get(t["expected_api"], {t["expected_api"]})
                record = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "dataset": t["dataset"], "split": t["split"], "task_id": t["task_id"], "base_id": t["base_id"],
                    "model": model, "model_digest": digest, "condition": cond, "prompt_version": PROMPT_VERSION,
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
                    "embedder": args.embedder if cond == "rag" else "",
                    "instruction_type": t["instruction_type"], "instruction": t["instruction"],
                    "expected_action": t["expected_action"], "expected_api": t["expected_api"],
                    "token_row": t["missing_parameters"] == ["token"],
                    "retrieved_apis": "|".join(retrieved) if cond == "rag" else "",
                    "retrieval_hit": any(n in target_set for n in retrieved) if cond == "rag" else "",
                    "seconds": seconds, "load_seconds": load_seconds,
                    "tokens_in": result.get("prompt_eval_count"), "tokens_out": result.get("eval_count"),
                    "extracted": json.dumps(extracted, ensure_ascii=False) if extracted is not None else "",
                    "model_output": raw.strip(), **s,
                }
                append_raw({"timestamp_utc": record["timestamp_utc"], "dataset": t["dataset"], "task_id": t["task_id"],
                            "model": model, "model_digest": digest, "condition": cond,
                            "prompt_version": PROMPT_VERSION, "options": payload["options"],
                            "prompt": prompt, "raw_response": raw})
                append_row(record)
                ran += 1
                mark = "ok " if s["end_to_end_correct"] else "ERR"
                elapsed = time.time() - start
                eta = elapsed / ran * (total - counter) / 60 if ran else 0
                print(f"[{counter}/{total}] {mark} {t['dataset']} {cond:7s} {t['task_id']:36s} "
                      f"expected {t['expected_action'][:4]} got {str(s['predicted_action'])[:4]} {seconds:5.1f}s  ETA {eta:4.0f} min")
    print(f"\nDone. Ran {ran}, failed {failed}. Results: {RESULTS_FILE}")
    print("Show the tables with:  python data/run_experiment.py --report")


if __name__ == "__main__":
    main()