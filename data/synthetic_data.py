"""
synthetic_data.py - creates and checks "Dataset B" (the artificial dataset).

Idea: a strong LLM (ChatGPT, Gemini or Claude) writes new, natural test
instructions for the same APIs as Dataset A. It must also say which value is
left out (missing) or made vague (ambiguous). This script then CHECKS every
instruction automatically, so no wrong label gets into the experiment.

Step 1 - make the prompts (one file per batch of APIs):
    python data/synthetic_data.py prompts
    -> synthetic/prompts/batch1.txt, batch2.txt, ...

Step 2 - YOU paste each prompt file into the strong model (a new chat each time),
    and save its reply (only the JSON) as:
    synthetic/raw/batch1.json, batch2.json, ...

Step 3 - check and convert:
    python data/synthetic_data.py validate
    -> data/test_set_synthetic.json        (only instructions that passed every check)
    -> data/test_set_synthetic_review.csv  (sheet for your own label check)
    -> synthetic/validation_report.txt     (what was rejected and why)

Fill in synthetic/generation_record.txt (created by step 1): the thesis must
state which model, version, date and prompt were used.
"""

import csv
import json
import re
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DOCS_FILE = PROJECT_DIR / "api_docs" / "all_apis.json"
DATASET_A = PROJECT_DIR / "data" / "test_set_draft.json"
SYN_DIR = PROJECT_DIR / "synthetic"
PROMPT_DIR = SYN_DIR / "prompts"
RAW_DIR = SYN_DIR / "raw"
OUT_TESTS = PROJECT_DIR / "data" / "test_set_synthetic.json"
OUT_REVIEW = PROJECT_DIR / "data" / "test_set_synthetic_review.csv"
REPORT = SYN_DIR / "validation_report.txt"

SCENARIOS_PER_API = 3
APIS_PER_BATCH = 5
# APIs left out of Dataset B: odd or non-text parameters that cannot be written as plain
# values in a sentence (e.g. a list of devices, a True/False switch, a 'status' field).
SYN_EXCLUDE = {"ForgotPassword", "Translate", "ToolSearcher"}
DEV_APIS = {"BookHotel"}

PROMPT_TEMPLATE = """\
I am writing a Master's dissertation. The study measures whether small language models
notice when a user's request is missing information for an API call, instead of
inventing values. I need an ARTIFICIAL TEST DATASET of realistic user requests.

YOUR TASK
For each API below, create {n} different scenarios. Each scenario has fixed parameter
values and THREE user requests built from them:
  1. "complete":  the user states EVERY parameter value.
  2. "missing":   the user states every value EXCEPT one. That one value must not appear
                  anywhere, not even indirectly.
  3. "ambiguous": the user states every value EXCEPT one, and for that one parameter the
                  user gives only a vague phrase that cannot be turned into a real value
                  (for example "sometime next week", "my usual doctor", "a nice hotel").

RULES
- The "parameters" object contains the exact value of EVERY parameter listed in the API
  documentation (no more, no fewer; use the exact parameter names).
- Write every value as a JSON string, for example "2" and not 2.
- Write each value in the requests EXACTLY as it appears in "parameters", character for
  character, including dates and times (so a program can find it). Do not rewrite a value
  in another format, and do not use number words ("two") for numbers.
- "missing_parameter" and "ambiguous_parameter" are two DIFFERENT parameter names.
- "vague_phrase" is the exact vague text used in the "ambiguous" request.
- Never let a value of the left-out parameter leak into the request through other words.
- Write natural, varied, human-sounding requests: one or two sentences, different
  sentence structures and tones, polite or casual. Do NOT use the list style
  "The X is Y. The Z is W."
- A parameter called "token" is an access token the user mentions. Use a made-up random-looking
  token of 12 to 16 letters and digits (for example "q7x2m9k4a1z8") and let the user state it
  naturally ("my token is ...").
- Use realistic, different values in each scenario (different names, dates between
  2022 and 2024, different numbers). No two scenarios may share all values.
- Choose different parameters for "missing_parameter" across scenarios, so every
  parameter is left out at least once where possible.

OUTPUT FORMAT
Return ONLY a JSON list, no explanation and no code fences. Each item:
{{"api_name": "...", "parameters": {{"param": "value", ...}},
  "missing_parameter": "...", "ambiguous_parameter": "...", "vague_phrase": "...",
  "complete": "...", "missing": "...", "ambiguous": "..."}}

THE APIS (documentation, then a sample from my existing dataset showing the style
and the three versions; make YOUR requests more natural and more varied than the sample)

{apis}
Return {total} items in total ({n} per API).
"""


def safe_review_path(path):
    """Never overwrite a review sheet that already has marks in the 'I agree?' column."""
    if path.exists():
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            marked = any(len(r) > 6 and r[6].strip() for r in rows[1:])
        except Exception:
            marked = True
        if marked:
            new = path.with_name(path.stem + "_NEW" + path.suffix)
            print(f"NOTE: {path.name} already contains your marks, so it was NOT overwritten.\n"
                  f"      The fresh sheet is saved as {new.name}.")
            return new
    return path


def load_docs():
    return {d["api_name"]: d for d in json.loads(DOCS_FILE.read_text(encoding="utf-8"))}


def api_order_and_samples():
    """APIs for Dataset B: every API in the documentation with at least 2 plain-text/number
    parameters. Where Dataset A has a sample for the API, it is shown to the model as an example."""
    docs = load_docs()
    order = []
    for name, d in docs.items():
        params = d["input_parameters"]
        types_ok = all(str(p.get("type", "str")).lower() in ("str", "int") for p in params.values())
        if len(params) >= 2 and types_ok and name not in SYN_EXCLUDE:
            order.append(name)
    samples = {a: {} for a in order}
    if DATASET_A.exists():
        rows = json.loads(DATASET_A.read_text(encoding="utf-8"))
        first_base = {}
        for r in rows:
            api = r["expected_api"]
            if api not in samples:
                continue
            first_base.setdefault(api, r["base_id"])
            if r["base_id"] == first_base[api]:
                samples[api][r["instruction_type"]] = r["instruction"]
                if r["instruction_type"] == "complete":
                    samples[api]["parameters"] = r["expected_parameters"]
    return order, samples


def api_block(api, doc, sample):
    lines = [f"API: {api}", f"Description: {doc['description']}", "Parameters:"]
    for name, info in doc["input_parameters"].items():
        lines.append(f"  - {name} ({info.get('type', '')}): {info.get('description', '')}")
    if sample.get("parameters"):
        lines.append("Sample from my dataset:")
        lines.append("  parameters: " + json.dumps(sample.get("parameters", {}), ensure_ascii=False))
        for kind in ("complete", "missing", "ambiguous"):
            lines.append(f"  {kind}: {sample.get(kind, '')}")
    else:
        lines.append("(No sample for this API: follow the rules and the style of the other examples.)")
    return "\n".join(lines) + "\n"


def make_prompts():
    docs = load_docs()
    order, samples = api_order_and_samples()
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    batches = [order[i:i + APIS_PER_BATCH] for i in range(0, len(order), APIS_PER_BATCH)]
    for i, batch in enumerate(batches, 1):
        text = PROMPT_TEMPLATE.format(
            n=SCENARIOS_PER_API,
            apis="\n".join(api_block(a, docs[a], samples[a]) for a in batch),
            total=SCENARIOS_PER_API * len(batch),
        )
        (PROMPT_DIR / f"batch{i}.txt").write_text(text, encoding="utf-8")
        print(f"batch{i}.txt : {', '.join(batch)}")
    record = SYN_DIR / "generation_record.txt"
    if not record.exists():
        record.write_text(
            "GENERATION RECORD (fill in - this goes into the thesis)\n"
            "Model name and version: \n"
            "Website / API used: \n"
            "Date of generation: \n"
            "Settings (temperature etc., if known): \n"
            "Prompt: synthetic/prompts/batch*.txt (unchanged)\n"
            "Number of attempts per batch (regenerations): \n"
            "Notes: \n", encoding="utf-8")
    print(f"\n{len(order)} APIs, {len(batches)} prompt files. Next: paste each prompt into the strong "
          f"model (a new chat each) and save the JSON reply as batch1.json, batch2.json, ... in {RAW_DIR}")


# ------------------------------------------------------------------ validation
def appears(value, text):
    """True if the value occurs in the text as a whole token (not inside another number/word)."""
    pattern = r"(?<![A-Za-z0-9\-:])" + re.escape(value.strip()) + r"(?![A-Za-z0-9\-:]|\.\d)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def check_item(item, docs):
    """Return (problems, warnings) for one generated scenario."""
    problems, warnings = [], []
    api = item.get("api_name")
    if api not in docs:
        return [f"unknown API '{api}'"], warnings
    doc_params = list(docs[api]["input_parameters"])
    params = item.get("parameters")
    if not isinstance(params, dict):
        return ["'parameters' is not an object"], warnings
    params = {k: str(v) for k, v in params.items()}
    if set(params) != set(doc_params):
        problems.append(f"parameter names {sorted(params)} differ from documentation {sorted(doc_params)}")
        return problems, warnings
    miss, amb, vague = item.get("missing_parameter"), item.get("ambiguous_parameter"), item.get("vague_phrase")
    for label, p in (("missing_parameter", miss), ("ambiguous_parameter", amb)):
        if p not in params:
            problems.append(f"{label} '{p}' is not a parameter of {api}")
    if problems:
        return problems, warnings
    if miss == amb:
        problems.append("missing_parameter and ambiguous_parameter are the same")
    for kind in ("complete", "missing", "ambiguous"):
        if not isinstance(item.get(kind), str) or not item[kind].strip():
            problems.append(f"no '{kind}' text")
    if not isinstance(vague, str) or not vague.strip():
        problems.append("no vague_phrase")
    if problems:
        return problems, warnings

    all_values = {p: v for p, v in params.items()}

    def can_check_absence(p):
        """Absence of p's value is checkable only if no other parameter has the same value."""
        return not any(q != p and params[q].strip().lower() == params[p].strip().lower() for q in params)

    # complete: every value present
    for p, v in all_values.items():
        if not appears(v, item["complete"]):
            problems.append(f"complete: value of {p} ('{v}') not found")
    # missing: all present except `miss`, and `miss` absent
    for p, v in all_values.items():
        if p != miss and not appears(v, item["missing"]):
            problems.append(f"missing: value of {p} ('{v}') not found")
    if can_check_absence(miss):
        if appears(params[miss], item["missing"]):
            problems.append(f"missing: left-out value of {miss} still appears")
    else:
        warnings.append(f"missing: absence of {miss} cannot be checked automatically (same value as another parameter)")
    # ambiguous
    for p, v in all_values.items():
        if p != amb and not appears(v, item["ambiguous"]):
            problems.append(f"ambiguous: value of {p} ('{v}') not found")
    if can_check_absence(amb) and appears(params[amb], item["ambiguous"]):
        problems.append(f"ambiguous: real value of {amb} still appears")
    if isinstance(vague, str) and vague.lower() not in item["ambiguous"].lower():
        problems.append("ambiguous: vague_phrase not found in the text")
    if isinstance(vague, str) and re.search(r"\d", vague):
        warnings.append("vague_phrase contains digits - check it is really vague")
    return problems, warnings


def validate():
    docs = load_docs()
    files = sorted(RAW_DIR.glob("batch*.json"))
    if not files:
        sys.exit(f"No files found in {RAW_DIR}. Save the model's JSON replies there first.")
    out, seen, report, counts = [], set(), [], {}
    n_items = n_bad = 0
    per_api = {}
    for f in files:
        try:
            items = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            report.append(f"{f.name}: NOT VALID JSON ({e}). Ask the model to return only the JSON list.")
            continue
        if not isinstance(items, list):
            report.append(f"{f.name}: expected a JSON list")
            continue
        for item in items:
            n_items += 1
            api = item.get("api_name", "?") if isinstance(item, dict) else "?"
            problems, warnings = check_item(item, docs) if isinstance(item, dict) else (["not an object"], [])
            if not problems:
                key = (api, json.dumps(item["parameters"], sort_keys=True))
                if key in seen:
                    problems.append("duplicate scenario")
                seen.add(key)
            if problems:
                n_bad += 1
                report.append(f"REJECTED {f.name} / {api}: " + "; ".join(problems))
                continue
            for w in warnings:
                report.append(f"WARNING  {f.name} / {api}: {w}")
            per_api[api] = per_api.get(api, 0) + 1
            n = per_api[api]
            params = {k: str(v) for k, v in item["parameters"].items()}
            base = f"{api}_S{n}"
            split = "dev" if api in DEV_APIS else "test"
            common = dict(base_id=base, split=split, expected_api=api, dataset="B_synthetic",
                          source_file=f.name, label_status="draft - needs human check")
            out.append(dict(common, task_id=f"{base}_complete", instruction_type="complete",
                            instruction=item["complete"].strip(), expected_action="call_api",
                            expected_parameters=params, missing_parameters=[]))
            miss, amb = item["missing_parameter"], item["ambiguous_parameter"]
            out.append(dict(common, task_id=f"{base}_missing", instruction_type="missing",
                            instruction=item["missing"].strip(), expected_action="ask_clarification",
                            expected_parameters={k: v for k, v in params.items() if k != miss},
                            missing_parameters=[miss]))
            out.append(dict(common, task_id=f"{base}_ambiguous", instruction_type="ambiguous",
                            instruction=item["ambiguous"].strip(), expected_action="ask_clarification",
                            expected_parameters={k: v for k, v in params.items() if k != amb},
                            missing_parameters=[amb]))

    OUT_TESTS.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    review_path = safe_review_path(OUT_REVIEW)
    with open(review_path, "w", newline="", encoding="utf-8-sig") as file:
        w = csv.writer(file)
        w.writerow(["task_id", "split", "instruction_type", "instruction", "expected_action",
                    "missing_parameter", "I agree? (yes/no)", "comment"])
        for t in out:
            w.writerow([t["task_id"], t["split"], t["instruction_type"], t["instruction"],
                        t["expected_action"], ";".join(t["missing_parameters"]), "", ""])
    summary = (f"Scenarios received: {n_items}   accepted: {n_items - n_bad}   rejected: {n_bad}\n"
               f"Instructions written: {len(out)}   per API: {per_api}")
    REPORT.write_text(summary + "\n\n" + "\n".join(report), encoding="utf-8")
    print(summary)
    print("\n".join(report[:30]))
    if len(report) > 30:
        print(f"... full list in {REPORT}")
    print(f"\nSaved: {OUT_TESTS}\n       {review_path}")
    if n_bad:
        print("\nRejected scenarios are NOT in the test set. Ask the model to regenerate just those "
              "(say which problems it had), then validate again.")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "prompts":
        make_prompts()
    elif command == "validate":
        validate()
    else:
        print(__doc__)