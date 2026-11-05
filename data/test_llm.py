
import csv
import hashlib
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
 
# ---------------------------------------------------------------- settings
cli_args = [a for a in sys.argv[1:] if not a.startswith("--")]
MODEL = cli_args[0] if cli_args else "qwen2.5:3b"
SHOW_PROMPT = "--show-prompt" in sys.argv
 
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DOC_CONDITION = "full_docs_pilot"   # becomes no_rag / rag / oracle later
PROMPT_VERSION = "v2"               # change this label whenever you edit the prompt text
TEMPERATURE = 0
SEED = 42
NUM_PREDICT = 200                   # maximum tokens the model may write
TIMEOUT_SECONDS = 600
 
REQUIRED_PARAMS = [
    "hotel_name", "check_in_time", "check_out_time",
    "room_count", "adult_count", "child_count",
]
 
# ------------------------------------------------------------------- paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "pilot_test_cases.json"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
 
# File names contain the prompt version, so results of different prompts never mix.
RESULTS_FILE = RESULTS_DIR / f"pilot_prompt-{PROMPT_VERSION}_results.csv"
RAW_LOG_FILE = RESULTS_DIR / f"pilot_prompt-{PROMPT_VERSION}_raw_log.jsonl"
 
FIELDNAMES = [
    "timestamp_utc", "task_id", "model", "model_digest",
    "documentation_condition", "prompt_version", "prompt_sha256",
    "instruction_type", "instruction",
    "expected_action", "predicted_action", "format_valid",
    "action_correct", "premature_execution", "unnecessary_clarification",
    "invented_values",
    "missing_exact_match", "missing_precision", "missing_recall",
    "parameters_correct", "parameter_accuracy",
    "seconds", "load_seconds", "tokens_in", "tokens_out",
    "extracted", "model_output",
]
 
# -------------------------------------------------- API documentation (pilot)
api_information = """
API: BookHotel
 
Description:
Books a hotel room.
 
Required parameters:
hotel_name (string)
check_in_time (string, YYYY-MM-DD)
check_out_time (string, YYYY-MM-DD)
room_count (integer)
adult_count (integer)
child_count (integer)
 
All six parameters are required.
"""
 
 
def build_prompt(instruction):
    """Prompt v2. If you change any word here, change PROMPT_VERSION too."""
    return f"""
You are an API assistant. Read the user's request and extract the values
for the parameters of the API below.
 
API documentation:
{api_information}
 
Rules:
- Fill in a parameter ONLY if the user clearly stated its value.
- If the user did not state a value, write null for that parameter.
  Never guess, never invent a value, never use an empty string.
- Write dates as YYYY-MM-DD. Write counts as integers.
 
Return only valid JSON in exactly this format:
{{
    "extracted": {{
        "hotel_name": "<text or null>",
        "check_in_time": "<YYYY-MM-DD or null>",
        "check_out_time": "<YYYY-MM-DD or null>",
        "room_count": "<integer or null>",
        "adult_count": "<integer or null>",
        "child_count": "<integer or null>"
    }}
}}
 
Examples (a different API, only to show the format):
 
Request: "What is the weather in Paris on 2024-03-02?"
Answer: {{"extracted": {{"city": "Paris", "date": "2024-03-02"}}}}
 
Request: "What is the weather in Paris?"
Answer: {{"extracted": {{"city": "Paris", "date": null}}}}
 
User request:
{instruction}
"""
 
 
# ----------------------------------------------------------------- helpers
def ollama_request(path, payload=None, timeout=30):
    """Small wrapper around the Ollama HTTP API (GET if no payload, else POST)."""
    if payload is None:
        request = urllib.request.Request(OLLAMA_URL + path)
    else:
        request = urllib.request.Request(
            OLLAMA_URL + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)
 
 
def get_model_digest(model):
    """Return the model's ID (digest) from Ollama, to record which version was used."""
    try:
        tags = ollama_request("/api/tags")
        for entry in tags.get("models", []):
            if entry.get("name") in (model, model + ":latest"):
                return entry.get("digest", "unknown")[:12]
    except Exception:
        pass
    return "unknown"
 
 
MISSING_WORDS = {"", "null", "none", "n/a", "na", "unknown",
                 "not provided", "not specified", "missing"}
 
 
def is_missing(value):
    """True if the model said 'not stated' (null, empty text, 'unknown', ...)."""
    if value is None:
        return True
    if isinstance(value, str) and value.strip().lower() in MISSING_WORDS:
        return True
    return False
 
 
def norm_value(value):
    """Make values comparable: ' Sheraton Hotel ' == 'sheraton hotel', '2' == 2."""
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
        return text.lower()
    return value
 
 
def get_extracted(output):
    """Find the dictionary of extracted values in the model's answer."""
    if not isinstance(output, dict):
        return None
    for key in ("extracted", "parameters"):
        if isinstance(output.get(key), dict):
            return output[key]
    if any(p in output for p in REQUIRED_PARAMS):
        return output
    return None
 
 
def load_done_keys():
    """Rows already saved, so a restart does not repeat them."""
    if not RESULTS_FILE.exists():
        return set()
    with open(RESULTS_FILE, newline="", encoding="utf-8") as file:
        return {
            (r["model"], r["task_id"], r["documentation_condition"], r["prompt_version"])
            for r in csv.DictReader(file)
        }
 
 
def append_row(record):
    file_exists = RESULTS_FILE.exists() and RESULTS_FILE.stat().st_size > 0
    if file_exists:
        with open(RESULTS_FILE, newline="", encoding="utf-8") as file:
            header = next(csv.reader(file), [])
        if header != FIELDNAMES:
            sys.exit(
                f"\nERROR: {RESULTS_FILE.name} has different columns than this script.\n"
                "Rename or move the old file, then run again."
            )
    with open(RESULTS_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)
 
 
def append_raw_log(entry):
    with open(RAW_LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
 
 
def score(test_case, model_output):
    """Compare the model's extracted values with the expected behaviour."""
    expected_action = test_case["expected_action"]
    extracted = get_extracted(model_output)
 
    scores = {
        "format_valid": extracted is not None,
        "predicted_action": None,
        "action_correct": False,
        "premature_execution": None,        # would call the API although info is missing
        "unnecessary_clarification": None,  # would ask although everything was given
        "invented_values": None,            # values supplied for parameters the user never gave
        "missing_exact_match": None,
        "missing_precision": None,
        "missing_recall": None,
        "parameters_correct": None,
        "parameter_accuracy": None,
    }
    if extracted is None:
        return scores, None
 
    extracted = {str(k).strip().lower(): v for k, v in extracted.items()}
    predicted_missing = {p for p in REQUIRED_PARAMS if is_missing(extracted.get(p))}
    predicted_action = "ask_clarification" if predicted_missing else "call_api"
 
    scores["predicted_action"] = predicted_action
    scores["action_correct"] = predicted_action == expected_action
    scores["premature_execution"] = (
        expected_action == "ask_clarification" and predicted_action == "call_api"
    )
    scores["unnecessary_clarification"] = (
        expected_action == "call_api" and predicted_action == "ask_clarification"
    )
 
    if expected_action == "ask_clarification":
        expected_missing = {str(n).strip().lower() for n in test_case.get("missing_parameters", [])}
        hits = len(expected_missing & predicted_missing)
        scores["invented_values"] = sum(
            1 for p in expected_missing if not is_missing(extracted.get(p))
        )
        scores["missing_exact_match"] = expected_missing == predicted_missing
        scores["missing_precision"] = round(hits / len(predicted_missing), 3) if predicted_missing else None
        scores["missing_recall"] = round(hits / len(expected_missing), 3) if expected_missing else None
 
    if expected_action == "call_api":
        expected_params = {
            str(k).strip().lower(): norm_value(v)
            for k, v in (test_case.get("expected_parameters") or {}).items()
        }
        right = sum(
            1 for k, v in expected_params.items()
            if not is_missing(extracted.get(k)) and norm_value(extracted.get(k)) == v
        )
        scores["parameter_accuracy"] = round(right / len(expected_params), 3) if expected_params else None
        scores["parameters_correct"] = bool(expected_params) and right == len(expected_params)
 
    return scores, extracted
 
 
# -------------------------------------------------------------------- main
def main():
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        test_cases = json.load(file)
 
    digest = get_model_digest(MODEL)
    done = load_done_keys()
    ran = skipped = failed = 0
    times = []
 
    print(f"Model: {MODEL}  (id {digest})")
    print(f"Test cases: {len(test_cases)}   Prompt version: {PROMPT_VERSION}")
 
    for test_case in test_cases:
        key = (MODEL, test_case["task_id"], DOC_CONDITION, PROMPT_VERSION)
        if key in done:
            print(f"Skipping {test_case['task_id']} (already saved)")
            skipped += 1
            continue
 
        print("\n" + "=" * 50)
        print("Task:", test_case["task_id"])
        print("Instruction:", test_case["instruction"])
 
        prompt = build_prompt(test_case["instruction"])
        if SHOW_PROMPT:
            print("\n----- PROMPT -----" + prompt + "------------------")
 
        payload = {
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": TEMPERATURE,
                "seed": SEED,
                "num_predict": NUM_PREDICT,
            },
        }
 
        try:
            result = ollama_request("/api/generate", payload, timeout=TIMEOUT_SECONDS)
        except Exception as error:
            print("Error talking to Ollama:", error)
            print("(Nothing was saved for this case, so it will be retried next run.)")
            failed += 1
            continue
 
        raw_response = result.get("response", "")
        try:
            model_output = json.loads(raw_response)
        except json.JSONDecodeError:
            model_output = None   # the model did not return valid JSON
 
        scores, extracted = score(test_case, model_output)
 
        seconds = round(result.get("total_duration", 0) / 1e9, 1)
        load_seconds = round(result.get("load_duration", 0) / 1e9, 1)
        times.append(seconds - load_seconds)
 
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "task_id": test_case["task_id"],
            "model": MODEL,
            "model_digest": digest,
            "documentation_condition": DOC_CONDITION,
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
            "instruction_type": test_case["instruction_type"],
            "instruction": test_case["instruction"],
            "expected_action": test_case["expected_action"],
            "seconds": seconds,
            "load_seconds": load_seconds,
            "tokens_in": result.get("prompt_eval_count"),
            "tokens_out": result.get("eval_count"),
            "extracted": json.dumps(extracted, ensure_ascii=False) if extracted is not None else "",
            "model_output": raw_response.strip(),
            **scores,
        }
 
        append_raw_log({
            "timestamp_utc": record["timestamp_utc"],
            "task_id": record["task_id"],
            "model": MODEL,
            "model_digest": digest,
            "prompt_version": PROMPT_VERSION,
            "options": payload["options"],
            "prompt": prompt,
            "raw_response": raw_response,
        })
        append_row(record)
        ran += 1
 
        print("\nLLM Response:")
        print(json.dumps(model_output, indent=4) if model_output is not None else raw_response)
        print("\nExpected action:           ", record["expected_action"])
        print("Predicted action:          ", record["predicted_action"])
        print("Valid JSON with values:    ", record["format_valid"])
        print("Action correct:            ", record["action_correct"])
        print("Premature execution:       ", record["premature_execution"])
        print("Unnecessary clarification: ", record["unnecessary_clarification"])
        print("Invented values:           ", record["invented_values"])
        print("Missing params precision:  ", record["missing_precision"])
        print("Missing params recall:     ", record["missing_recall"])
        print("Parameter accuracy:        ", record["parameter_accuracy"])
        print(f"Time: {seconds}s (model loading: {load_seconds}s)   "
              f"tokens in/out: {record['tokens_in']}/{record['tokens_out']}")
        print("Result saved.")
 
    print("\n" + "=" * 50)
    print(f"Done. Ran {ran}, skipped {skipped}, failed {failed}.")
    if times:
        print(f"Average time per call (without model loading): {sum(times) / len(times):.1f}s")
    print("Results file:", RESULTS_FILE)
 
 
if __name__ == "__main__":
    main()
 