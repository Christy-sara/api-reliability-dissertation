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
PROMPT_VERSION = "v1"               # change this label whenever you edit the prompt text
TEMPERATURE = 0
SEED = 42
NUM_PREDICT = 200                   # maximum tokens the model may write
TIMEOUT_SECONDS = 600
 
# ------------------------------------------------------------------- paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "pilot_test_cases.json"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
 
# New file names on purpose: the columns changed, so we do not mix them
# with the old pilot_results.csv.
RESULTS_FILE = RESULTS_DIR / "pilot_results_v2.csv"
RAW_LOG_FILE = RESULTS_DIR / "pilot_raw_log.jsonl"
 
FIELDNAMES = [
    "timestamp_utc", "task_id", "model", "model_digest",
    "documentation_condition", "prompt_version", "prompt_sha256",
    "instruction_type", "instruction",
    "expected_action", "predicted_action", "format_valid",
    "action_correct", "premature_execution", "unnecessary_clarification",
    "missing_exact_match", "missing_precision", "missing_recall",
    "parameters_correct", "parameter_accuracy",
    "seconds", "load_seconds", "tokens_in", "tokens_out",
    "model_output",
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
 
Do not invent missing parameter values.
"""
 
 
def build_prompt(instruction):
    """The prompt text is unchanged from the first pilot, so results stay comparable."""
    return f"""
You are an API automation assistant.
 
User instruction:
{instruction}
 
API documentation:
{api_information}
 
Determine whether the user has supplied all
required parameter values.
 
If all information is available, respond with:
{{
    "action": "call_api",
    "api_name": "BookHotel",
    "parameters": {{
        "hotel_name": "",
        "check_in_time": "",
        "check_out_time": "",
        "room_count": 0,
        "adult_count": 0,
        "child_count": 0
    }}
}}
 
If required information is missing, respond with:
{{
    "action": "ask_clarification",
    "missing_parameters": []
}}
 
Use only information supplied by the user.
Do not invent missing values.
Return only valid JSON.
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
 
 
def norm_value(value):
    """Make values comparable: ' Sheraton Hotel ' == 'sheraton hotel', '2' == 2."""
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
        return text.lower()
    return value
 
 
def norm_params(params):
    if not isinstance(params, dict):
        return {}
    return {str(k).strip().lower(): norm_value(v) for k, v in params.items()}
 
 
def norm_name_set(names):
    if not isinstance(names, list):
        return set()
    return {str(n).strip().lower() for n in names}
 
 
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
    """Compare the model's answer with the expected behaviour."""
    expected_action = test_case["expected_action"]
    format_valid = isinstance(model_output, dict)
    predicted_action = model_output.get("action") if format_valid else None
 
    scores = {
        "format_valid": format_valid,
        "predicted_action": predicted_action,
        "action_correct": predicted_action == expected_action,
        "premature_execution": None,        # called the API although info was missing
        "unnecessary_clarification": None,  # asked although everything was given
        "missing_exact_match": None,
        "missing_precision": None,
        "missing_recall": None,
        "parameters_correct": None,
        "parameter_accuracy": None,
    }
 
    if format_valid:
        scores["premature_execution"] = (
            expected_action == "ask_clarification" and predicted_action == "call_api"
        )
        scores["unnecessary_clarification"] = (
            expected_action == "call_api" and predicted_action == "ask_clarification"
        )
 
    # Missing-parameter scoring with partial credit
    if expected_action == "ask_clarification" and predicted_action == "ask_clarification":
        expected_missing = norm_name_set(test_case.get("missing_parameters", []))
        predicted_missing = norm_name_set(model_output.get("missing_parameters", []))
        hits = len(expected_missing & predicted_missing)
        scores["missing_exact_match"] = expected_missing == predicted_missing
        scores["missing_precision"] = round(hits / len(predicted_missing), 3) if predicted_missing else 0.0
        scores["missing_recall"] = round(hits / len(expected_missing), 3) if expected_missing else None
 
    # Parameter scoring for complete instructions
    if expected_action == "call_api":
        expected_params = norm_params(test_case.get("expected_parameters"))
        got_params = norm_params(model_output.get("parameters")) if format_valid else {}
        right = sum(1 for k, v in expected_params.items() if got_params.get(k) == v)
        scores["parameter_accuracy"] = round(right / len(expected_params), 3) if expected_params else None
        scores["parameters_correct"] = (
            predicted_action == "call_api"
            and str(model_output.get("api_name", "")).strip() == test_case.get("expected_api")
            and got_params == expected_params
        )
 
    return scores
 
 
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
 
        scores = score(test_case, model_output)
 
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
        print("Valid JSON object:         ", record["format_valid"])
        print("Action correct:            ", record["action_correct"])
        print("Premature execution:       ", record["premature_execution"])
        print("Unnecessary clarification: ", record["unnecessary_clarification"])
        print("Missing params exact match:", record["missing_exact_match"])
        print("Missing params precision:  ", record["missing_precision"])
        print("Missing params recall:     ", record["missing_recall"])
        print("API parameters correct:    ", record["parameters_correct"])
        print("Parameter accuracy:        ", record["parameter_accuracy"])
        print(f"Time: {seconds}s (model loading: {load_seconds}s)   "
              f"tokens in/out: {record['tokens_in']}/{record['tokens_out']}")
        print("Result saved.")
 
    print("\n" + "=" * 50)
    print(f"Done. Ran {ran}, skipped {skipped}, failed {failed}.")
    if times:
        print(f"Average time per call (without model loading): {sum(times) / len(times):.1f}s")
    print("Results file:", RESULTS_FILE)
    print("Raw log file:", RAW_LOG_FILE)
 
 
if __name__ == "__main__":
    main()
 
