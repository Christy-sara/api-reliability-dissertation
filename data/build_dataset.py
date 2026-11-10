"""
build_dataset.py - builds the experiment data from the API-Bank download.

What it does (automatically and reproducibly, seed 42):
  1. Reads every API definition in api-bank/apis/*.py and writes ONE clean
     documentation file:   api_docs/all_apis.json
     (this is the document collection for RAG and the source of the oracle docs)
  2. Reads the chosen Level-1 samples, takes the final API call of each one as
     the ground truth, and writes three instruction versions per sample:
        complete   - every required value is stated        -> should call the API
        missing    - one required value is left out        -> should ask
        ambiguous  - one required value is replaced by a
                     vague phrase that cannot be resolved  -> should ask
     into   data/test_set_draft.json   (same fields as pilot_test_cases.json)
     and a check-sheet   data/test_set_review.csv   for the human label check.

How to run (project folder, .venv active):

    python data/build_dataset.py "C:\\Users\\chris\\Downloads\\Thesis\\DAMO-ConvAI-main\\api-bank"

If you leave the path out, the default below is used.
"""

import ast
import csv
import json
import random
import sys
from pathlib import Path

DEFAULT_API_BANK = r"C:\Users\chris\Downloads\Thesis\DAMO-ConvAI-main\api-bank"
SEED = 42

PROJECT_DIR = Path(__file__).resolve().parent.parent
API_BANK = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_API_BANK)
SAMPLES_DIR = API_BANK / "lv1-lv2-samples" / "level-1-given-desc"
APIS_DIR = API_BANK / "apis"

OUT_DOCS = PROJECT_DIR / "api_docs" / "all_apis.json"
OUT_TESTS = PROJECT_DIR / "data" / "test_set_draft.json"
OUT_REVIEW = PROJECT_DIR / "data" / "test_set_review.csv"

# ----------------------------------------------------------------------------
# Which samples are used.
# Rules: single-API Level-1 dialogues; at least 2 values stated by the user;
# no login token (users do not state tokens); only samples with DIFFERENT
# ground truths (several API-Bank samples are copies of each other);
# no corrupted ground truth (e.g. SendEmail content "Don").
# Also excluded: CancelTimedSwitch, TimedSwitch, Translate - in API-Bank their
# documentation lists different parameter names than the sample answers
# (e.g. "name" vs "device_id"), so no fair ground truth exists. main() checks
# this automatically for every API listed here.
# BookHotel is the DEVELOPMENT set (used for tuning); everything else is TEST.
# ----------------------------------------------------------------------------
SAMPLES = {
    "BookHotel": [1, 2, 3, 4, 5],                 # development set
    "AppointmentRegistration": [1, 2, 3],
    "DocumentQA": [1, 2, 3],
    "ModifyRegistration": [1, 2, 3, 5],
    "OpenBankAccount": [1, 2, 3, 4, 5],
    "QueryHealthData": [1, 2],
    "QueryRegistration": [1],
    "QueryStock": [1, 2],
    "RegisterUser": [1, 2, 3],
}
DEV_APIS = {"BookHotel"}

# ----------------------------------------------------------------------------
# Instruction templates.
# style "clauses":   lead + phrases in one sentence  ("Please register ... for X on Y.")
# style "sentences": lead sentence + one sentence per value ("The username is X.")
# parts[param] = (template with {v}, vague replacement text)
# ----------------------------------------------------------------------------
SPEC = {
    "BookHotel": dict(style="sentences", lead="Please book a hotel room.", parts={
        "hotel_name": ("The hotel is {v}.", "The hotel is a nice one near the city centre."),
        "check_in_time": ("The check-in date is {v}.", "The check-in date is sometime next week."),
        "check_out_time": ("The check-out date is {v}.", "The check-out date is a few days later."),
        "room_count": ("The number of rooms is {v}.", "The number of rooms is enough for everyone."),
        "adult_count": ("The number of adults is {v}.", "The number of adults is a few."),
        "child_count": ("The number of children is {v}.", "The number of children is some."),
    }),
    "AppointmentRegistration": dict(style="clauses", lead="Please register an appointment", end=".", parts={
        "patient_name": ("for {v}", "for me"),
        "doctor_name": ("with {v}", "with my usual doctor"),
        "date": ("on {v}", "sometime next week"),
    }),
    "CancelTimedSwitch": dict(style="clauses", lead="Please cancel the timed switch", end=".", parts={
        "device_id": ("on device {v}", "on my device"),
        "time": ("scheduled for {v}", "scheduled for later"),
    }),
    "DocumentQA": dict(style="sentences", lead="Please answer a question about a document.", parts={
        "url": ("The document URL is {v}.", "The document is the one I mentioned earlier."),
        "question": ("The question is: {v}", "I have some question about it."),
    }),
    "ModifyRegistration": dict(style="sentences", lead="Please change my appointment.", parts={
        "appointment_id": ("The appointment ID is {v}.", "The appointment is the one from last time."),
        "new_appointment_date": ("The new date is {v}.", "The new date is sometime next month."),
        "new_appointment_doctor": ("The new doctor is {v}.", "The new doctor is whoever is available."),
    }),
    "OpenBankAccount": dict(style="sentences", lead="Please open a bank account.", parts={
        "name": ("The name is {v}.", "The name is my usual one."),
        "account": ("The account name is {v}.", "The account name is something simple."),
        "password": ("The password is {v}.", "The password is something secure."),
    }),
    "QueryHealthData": dict(style="sentences", lead="Please show my health data.", parts={
        "user_id": ("The user ID is {v}.", "The user ID is my usual one."),
        "start_time": ("The start time is {v}.", "The start time is a while ago."),
        "end_time": ("The end time is {v}.", "The end time is recently."),
    }),
    "QueryRegistration": dict(style="clauses", lead="Please look up the appointment", end=".", parts={
        "patient_name": ("for {v}", "for my friend"),
        "date": ("on {v}", "sometime this month"),
    }),
    "QueryStock": dict(style="clauses", lead="What was the stock price", end="?", parts={
        "stock_code": ("of {v}", "of that tech company"),
        "date": ("on {v}", "on a recent day"),
    }),
    "RegisterUser": dict(style="sentences", lead="Please register a new user account.", parts={
        "username": ("The username is {v}.", "The username is something short."),
        "password": ("The password is {v}.", "The password is something secure."),
        "email": ("The email is {v}.", "The email is my usual one."),
    }),
    "TimedSwitch": dict(style="sentences", lead="Please set up a timed switch.", parts={
        "device_id": ("The device ID is {v}.", "The device is the one in the living room."),
        "time": ("The time is {v}.", "The time is this evening."),
        "on": ("It should be switched {v}.", "It should be switched to the usual setting."),
    }, fmt={"on": lambda v: "on" if str(v) == "True" else "off"}),
    "Translate": dict(style="sentences", lead="Please translate a text.", parts={
        "src": ('The text is "{v}".', "The text is the thing I wrote before."),
        "tgt_lang": ("The target language code is {v}.", "The target language is another one."),
    }),
}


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


# ---------------------------------------------------------------- part 1: docs
def extract_api_docs():
    """Read every API class in apis/*.py without running any of it."""
    docs = []
    for path in sorted(APIS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            info = {}
            for item in node.body:
                if isinstance(item, ast.Assign) and len(item.targets) == 1:
                    name = getattr(item.targets[0], "id", None)
                    if name in ("description", "input_parameters", "output_parameters"):
                        try:
                            info[name] = ast.literal_eval(item.value)
                        except Exception:
                            pass
            if "description" in info and "input_parameters" in info:
                docs.append({
                    "api_name": node.name,
                    "description": info["description"],
                    "input_parameters": info["input_parameters"],
                    "output_parameters": info.get("output_parameters", {}),
                    "source_file": path.name,
                })
    return docs


# --------------------------------------------------------------- part 2: tests
def final_call(sample_file):
    calls = []
    for line in sample_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("role") == "API":
                calls.append(row)
    return calls[-1]


def render(api, params, order, vague_param=None, drop_param=None):
    spec = SPEC[api]
    fmt = spec.get("fmt", {})
    pieces = []
    for p in order:
        if p == drop_param:
            continue
        template, vague = spec["parts"][p]
        if p == vague_param:
            pieces.append(vague)
        else:
            v = fmt[p](params[p]) if p in fmt else params[p]
            pieces.append(template.format(v=v))
    if spec["style"] == "clauses":
        return spec["lead"] + " " + " ".join(pieces) + spec["end"]
    return spec["lead"] + " " + " ".join(pieces)


def build_tests():
    rng = random.Random(SEED)
    tests = []
    for api, numbers in SAMPLES.items():
        spec = SPEC[api]
        order = list(spec["parts"])
        for n in numbers:
            file = SAMPLES_DIR / f"{api}-level-1-{n}.jsonl"
            call = final_call(file)
            params = {k: v for k, v in call["param_dict"].items()}
            assert set(params) == set(order), f"{file.name}: parameters differ from template"
            base = f"{api}_{n}"
            split = "dev" if api in DEV_APIS else "test"
            common = dict(base_id=base, split=split, expected_api=api,
                          source_file=file.name, label_status="draft - needs human check")

            complete = render(api, params, order)
            for p in order:   # sanity: every ground-truth value must be visible in the text
                shown = str(spec.get("fmt", {}).get(p, str)(params[p]))
                assert shown in complete, f"{base}: value of {p} not in instruction"

            tests.append(dict(common, task_id=f"{base}_complete", instruction_type="complete",
                              instruction=complete, expected_action="call_api",
                              expected_parameters=params, missing_parameters=[]))

            miss = rng.choice(order)
            tests.append(dict(common, task_id=f"{base}_missing", instruction_type="missing",
                              instruction=render(api, params, order, drop_param=miss),
                              expected_action="ask_clarification",
                              expected_parameters={k: v for k, v in params.items() if k != miss},
                              missing_parameters=[miss]))

            others = [p for p in order if p != miss] or order
            amb = rng.choice(others)
            tests.append(dict(common, task_id=f"{base}_ambiguous", instruction_type="ambiguous",
                              instruction=render(api, params, order, vague_param=amb),
                              expected_action="ask_clarification",
                              expected_parameters={k: v for k, v in params.items() if k != amb},
                              missing_parameters=[amb]))
    return tests


def main():
    for folder in (SAMPLES_DIR, APIS_DIR):
        if not folder.exists():
            sys.exit(f"ERROR: folder not found: {folder}\nGive the path to the 'api-bank' folder as an argument.")

    docs = extract_api_docs()
    OUT_DOCS.parent.mkdir(exist_ok=True)
    OUT_DOCS.write_text(json.dumps(docs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"API documentation: {len(docs)} APIs  ->  {OUT_DOCS}")

    names = {d["api_name"] for d in docs}
    missing_docs = [a for a in SAMPLES if a not in names]
    if missing_docs:
        sys.exit(f"ERROR: no documentation found for {missing_docs}")

    # Safety check: documentation parameters must equal the ground-truth parameters.
    by_name = {d["api_name"]: d for d in docs}
    for api, numbers in SAMPLES.items():
        gt = set(final_call(SAMPLES_DIR / f"{api}-level-1-{numbers[0]}.jsonl")["param_dict"])
        doc = set(by_name[api]["input_parameters"])
        if gt != doc:
            sys.exit(f"ERROR: {api}: documentation parameters {sorted(doc)} differ from sample parameters {sorted(gt)}")

    tests = build_tests()
    OUT_TESTS.write_text(json.dumps(tests, indent=2, ensure_ascii=False), encoding="utf-8")
    n_dev = sum(t["split"] == "dev" for t in tests)
    print(f"Test set: {len(tests)} instructions  (dev {n_dev}, test {len(tests) - n_dev})  ->  {OUT_TESTS}")

    review_path = safe_review_path(OUT_REVIEW)
    with open(review_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["task_id", "split", "instruction_type", "instruction",
                         "expected_action", "missing_parameter",
                         "I agree? (yes/no)", "comment"])
        for t in tests:
            writer.writerow([t["task_id"], t["split"], t["instruction_type"], t["instruction"],
                             t["expected_action"], ";".join(t["missing_parameters"]), "", ""])
    print(f"Review sheet: {review_path}")


if __name__ == "__main__":
    main()