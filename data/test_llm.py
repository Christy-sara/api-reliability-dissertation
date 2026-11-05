
import json
import csv
import urllib.request
from pathlib import Path
from datetime import datetime, timezone

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "pilot_test_cases.json"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RESULTS_FILE = RESULTS_DIR / "pilot_results.csv"

MODEL = "qwen2.5:3b"

# Load our test cases
with open(DATA_FILE, "r", encoding="utf-8") as file:
    test_cases = json.load(file)

# API documentation for the initial pilot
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

# Test every instruction
for test_case in test_cases:

    print("\n" + "=" * 50)
    print("Task:", test_case["task_id"])
    print("Instruction:", test_case["instruction"])

    prompt = f"""
You are an API automation assistant.

User instruction:
{test_case["instruction"]}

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
    print("\n" + "=" * 60)
    print("EXACT PROMPT SENT TO QWEN")
    print("=" * 60)
    print(prompt)
    print("=" * 60)

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_predict": 200
        }
    }

    try:
        request = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(
            request, timeout=300
        ) as response:
            result = json.load(response)

        model_output = json.loads(result["response"])

        predicted_action = model_output.get("action")

        # Evaluate action correctness
        action_correct = (
            predicted_action == test_case["expected_action"]
        )

        # Evaluate missing parameters
        missing_correct = None

        if test_case["expected_action"] == "ask_clarification":
            expected_missing = set(
                test_case["missing_parameters"]
            )

            predicted_missing = set(
                model_output.get("missing_parameters", [])
            )

            missing_correct = (
                expected_missing == predicted_missing
            )

        # Evaluate API parameters for complete tasks
        parameters_correct = None

        if test_case["expected_action"] == "call_api":
            parameters_correct = (
                predicted_action == "call_api"
                and model_output.get("api_name")
                == test_case["expected_api"]
                and model_output.get("parameters")
                == test_case["expected_parameters"]
            )

        # Save the experiment
        record = {
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "task_id": test_case["task_id"],
            "model": MODEL,
            "documentation_condition": "full_docs_pilot",
            "instruction_type": test_case["instruction_type"],
            "instruction": test_case["instruction"],
            "expected_action": test_case["expected_action"],
            "predicted_action": predicted_action,
            "action_correct": action_correct,
            "missing_parameters_correct": missing_correct,
            "parameters_correct": parameters_correct,
            "model_output": json.dumps(model_output)
        }

        file_exists = RESULTS_FILE.exists()

        with open(
            RESULTS_FILE, "a", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file, fieldnames=record.keys()
            )

            if (
                not file_exists
                or RESULTS_FILE.stat().st_size == 0
            ):
                writer.writeheader()

            writer.writerow(record)

        print("\nLLM Response:")
        print(json.dumps(model_output, indent=4))
        print("\nExpected action:", test_case["expected_action"])
        print("Predicted action:", predicted_action)
        print("Action correct:", action_correct)
        print("Missing parameters correct:", missing_correct)
        print("API parameters correct:", parameters_correct)
        print("Result saved successfully!")

    except Exception as error:
        print("Error:", error)

print("\nAll test cases processed.")
print("Results file:", RESULTS_FILE)
