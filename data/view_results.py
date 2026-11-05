
import csv
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_DIR / "results" / "pilot_results.csv"

with open(RESULTS_FILE, "r", encoding="utf-8") as file:
    results = list(csv.DictReader(file))

print("\nAVAILABLE EXPERIMENTS")
print("=" * 55)

for index, result in enumerate(results, start=1):
    print(
        f"{index}. {result['task_id']} | "
        f"{result['model']} | "
        f"{result['timestamp_utc']}"
    )

choice = int(input("\nEnter experiment number: "))

if choice < 1 or choice > len(results):
    print("Invalid experiment number.")
else:
    result = results[choice - 1]

    print("\n" + "=" * 55)
    print("EXPERIMENT DETAILS")
    print("=" * 55)

    print("\nTask ID:", result["task_id"])
    print("Model:", result["model"])
    print("Documentation:", result["documentation_condition"])
    print("Timestamp:", result["timestamp_utc"])

    print("\nUSER INSTRUCTION:")
    print(result["instruction"])

    print("\nEXPECTED ACTION:")
    print(result["expected_action"])

    print("\nMODEL OUTPUT:")
    try:
        output = json.loads(result["model_output"])
        print(json.dumps(output, indent=4))
    except (json.JSONDecodeError, TypeError):
        print(result["model_output"])

    print("\nEVALUATION:")
    print("Action correct:", result["action_correct"])
    print(
        "Missing parameters correct:",
        result["missing_parameters_correct"]
    )
    print(
        "API parameters correct:",
        result["parameters_correct"]
    )
