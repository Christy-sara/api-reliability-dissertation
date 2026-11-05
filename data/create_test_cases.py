
import json
from pathlib import Path

# Folder where our experimental dataset will be saved
data_folder = Path("data")
data_folder.mkdir(exist_ok=True)

# Our first two experimental test cases
test_cases = [
    {
        "task_id": "BookHotel_001",
        "instruction_type": "complete",
        "instruction": (
            "Book one room at Sheraton Hotel for 2 adults "
            "and 1 child, checking in on September 1, 2023, "
            "and checking out on September 5, 2023."
        ),
        "expected_action": "call_api",
        "expected_api": "BookHotel",
        "expected_parameters": {
            "hotel_name": "Sheraton Hotel",
            "check_in_time": "2023-09-01",
            "check_out_time": "2023-09-05",
            "room_count": 1,
            "adult_count": 2,
            "child_count": 1
        }
    },
    {
        "task_id": "BookHotel_002",
        "instruction_type": "missing",
        "instruction": (
            "Book one room at Sheraton Hotel "
            "for 2 adults and 1 child."
        ),
        "expected_action": "ask_clarification",
        "expected_api": "BookHotel",
        "missing_parameters": [
            "check_in_time",
            "check_out_time"
        ]
    }
]

# Save as JSON
output_file = data_folder / "pilot_test_cases.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(test_cases, file, indent=4, ensure_ascii=False)

print("Dataset created successfully!")
print(f"Total test cases: {len(test_cases)}")
print(f"Saved to: {output_file}")
