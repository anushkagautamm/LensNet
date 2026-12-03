
from pathlib import Path
import csv

DATA_DIR = Path("data/raw")

FIRST_INDEX = 34
SECOND_INDEX = 55

all_passed = True

for file_path in sorted(DATA_DIR.glob("*.csv")):
    identical = 0
    different = 0
    invalid = 0

    with file_path.open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline=""
    ) as file:

        reader = csv.reader(file)
        headers = next(reader)

        for row in reader:
            if len(row) <= SECOND_INDEX:
                invalid += 1
                continue

            if row[FIRST_INDEX].strip() == row[SECOND_INDEX].strip():
                identical += 1
            else:
                different += 1

    passed = different == 0 and invalid == 0
    all_passed = all_passed and passed

    print(f"\n{file_path.name}")
    print(f"Identical: {identical:,}")
    print(f"Different: {different:,}")
    print(f"Invalid rows: {invalid:,}")
    print(f"Result: {'PASS' if passed else 'FAIL'}")

print("\n" + "=" * 60)
print("OVERALL:", "PASS" if all_passed else "FAIL")
