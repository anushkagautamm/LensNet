
from pathlib import Path
import csv
from collections import Counter, defaultdict

DATA_DIR = Path("data/raw")
files = sorted(DATA_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError("No CSV files found in data/raw")

print(f"\nFound {len(files)} CSV files")
print("Starting full dataset inspection...\n")

combined_labels = Counter()
total_rows = 0

for file_path in files:
    print("=" * 80)
    print(f"FILE: {file_path.name}")

    file_labels = Counter()
    malformed_rows = 0
    empty_labels = 0

    with file_path.open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline=""
    ) as file:

        reader = csv.reader(file)
        headers = [column.strip() for column in next(reader)]

        normalized = [
            " ".join(column.split()).lower()
            for column in headers
        ]

        positions = defaultdict(list)

        for index, name in enumerate(normalized):
            positions[name].append(index)

        duplicates = {
            name: indices
            for name, indices in positions.items()
            if len(indices) > 1
        }

        print(f"Column count: {len(headers)}")
        print("Duplicate column positions:")

        if duplicates:
            for name, indices in duplicates.items():
                print(f"  {name}:")
                for index in indices:
                    print(f"    Index {index}: {headers[index]}")
        else:
            print("  None")

        label_indices = [
            i for i, name in enumerate(normalized)
            if name == "label"
        ]

        if len(label_indices) != 1:
            print(f"ERROR: Expected one Label column, found {len(label_indices)}")
            continue

        label_index = label_indices[0]

        for row in reader:
            if len(row) != len(headers):
                malformed_rows += 1
                continue

            label = row[label_index].strip()

            if not label:
                empty_labels += 1
                continue

            file_labels[label] += 1

    row_count = sum(file_labels.values())
    total_rows += row_count
    combined_labels.update(file_labels)

    print(f"\nValid rows counted: {row_count:,}")
    print(f"Malformed rows: {malformed_rows:,}")
    print(f"Empty labels: {empty_labels:,}")
    print("Full label distribution:")

    for label, count in file_labels.most_common():
        print(f"  {label}: {count:,}")

print("\n" + "=" * 80)
print("COMBINED DATASET SUMMARY")
print(f"Total valid rows: {total_rows:,}")
print("\nCombined label distribution:")

for label, count in combined_labels.most_common():
    percentage = (count / total_rows) * 100 if total_rows else 0
    print(f"  {label}: {count:,} ({percentage:.2f}%)")

print("\nFull dataset inspection complete.")
