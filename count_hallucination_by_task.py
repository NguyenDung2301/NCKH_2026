## Kiểm tra mức độ phân bổ Not Hallucination và Hallucination trong tập dữ liệu theo task

import argparse
import json
from collections import defaultdict
from pathlib import Path


def normalize_label(label: str) -> str:
    text = (label or "").strip().lower()
    if text == "hallucination":
        return "Hallucination"
    if text == "not hallucination":
        return "Not Hallucination"
    return "Other"


def count_by_task(data):
    stats = defaultdict(lambda: {"Hallucination": 0, "Not Hallucination": 0, "Other": 0, "Total": 0})

    for item in data:
        task = item.get("task", "Unknown")
        label = normalize_label(item.get("label", ""))

        stats[task][label] += 1
        stats[task]["Total"] += 1

    return stats


def print_stats(stats, model_name="Unknown"):
    # Print model name header
    print(f"Model: {model_name}")
    
    header = f"{'Task':<10} {'Hallucination':>15} {'Not Hallucination':>20} {' % Hallucination':>18} {'Total':>10}"
    print(header)
    print("-" * len(header))

    # Calculate totals
    total_hallucination = 0
    total_not_hallucination = 0
    total_all = 0

    for task in sorted(stats.keys()):
        row = stats[task]
        halluc_ratio = (row['Hallucination'] / row['Total'] * 100) if row['Total'] > 0 else 0
        print(
            f"{task:<10} {row['Hallucination']:>15} {row['Not Hallucination']:>20} {halluc_ratio:>17.2f}% {row['Total']:>10}"
        )
        total_hallucination += row['Hallucination']
        total_not_hallucination += row['Not Hallucination']
        total_all += row['Total']

    # Print separator and total row
    print("-" * len(header))
    overall_halluc_ratio = (total_hallucination / total_all * 100) if total_all > 0 else 0
    print(
        f"{'TOTAL':<10} {total_hallucination:>15} {total_not_hallucination:>20} {overall_halluc_ratio:>17.2f}% {total_all:>10}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Thong ke so mau Hallucination va Not Hallucination theo tung task trong file JSON."
    )
    parser.add_argument(
        "json_path",
        nargs="?",
        default="model-vectara.train-agnostic.json", #đổi tên file cần kiểm tra ở đây
    )

    args = parser.parse_args()
    json_file = Path(args.json_path)

    if not json_file.exists():
        raise FileNotFoundError(f"Khong tim thay file: {json_file}")

    with json_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Dinh dang JSON khong hop le: du lieu goc phai la mot list cac mau.")

    stats = count_by_task(data)
    # Extract model name from filename
    model_name = json_file.stem  # Gets filename without extension
    print_stats(stats, model_name)


if __name__ == "__main__":
    main()
