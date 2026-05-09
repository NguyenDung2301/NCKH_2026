## Kiểm tra mức độ trùng/không trùng giữa label và fake_label trong tập dữ liệu model-vectara-and-selfcheck.test-agnostic.json

import argparse
import json
from pathlib import Path


def normalize_label(value):
    if value is None:
        return ""
    return str(value).strip()


def pct(part, whole):
    if whole == 0:
        return 0.0
    return round(part * 100.0 / whole, 2)


def load_samples(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data["data"]
    if isinstance(data, dict):
        return [data]
    raise ValueError("Unsupported JSON format")


def main():
    parser = argparse.ArgumentParser(
        description="Thong ke muc do trung/khong trung giua label va fake_label"
    )
    parser.add_argument(
        "--input",
        default="model.test-agnostic.json",
        help="Duong dan file JSON dau vao",
    )
    args = parser.parse_args()

    samples = load_samples(args.input)

    hall = "Hallucination"
    not_hall = "Not Hallucination"

    hh = 0  # label=Hallucination, fake_label=Hallucination
    nn = 0  # label=Not Hallucination, fake_label=Not Hallucination
    hn = 0  # label=Hallucination, fake_label=Not Hallucination
    nh = 0  # label=Not Hallucination, fake_label=Hallucination

    for item in samples:
        label = normalize_label(item.get("label"))
        fake_label = normalize_label(item.get("fake_label"))

        if label == hall and fake_label == hall:
            hh += 1
        elif label == not_hall and fake_label == not_hall:
            nn += 1
        elif label == hall and fake_label == not_hall:
            hn += 1
        elif label == not_hall and fake_label == hall:
            nh += 1

    total = len(samples)
    matched_total = hh + nn
    mismatched_total = hn + nh

    report = {
        "input_file": args.input,
        "total_samples": total,
        "matched": {
            "count": matched_total,
            "Hallucination": {"count": hh, "percent_in_matched": pct(hh, matched_total)},
            "Not Hallucination": {
                "count": nn,
                "percent_in_matched": pct(nn, matched_total),
            },
            "percent_of_total": pct(matched_total, total),
        },
        "mismatched": {
            "count": mismatched_total,
            "Hallucination": {
                "count": hn,
                "percent_in_mismatched": pct(hn, mismatched_total),
                "definition": "label=Hallucination, fake_label=Not Hallucination",
            },
            "Not Hallucination": {
                "count": nh,
                "percent_in_mismatched": pct(nh, mismatched_total),
                "definition": "label=Not Hallucination, fake_label=Hallucination",
            },
            "percent_of_total": pct(mismatched_total, total),
        },
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
