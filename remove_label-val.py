import argparse
import json
from pathlib import Path

FIELDS_TO_REMOVE = ("labels", "label", "p(Hallucination)")
DEFAULT_INPUT = Path(r"c:\Users\Admin\MyProject\NCKH\SHROOM_validition-v2\SHROOM_dev-v2\val.model-agnostic.json")
DEFAULT_OUTPUT = Path(r"c:\Users\Admin\MyProject\NCKH\SHROOM_validition-v2\SHROOM_dev-v2\unlabel-val.json")


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def remove_fields(samples):
    if isinstance(samples, list):
        for sample in samples:
            if isinstance(sample, dict):
                for field in FIELDS_TO_REMOVE:
                    sample.pop(field, None)
        return samples

    if isinstance(samples, dict):
        for field in FIELDS_TO_REMOVE:
            samples.pop(field, None)
        return samples

    raise ValueError("Unsupported JSON format")


def save_json(path: Path, data):
    with path.open("w", encoding="utf-8") as file_handle:
        json.dump(data, file_handle, ensure_ascii=False, indent=2)
        file_handle.write("\n")


def main():
    parser = argparse.ArgumentParser(
        description="Remove labels, label, and p(Hallucination) fields from a JSON file while keeping all other content and order unchanged."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input JSON file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON file",
    )
    args = parser.parse_args()

    data = load_json(args.input)
    cleaned_data = remove_fields(data)
    save_json(args.output, cleaned_data)

    print(f"Saved cleaned JSON to: {args.output}")


if __name__ == "__main__":
    main()
