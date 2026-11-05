#!/usr/bin/env python3
"""Write a calibration JSONL and images from public Cauldron subsets.

Example:
    python scripts/prepare_cauldron.py --questions 8000 --output data/cauldron
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

REVISION = "c1b5218f2ac7b8455e9ad5649aa45ea8da52e769"
# These subsets store their images inside the dataset.
SUBSETS = ("vqav2", "visual7w", "tallyqa")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, default=8000)
    parser.add_argument("--subsets", default=",".join(SUBSETS))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    subsets = args.subsets.split(",")
    root = Path(args.output)
    (root / "images").mkdir(parents=True, exist_ok=True)
    per_subset = args.questions // len(subsets) + 1
    written = 0
    with open(root / "questions.jsonl", "w") as output:
        for subset in subsets:
            files = f"hf://datasets/HuggingFaceM4/the_cauldron@{REVISION}/{subset}/train/*.parquet"
            dataset = load_dataset("parquet", data_files=files, split="train", streaming=True)
            taken = 0
            for row in dataset.shuffle(seed=0, buffer_size=2000):
                if taken >= per_subset or written >= args.questions:
                    break
                images, texts = row.get("images") or [], row.get("texts") or []
                if len(images) != 1 or not texts or images[0] is None:
                    continue
                name = f"images/{subset}_{taken:06d}.jpg"
                images[0].convert("RGB").save(root / name, quality=95)
                output.write(json.dumps({"id": f"{subset}-{taken}", "image": name, "question": texts[0]["user"]}, ensure_ascii=False) + "\n")
                taken += 1
                written += 1
            print(f"{subset}: {taken} questions", flush=True)
    print(f"Wrote {written} questions to {root / 'questions.jsonl'}")


if __name__ == "__main__":
    main()
