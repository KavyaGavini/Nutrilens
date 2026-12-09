"""Add selected Food-101 dishes while preserving the original image folds."""
import argparse
import json
from pathlib import Path
import random

DISHES = (
    "hamburger", "club_sandwich", "chicken_curry", "samosa",
    "sushi", "ramen", "tacos", "dumplings",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("food101", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.original.read_text())
    for dish in DISHES:
        manifest["classes"].append(dish.replace("_", "-"))
        label = len(manifest["classes"]) - 1
        train = [x for x in (args.food101 / "meta/train.txt").read_text().splitlines() if x.startswith(dish + "/")]
        test = [x for x in (args.food101 / "meta/test.txt").read_text().splitlines() if x.startswith(dish + "/")]
        if len(train) != 750 or len(test) != 250 or set(train) & set(test):
            raise ValueError(f"Unexpected official Food-101 split for {dish}")
        random.Random(91).shuffle(train)
        for fold, entries in (("train", train[100:]), ("val", train[:100]), ("test", test)):
            photos = [args.food101.resolve() / "images" / (item + ".jpg") for item in entries]
            if not all(path.is_file() for path in photos):
                raise FileNotFoundError(f"Missing Food-101 images for {dish}")
            manifest["folds"][fold].extend({"file": str(path), "label": label} for path in photos)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
