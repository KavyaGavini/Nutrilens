"""Append regional dishes and a second burger source to the fixed folds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageOps

LOCAL_DISHES = ("masala_dosa", "idli", "butter_naan", "chapati", "dal_makhani",
                "kadai_paneer", "pav_bhaji", "jalebi", "kulfi", "baked_potato")
FOOD101_DISHES = ("fish_and_chips", "bread_pudding", "greek_salad", "cheesecake")


def fingerprint(path):
    with Image.open(path) as raw:
        pixels = ImageOps.exif_transpose(raw).convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
    return hashlib.sha256(bytes(value // 16 for value in pixels.tobytes())).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("legacy_project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--local-dishes", nargs="*", default=LOCAL_DISHES)
    parser.add_argument("--food101-dishes", nargs="*", default=FOOD101_DISHES)
    parser.add_argument("--skip-extra-burgers", action="store_true")
    args = parser.parse_args()
    new_dishes = (*args.local_dishes, *args.food101_dishes)
    local_sources = tuple(args.local_dishes)
    if not args.skip_extra_burgers:
        local_sources += ("hamburger",)
    root = args.legacy_project.resolve()
    food101 = (root / "data/food-101").resolve()
    multicuisine = root / "data/multicuisine/splits"
    data = json.loads(args.original.read_text())
    classes, folds = data["classes"], data["folds"]
    normalized = [dish.replace("_", "-") for dish in new_dishes]
    if len(set(normalized)) != len(normalized) or set(normalized).intersection(classes):
        parser.error("New categories must be unique and absent from the base manifest")
    classes.extend(normalized)
    prior_burgers = {fingerprint(row["file"]) for rows in folds.values() for row in rows
                     if not args.skip_extra_burgers and row["label"] == classes.index("hamburger") and "file" in row}
    seen = set(prior_burgers)
    added = {fold: Counter() for fold in folds}

    def append(fold, dish, path):
        key = fingerprint(path)
        if key not in seen:
            seen.add(key)
            label = classes.index(dish.replace("_", "-"))
            folds[fold].append({"file": str(path), "label": label})
            added[fold][dish] += 1

    # Reserve validation and test photos before matching against training photos.
    for source_split in ("val", "train"):
        rows = json.loads((multicuisine / f"food_classification_{source_split}.json").read_text())
        grouped = {dish: sorted({row["path"] for row in rows if row["label"] == dish})
                   for dish in local_sources}
        for dish, paths in grouped.items():
            random.Random(91).shuffle(paths)
            if source_split == "train":
                paths = paths[:650]
            for index, path in enumerate(paths):
                fold = "train" if source_split == "train" else ("test" if index % 2 == 0 else "val")
                append(fold, dish, root / path)
    official_train = (food101 / "meta/train.txt").read_text().splitlines()
    official_test = (food101 / "meta/test.txt").read_text().splitlines()
    for dish in args.food101_dishes:
        training = [item for item in official_train if item.startswith(dish + "/")]
        testing = [item for item in official_test if item.startswith(dish + "/")]
        random.Random(91).shuffle(training)
        for fold, items in (("test", testing), ("val", training[:100]), ("train", training[100:])):
            for item in items:
                append(fold, dish, food101 / "images" / f"{item}.jpg")
    assert all(added[fold][dish] for fold in folds for dish in (*local_sources, *args.food101_dishes))
    data["regional_additions"] = added
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2))
    for fold, counts in added.items():
        print(fold, len(folds[fold]), dict(counts))


if __name__ == "__main__":
    main()
