"""Calibrate requested class decisions on validation before checking test images."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train import FoodPhotos, evaluate, make_model

FOCUS = ("hamburger", "milk", "salad-leaf-salad-green", "mixed-salad-chopped-without-sauce")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run / "folds.json").read_text())
    path = args.run / "efficientnet_b0.pth"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    labels = checkpoint["classes"]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(4)
    model = make_model(checkpoint["architecture"], len(labels), False).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])

    def loader(split):
        return DataLoader(FoodPhotos(args.archive, manifest["folds"][split], False),
                          batch_size=40, num_workers=2)

    with torch.inference_mode():
        outputs = [(model(images.to(device)).cpu(), targets) for images, targets in loader("val")]
    logits = torch.cat([scores for scores, _ in outputs])
    targets = torch.cat([targets for _, targets in outputs])
    focus = [labels.index(label) for label in FOCUS]
    shifts = torch.zeros(len(labels))

    def score(shift):
        guesses = (logits + shift).argmax(1)
        matrix = torch.bincount(targets * len(labels) + guesses, minlength=len(labels)**2)
        matrix = matrix.reshape(len(labels), len(labels))
        f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
        return float(f1[focus].mean() + f1.mean())

    before = score(shifts)
    for index in focus:
        original = shifts[index].item()
        best = original
        best_score = score(shifts)
        for delta in (0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0, 1.25, -1.25):
            shifts[index] = delta
            candidate = score(shifts)
            if candidate > best_score + 1e-7:
                best, best_score = delta, candidate
        shifts[index] = best

    with torch.no_grad():
        model.classifier[-1].bias.add_(shifts.to(device))
    test = evaluate(model, loader("test"), device, len(labels))
    checkpoint["state_dict"] = {key: tensor.cpu() for key, tensor in model.state_dict().items()}
    torch.save(checkpoint, args.run / "efficientnet_b0_calibrated.pth")
    report = {"validation_score_before": before, "validation_score_after": score(shifts),
              "shifts": {label: shifts[labels.index(label)].item() for label in FOCUS}, "test": test}
    (args.run / "calibration.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "test"})


if __name__ == "__main__":
    main()
