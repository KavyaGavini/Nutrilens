"""Use the original classifier to refine scores within the existing labels."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from train import FoodPhotos, evaluate, make_model


def combine_logits(previous, expanded, weight):
    count = previous.shape[1]
    probabilities = expanded.softmax(dim=1)
    current = probabilities[:, :count]
    old = current * (1 - weight) + previous.softmax(dim=1) * current.sum(dim=1, keepdim=True) * weight
    return torch.cat((old, probabilities[:, count:]), dim=1).clamp_min(1e-12).log()


class RegionalBlend(nn.Module):
    def __init__(self, previous, expanded, weight):
        super().__init__()
        self.previous = previous
        self.expanded = expanded
        self.weight = weight

    def forward(self, image):
        return combine_logits(self.previous(image), self.expanded(image), self.weight)


def load(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    labels = checkpoint["classes"]
    model = make_model(checkpoint["architecture"], len(labels), False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--prior-inner", type=Path)
    parser.add_argument("--prior-inner-weight", type=float, default=.25)
    args = parser.parse_args()
    manifest = json.loads((args.run / "folds.json").read_text())
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(4)
    previous, old_labels = load(args.previous, device)
    if args.prior_inner:
        inner, inner_labels = load(args.prior_inner, device)
        if old_labels[:len(inner_labels)] != inner_labels:
            parser.error("The inner model must share the original label order")
        previous = RegionalBlend(inner, previous, args.prior_inner_weight).eval()
    expanded, labels = load(args.run / "efficientnet_b0.pth", device)
    assert labels[:len(old_labels)] == old_labels

    def loader(fold):
        return DataLoader(FoodPhotos(args.archive, manifest["folds"][fold], False),
                          batch_size=48, num_workers=2)

    with torch.inference_mode():
        batches = [(previous(images.to(device)).cpu(), expanded(images.to(device)).cpu(), targets)
                   for images, targets in loader("val")]
    targets = torch.cat([targets for _, _, targets in batches])
    old_logits = torch.cat([scores for scores, _, _ in batches])
    new_logits = torch.cat([scores for _, scores, _ in batches])
    focus = [labels.index(label) for label in
             ("hamburger", "milk", "salad-leaf-salad-green", "mixed-salad-chopped-without-sauce")]

    def score(weight):
        guesses = combine_logits(old_logits, new_logits, weight).argmax(1)
        matrix = torch.bincount(targets * len(labels) + guesses, minlength=len(labels)**2)
        matrix = matrix.reshape(len(labels), len(labels))
        f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
        return float(f1[focus].mean() + f1.mean())

    scores = {weight: score(weight) for weight in (0, .25, .5, .75, .9, 1)}
    best = max(scores, key=scores.get)
    blend = RegionalBlend(previous, expanded, best)
    test = evaluate(blend, loader("test"), device, len(labels))
    result = {"weight": best, "validation_scores": scores, "test": test}
    (args.run / "blend.json").write_text(json.dumps(result, indent=2))
    print("Validation weights:", scores, "selected:", best)


if __name__ == "__main__":
    main()
