"""Train the network. The test set is not used here."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from har.baseline import summary_features, train_baseline
from har.data import channel_stats, load_part, split_by_person, to_dataset
from har.engine import evaluate, fit, save_model, set_seed
from har.model import ActivityCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="models/cnn.pt")
    args = parser.parse_args()

    set_seed(args.seed)
    (x_train, y_train), (x_val, y_val) = split_by_person(*load_part("train"))
    mean, std = channel_stats(x_train)
    print(f"{len(y_train)} training windows, {len(y_val)} validation windows")

    baseline = train_baseline(x_train, y_train)
    print(f"Baseline validation accuracy: {baseline.score(summary_features(x_val), y_val):.3f}")

    train_loader = DataLoader(to_dataset(x_train, y_train, mean, std), batch_size=64, shuffle=True)
    val_loader = DataLoader(to_dataset(x_val, y_val, mean, std), batch_size=256)
    model = ActivityCNN()
    print(f"CNN parameters: {sum(p.numel() for p in model.parameters())}")
    history, best_epoch = fit(model, train_loader, val_loader, epochs=args.epochs)
    print(f"Best epoch {best_epoch}, validation accuracy {evaluate(model, val_loader)[1]:.3f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_model(output, model, mean, std)
    output.with_suffix(".history.json").write_text(json.dumps(history, indent=1))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
