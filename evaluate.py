"""Measure the saved model on the 9 test people, none of whom were used in training."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from torch.utils.data import DataLoader

from har.baseline import summary_features, train_baseline
from har.data import ACTIVITIES, load_part, split_by_person, to_dataset
from har.engine import evaluate, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/cnn.pt")
    args = parser.parse_args()

    x_test, y_test, people = load_part("test")
    model, mean, std = load_model(args.model)
    _, accuracy, predicted = evaluate(model, DataLoader(to_dataset(x_test, y_test, mean, std), batch_size=256))

    (x_train, y_train), _ = split_by_person(*load_part("train"))
    baseline = train_baseline(x_train, y_train).predict(summary_features(x_test))

    print(f"Test windows: {len(y_test)}, test people: {len(set(people))}")
    print(f"Baseline  accuracy {(baseline == y_test).mean():.3f}  macro F1 {f1_score(y_test, baseline, average='macro'):.3f}")
    print(f"CNN       accuracy {accuracy:.3f}  macro F1 {f1_score(y_test, predicted, average='macro'):.3f}\n")
    print(classification_report(y_test, predicted, target_names=ACTIVITIES, digits=3))
    print("CNN accuracy per person:")
    for person in sorted(set(people)):
        mask = people == person
        print(f"  person {person:2d}: {(predicted[mask] == y_test[mask]).mean():.3f}")

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predicted, display_labels=ACTIVITIES, cmap="Blues", colorbar=False, xticks_rotation=35, ax=ax
    )
    ax.set_title("Test set: 9 people not seen in training")
    fig.tight_layout()
    Path("results").mkdir(exist_ok=True)
    fig.savefig("results/confusion_matrix.png", dpi=130)
    print("Saved results/confusion_matrix.png")


if __name__ == "__main__":
    main()
