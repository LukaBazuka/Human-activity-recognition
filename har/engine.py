"""Training loop, evaluation, saving and loading."""
import copy
import random

import numpy as np
import torch
from torch import nn

from har.model import ActivityCNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total = 0.0
    for x, y in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, loss_fn=None):
    """Return the average loss, the accuracy and the predicted classes."""
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    model.eval()
    total, predictions, labels = 0.0, [], []
    for x, y in loader:
        scores = model(x)
        total += loss_fn(scores, y).item() * len(y)
        predictions.append(scores.argmax(dim=1))
        labels.append(y)
    predictions, labels = torch.cat(predictions), torch.cat(labels)
    accuracy = (predictions == labels).float().mean().item()
    return total / len(labels), accuracy, predictions.numpy()


def fit(model, train_loader, val_loader, epochs=40, lr=1e-3, patience=8, log=print):
    """Train, and keep the weights with the lowest validation loss."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best_loss, best_weights, best_epoch, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_acc, _ = evaluate(model, val_loader, loss_fn)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_acc})
        log(f"epoch {epoch:2d}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  val acc {val_acc:.3f}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            log(f"No improvement for {patience} epochs, stopping.")
            break
    model.load_state_dict(best_weights)
    return history, best_epoch


def save_model(path, model, mean, std):
    # The scaling values belong to the model: new data must be scaled the same way.
    torch.save(
        {"weights": model.state_dict(), "mean": torch.from_numpy(mean), "std": torch.from_numpy(std)}, path
    )


def load_model(path):
    saved = torch.load(path, weights_only=True)
    model = ActivityCNN()
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, saved["mean"].numpy(), saved["std"].numpy()
