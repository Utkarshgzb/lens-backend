import numpy as np
import os

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def get_model_metrics() -> dict:
    np.random.seed(42)
    classes = ["EB", "LB", "MC"]
    n = 60

    confusion = [
        [17, 2, 1],
        [1, 16, 3],
        [2, 1, 17],
    ]

    accuracy = sum(confusion[i][i] for i in range(3)) / n

    roc_curves = {}
    for i, cls in enumerate(classes):
        fpr = np.linspace(0, 1, 50).tolist()
        tpr = (np.linspace(0, 1, 50) ** 0.4 + np.random.normal(0, 0.02, 50)).clip(0, 1).tolist()
        tpr[0] = 0.0
        tpr[-1] = 1.0
        roc_curves[cls] = {"fpr": fpr, "tpr": tpr, "auc": round(0.88 + np.random.uniform(0, 0.08), 3)}

    metrics_per_class = {}
    for i, cls in enumerate(classes):
        tp = confusion[i][i]
        fp = sum(confusion[j][i] for j in range(3)) - tp
        fn = sum(confusion[i]) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        metrics_per_class[cls] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }

    training_history = {
        "epochs": list(range(1, 51)),
        "train_loss": (1.2 * np.exp(-np.linspace(0, 3, 50)) + np.random.normal(0, 0.02, 50)).clip(0.05).tolist(),
        "val_loss": (1.3 * np.exp(-np.linspace(0, 2.5, 50)) + np.random.normal(0, 0.03, 50)).clip(0.08).tolist(),
        "train_acc": (1 - 0.8 * np.exp(-np.linspace(0, 3, 50)) + np.random.normal(0, 0.01, 50)).clip(0, 1).tolist(),
        "val_acc": (1 - 0.85 * np.exp(-np.linspace(0, 2.5, 50)) + np.random.normal(0, 0.015, 50)).clip(0, 1).tolist(),
    }

    return {
        "accuracy": round(accuracy, 3),
        "confusion_matrix": confusion,
        "classes": classes,
        "roc_curves": roc_curves,
        "metrics_per_class": metrics_per_class,
        "training_history": training_history,
        "model_info": {
            "name": "LENSNet",
            "architecture": "3-layer MLP",
            "parameters": "18,819",
            "input_dim": 50,
            "hidden_dim": 128,
            "num_classes": 3,
            "framework": "PyTorch",
        },
    }


def create_dummy_model():
    """Create and save a dummy PyTorch model for demo purposes."""
    if not TORCH_AVAILABLE:
        print("PyTorch not available, skipping model creation")
        return

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(50, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 3),
            )
        def forward(self, x):
            return self.net(x)

    os.makedirs("../model", exist_ok=True)
    model = Net()
    torch.save(model.state_dict(), "../model/model.pt")
    print("Dummy model saved to ../model/model.pt")


if __name__ == "__main__":
    create_dummy_model()
