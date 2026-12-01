import copy
import csv
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset

from dataset import FAILURE_MULTIPLIER, SEED, prepare_data, print_data_summary
from model import ARCHITECTURES, ConfigurableMLP


EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"
COMPARISON_PATH = RESULT_DIR / "architecture_comparison.csv"
HISTORY_PATH = RESULT_DIR / "training_history.csv"
FINAL_RESULT_PATH = RESULT_DIR / "final_test_results.csv"
METADATA_PATH = RESULT_DIR / "selected_model.json"
FINAL_MODEL_PATH = MODEL_DIR / "best_model_smote_seed42.pth"
SCALER_PATH = MODEL_DIR / "scaler_smote_seed42.joblib"


def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model, features, labels, device):
    model.eval()
    with torch.no_grad():
        outputs = model(features.to(device))
        predictions = torch.argmax(outputs, dim=1).cpu().numpy()
    y_true = labels.numpy()
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train_candidate(name, hidden_sizes, data, device):
    reset_seed()
    model = ConfigurableMLP(hidden_sizes).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    train_dataset = TensorDataset(data.X_train_tensor, data.Y_train_tensor)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_epoch = 0
    best_val_metrics = None
    best_state = None
    history = []
    started = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_batch)

        train_loss = total_loss / len(train_dataset)
        validation_metrics = evaluate(
            model,
            data.X_val_tensor,
            data.Y_val_tensor,
            device,
        )
        history.append(
            {
                "model": name,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_precision": validation_metrics["precision"],
                "validation_recall": validation_metrics["recall"],
                "validation_f1": validation_metrics["f1"],
            }
        )

        if best_val_metrics is None or validation_metrics["f1"] > best_val_metrics["f1"]:
            best_epoch = epoch
            best_val_metrics = validation_metrics
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"{name}: epoch {epoch:3d}/{EPOCHS}, "
                f"loss={train_loss:.4f}, "
                f"validation_f1={validation_metrics['f1']:.4f}",
                flush=True,
            )

    summary = {
        "model": name,
        "hidden_sizes": "-".join(str(value) for value in hidden_sizes),
        "parameters": parameter_count,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_metrics["accuracy"],
        "best_validation_precision": best_val_metrics["precision"],
        "best_validation_recall": best_val_metrics["recall"],
        "best_validation_f1": best_val_metrics["f1"],
        "seconds": time.perf_counter() - started,
    }
    return summary, history, best_state


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)

    data = prepare_data()
    print_data_summary(data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    summaries = []
    histories = []
    states = {}
    for name, hidden_sizes in ARCHITECTURES.items():
        print(f"\nStarting {name}: {hidden_sizes}", flush=True)
        summary, history, state = train_candidate(
            name,
            hidden_sizes,
            data,
            device,
        )
        summaries.append(summary)
        histories.extend(history)
        states[name] = state

    selected = max(
        summaries,
        key=lambda row: (row["best_validation_f1"], -row["parameters"]),
    )
    selected_name = selected["model"]
    selected_hidden_sizes = ARCHITECTURES[selected_name]
    selected_model = ConfigurableMLP(selected_hidden_sizes).to(device)
    selected_model.load_state_dict(states[selected_name])
    final_test_metrics = evaluate(
        selected_model,
        data.X_test_tensor,
        data.Y_test_tensor,
        device,
    )

    torch.save(states[selected_name], FINAL_MODEL_PATH)
    joblib.dump(data.scaler, SCALER_PATH)
    write_csv(COMPARISON_PATH, summaries)
    write_csv(HISTORY_PATH, histories)

    final_row = {
        "selected_model": selected_name,
        "hidden_sizes": "-".join(str(value) for value in selected_hidden_sizes),
        "selection_metric": "validation_f1",
        "best_epoch": selected["best_epoch"],
        "best_validation_f1": selected["best_validation_f1"],
        "test_accuracy": final_test_metrics["accuracy"],
        "test_precision": final_test_metrics["precision"],
        "test_recall": final_test_metrics["recall"],
        "test_f1": final_test_metrics["f1"],
        "tn": final_test_metrics["tn"],
        "fp": final_test_metrics["fp"],
        "fn": final_test_metrics["fn"],
        "tp": final_test_metrics["tp"],
        "training_failure_multiplier": FAILURE_MULTIPLIER,
        "original_training_normal": data.train_original_counts[0],
        "original_training_failure": data.train_original_counts[1],
        "smote_training_normal": data.train_smote_counts[0],
        "smote_training_failure": data.train_smote_counts[1],
        "validation_normal": data.validation_counts[0],
        "validation_failure": data.validation_counts[1],
        "test_normal": data.test_counts[0],
        "test_failure": data.test_counts[1],
    }
    write_csv(FINAL_RESULT_PATH, [final_row])

    metadata = {
        "selected_model": selected_name,
        "hidden_sizes": selected_hidden_sizes,
        "seed": SEED,
        "failure_multiplier": FAILURE_MULTIPLIER,
        "checkpoint": str(FINAL_MODEL_PATH.relative_to(PROJECT_ROOT)),
        "scaler": str(SCALER_PATH.relative_to(PROJECT_ROOT)),
        "selection_rule": "highest validation F1; smaller network wins a tie",
        "test_evaluations_after_selection": 1,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n===== MODEL SELECTION =====")
    for row in summaries:
        print(
            f"{row['model']:>8} | hidden={row['hidden_sizes']:<11} | "
            f"best_epoch={row['best_epoch']:>3} | "
            f"validation_f1={row['best_validation_f1']:.4f}"
        )
    print(f"Selected model: {selected_name} {selected_hidden_sizes}")
    print("\n===== UNTOUCHED TEST SET =====")
    for key, value in final_test_metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
