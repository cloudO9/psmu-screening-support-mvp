from pathlib import Path
import json
import copy
import random

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from tabm import TabM


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }


def main():
    set_seed(42)

    project_root = Path(__file__).resolve().parents[3]

    train_path = project_root / "data" / "processed" / "shared_splits" / "train.csv"
    val_path = project_root / "data" / "processed" / "shared_splits" / "validation.csv"
    test_path = project_root / "data" / "processed" / "shared_splits" / "test.csv"

    output_dir = project_root / "outputs" / "models" / "tabm_combined"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    feature_cols = [
        "C37_weekday_sum",
        "C37_weekend_sum",
        "Weekly_SNS_time2",
        "SNS_use",
        "Age",
        "Gender",
        "RSES_sum",
        "CESD_sum"
    ]
    target_col = "target_at_risk"

    numeric_cols = [
        "C37_weekday_sum",
        "C37_weekend_sum",
        "Weekly_SNS_time2",
        "SNS_use",
        "Age",
        "RSES_sum",
        "CESD_sum"
    ]
    categorical_cols = ["Gender"]

    print(f"Training set shape: {train_df[feature_cols].shape}")
    print(f"Validation set shape: {val_df[feature_cols].shape}")
    print(f"Test set shape: {test_df[feature_cols].shape}")

    print("\nMissing values in combined features:")
    print(train_df[feature_cols].isna().sum())

    print("\nTraining target distribution:")
    print(train_df[target_col].value_counts().sort_index())

    print("\nValidation target distribution:")
    print(val_df[target_col].value_counts().sort_index())

    print("\nTest target distribution:")
    print(test_df[target_col].value_counts().sort_index())


    numeric_imputer = SimpleImputer(strategy="median")

    X_train_num = numeric_imputer.fit_transform(train_df[numeric_cols])
    X_val_num = numeric_imputer.transform(val_df[numeric_cols])
    X_test_num = numeric_imputer.transform(test_df[numeric_cols])


    train_gender = train_df["Gender"].astype(str).fillna("missing")
    val_gender = val_df["Gender"].astype(str).fillna("missing")
    test_gender = test_df["Gender"].astype(str).fillna("missing")

    train_categories = sorted(train_gender.unique())
    gender_mapping = {cat: idx for idx, cat in enumerate(train_categories)}

    print("\nGender category mapping:")
    print(gender_mapping)

    def map_gender(series, mapping):
        return series.map(lambda x: mapping.get(x, 0)).astype(int)

    X_train_cat = map_gender(train_gender, gender_mapping).to_numpy().reshape(-1, 1)
    X_val_cat = map_gender(val_gender, gender_mapping).to_numpy().reshape(-1, 1)
    X_test_cat = map_gender(test_gender, gender_mapping).to_numpy().reshape(-1, 1)

    cat_cardinalities = [len(gender_mapping)]
    print("\nCategorical cardinalities:")
    print(cat_cardinalities)


    y_train = train_df[target_col].astype(np.float32).to_numpy()
    y_val = val_df[target_col].astype(np.float32).to_numpy()
    y_test = test_df[target_col].astype(np.float32).to_numpy()


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    X_train_num_t = torch.tensor(X_train_num, dtype=torch.float32, device=device)
    X_val_num_t = torch.tensor(X_val_num, dtype=torch.float32, device=device)
    X_test_num_t = torch.tensor(X_test_num, dtype=torch.float32, device=device)

    X_train_cat_t = torch.tensor(X_train_cat, dtype=torch.long, device=device)
    X_val_cat_t = torch.tensor(X_val_cat, dtype=torch.long, device=device)
    X_test_cat_t = torch.tensor(X_test_cat, dtype=torch.long, device=device)

    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32, device=device)


    model = TabM.make(
        n_num_features=X_train_num.shape[1],
        cat_cardinalities=cat_cardinalities,
        d_out=1,
        k=32
    ).to(device)

    print("\nTabM model created successfully.")
    print("Ensemble size k: 32")


    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    pos_weight_value = negative_count / positive_count
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)

    print(f"\nPositive class weight: {pos_weight_value}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

    best_val_auc = -1.0
    best_epoch = -1
    best_state = None

    patience = 20
    patience_counter = 0
    n_epochs = 200

    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()


        logits = model(X_train_num_t, X_train_cat_t).squeeze(-1)


        y_train_expanded = y_train_t.unsqueeze(1).expand_as(logits)

        loss = criterion(logits, y_train_expanded)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_num_t, X_val_cat_t).squeeze(-1)
            val_probs = torch.sigmoid(val_logits).mean(dim=1).cpu().numpy()

        val_auc = roc_auc_score(y_val, val_probs)

        print(
            f"Epoch {epoch:03d} | "
            f"Train loss: {loss.item():.4f} | "
            f"Validation ROC-AUC: {val_auc:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("\nEarly stopping triggered.")
            break

    print(f"\nBest validation ROC-AUC: {best_val_auc:.4f}")
    print(f"Best epoch: {best_epoch}")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_logits = model(X_val_num_t, X_val_cat_t).squeeze(-1)
        val_probs = torch.sigmoid(val_logits).mean(dim=1).cpu().numpy()
        val_preds = (val_probs >= 0.5).astype(int)

        test_logits = model(X_test_num_t, X_test_cat_t).squeeze(-1)
        test_probs = torch.sigmoid(test_logits).mean(dim=1).cpu().numpy()
        test_preds = (test_probs >= 0.5).astype(int)

    val_metrics = evaluate_metrics(y_val, val_preds, val_probs)
    test_metrics = evaluate_metrics(y_test, test_preds, test_probs)

    print("\nValidation results:")
    print(json.dumps(val_metrics, indent=4))

    print("\nTest results:")
    print(json.dumps(test_metrics, indent=4))

    metrics = {
        "feature_group": "combined",
        "model": "tabm",
        "best_validation_roc_auc": float(best_val_auc),
        "best_epoch": int(best_epoch),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics
    }

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    val_predictions_df = val_df.copy()
    val_predictions_df["predicted_probability"] = val_probs
    val_predictions_df["predicted_class"] = val_preds
    val_predictions_df.to_csv(output_dir / "validation_predictions.csv", index=False)

    test_predictions_df = test_df.copy()
    test_predictions_df["predicted_probability"] = test_probs
    test_predictions_df["predicted_class"] = test_preds
    test_predictions_df.to_csv(output_dir / "test_predictions.csv", index=False)

    torch.save(model.state_dict(), output_dir / "model.pt")
    joblib.dump(numeric_imputer, output_dir / "numeric_imputer.joblib")

    with open(output_dir / "training_summary.txt", "w") as f:
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Best validation ROC-AUC: {best_val_auc:.6f}\n")
        f.write(f"Positive class weight: {pos_weight_value:.6f}\n")
        f.write(f"Gender mapping: {gender_mapping}\n")

    print(f"\nSaved outputs in: {output_dir}")


if __name__ == "__main__":
    main()