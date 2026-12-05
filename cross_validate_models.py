"""Bước 2: cross-validation cho các mô hình với siêu tham số đã tìm ở bước 1.

Cần chạy tune_hyperparameters.py trước (để có result/best_params.json).
CV (RepeatedStratifiedKFold) chạy trên tập TRAIN; sau đó fit lại trên toàn bộ train
và đo trên tập TEST .

Chạy: python cross_validate_models.py            (gộp nhãn hiếm)
      python cross_validate_models.py --no-merge (giữ nguyên 6 lớp gốc, để đối chiếu)
"""
import argparse
import json
import os
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder
from data_utils import split_data, save_table, save_figure, RESULT_DIR
from model_config import (get_models, get_fit_params, merge_labels, get_tag,
                          SEED, N_SPLITS, N_REPEATS)

parser = argparse.ArgumentParser()
parser.add_argument("--no-merge", action="store_true", help="không gộp nhãn hiếm")
parser.add_argument("--repeats", type=int, default=N_REPEATS, help="số lần lặp CV")
args = parser.parse_args()
merge = not args.no_merge
tag = get_tag(merge)

warnings.filterwarnings("ignore", message=".*least populated class.*")

params_path = os.path.join(RESULT_DIR, f"best_params{tag}.json")
if not os.path.exists(params_path):
    raise SystemExit(f"Chưa có {params_path} -> chạy tune_hyperparameters.py trước"
                     f"{' --no-merge' if not merge else ''}.")
with open(params_path, encoding="utf-8") as f:
    best_params = json.load(f)

x_train, x_test, y_train, y_test = split_data()
y_train, y_test = merge_labels(y_train, merge), merge_labels(y_test, merge)
label_encoder = LabelEncoder().fit(y_train)
y_train_enc = label_encoder.transform(y_train)
y_test_enc = label_encoder.transform(y_test)

scoring = {
    "accuracy": make_scorer(accuracy_score),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "f1_weighted": make_scorer(f1_score, average="weighted", zero_division=0),
}
cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=args.repeats, random_state=SEED)
n_folds = N_SPLITS * args.repeats

fold_rows, summary_rows = [], []
for name, (pipeline, _) in get_models().items():
    if name not in best_params:
        print(f"Bỏ qua {name}: chưa có siêu tham số trong {params_path}")
        continue
    print(f"\n=== Cross-validation {name} ({N_SPLITS} fold x {args.repeats} lần) ===")
    model = clone(pipeline).set_params(**best_params[name])
    fit_params = get_fit_params(name, y_train_enc)
    scores = cross_validate(model, x_train, y_train_enc, cv=cv, scoring=scoring,
                            params=fit_params, n_jobs=1)

    for i in range(n_folds):
        fold_rows.append({"model": name, "fold": i + 1,
                          **{m: scores[f"test_{m}"][i] for m in scoring}})

    # Fit lại trên toàn bộ train, đo trên tập test
    model.fit(x_train, y_train_enc, **fit_params)
    y_pred = model.predict(x_test)
    row = {"model": name}
    for m in scoring:
        row[f"cv_{m}_mean"] = scores[f"test_{m}"].mean()
        row[f"cv_{m}_std"] = scores[f"test_{m}"].std()
    row["test_accuracy"] = accuracy_score(y_test_enc, y_pred)
    row["test_f1_macro"] = f1_score(y_test_enc, y_pred, average="macro", zero_division=0)
    row["test_f1_weighted"] = f1_score(y_test_enc, y_pred, average="weighted", zero_division=0)
    summary_rows.append(row)
    print({k: round(float(v), 4) for k, v in row.items() if k != "model"})

folds = pd.DataFrame(fold_rows)
summary = pd.DataFrame(summary_rows).set_index("model").round(4)
save_table(folds.round(4), f"cv_scores_per_fold{tag}.csv", index=False)
save_table(summary, f"cv_summary{tag}.csv")

# ---------- BIỂU ĐỒ ----------
names = summary.index.tolist()
title_tag = "" if merge else " (6 lớp gốc)"

# 1. Boxplot macro F1 qua các fold
fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot([folds.loc[folds["model"] == n, "f1_macro"] for n in names], tick_labels=names)
ax.set_title(f"Cross-validation ({N_SPLITS}-fold x {args.repeats}): macro F1{title_tag}")
ax.set_ylabel("macro F1")
save_figure(fig, f"cv_f1_macro_boxplot{tag}.png")
plt.close(fig)

# 2. So sánh trung bình CV (kèm độ lệch chuẩn) và điểm trên tập test
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, metric, title in [(axes[0], "accuracy", "Accuracy"), (axes[1], "f1_macro", "macro F1")]:
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], summary[f"cv_{metric}_mean"], width=0.4,
           yerr=summary[f"cv_{metric}_std"], capsize=4, label="CV (mean ± std)")
    ax.bar([i + 0.2 for i in x], summary[f"test_{metric}"], width=0.4, label="Test")
    ax.set_xticks(list(x), names, rotation=20)
    ax.set_ylim(0, 1)
    ax.set_title(f"{title}{title_tag}")
    ax.legend()
save_figure(fig, f"cv_summary_bar{tag}.png")
plt.close(fig)
