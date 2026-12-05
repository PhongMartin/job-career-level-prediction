"""Bước 1: tìm siêu tham số tốt nhất cho từng mô hình bằng RandomizedSearchCV.

Chỉ tìm trên tập TRAIN (tập test không bị đụng tới).
Kết quả: result/best_params.json (dùng cho cross_validate_models.py)
         result/table/tuning_*.csv

Chạy: python tune_hyperparameters.py              (mặc định n_iter=20, gộp nhãn hiếm)
      python tune_hyperparameters.py --n-iter 5   (chạy nhanh để thử)
      python tune_hyperparameters.py --no-merge   (giữ nguyên 6 lớp gốc)
"""
import argparse
import json
import os
import time
import warnings
import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from data_utils import split_data, save_table, RESULT_DIR
from model_config import get_models, get_fit_params, merge_labels, get_tag, SEED, N_SPLITS

parser = argparse.ArgumentParser()
parser.add_argument("--n-iter", type=int, default=20, help="số tổ hợp tham số thử cho mỗi mô hình")
parser.add_argument("--no-merge", action="store_true", help="không gộp nhãn hiếm")
args = parser.parse_args()
merge = not args.no_merge
tag = get_tag(merge)

warnings.filterwarnings("ignore", message=".*least populated class.*")

x_train, x_test, y_train, y_test = split_data()
y_train = merge_labels(y_train, merge)
# XGBoost yêu cầu nhãn dạng số 0..k-1 nên mã hóa nhãn cho tất cả mô hình
label_encoder = LabelEncoder().fit(y_train)
y_train_enc = label_encoder.transform(y_train)
print("Các lớp:", dict(y_train.value_counts()))

# Dữ liệu mất cân bằng -> chấm điểm bằng macro F1 (mọi lớp quan trọng như nhau)
scorer = make_scorer(f1_score, average="macro", zero_division=0)
cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

best_params, summary = {}, []
for name, (pipeline, param_distributions) in get_models().items():
    print(f"\n=== Tuning {name} (n_iter={args.n_iter}, cv={N_SPLITS}) ===")
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=args.n_iter,
        scoring=scorer,
        cv=cv,
        random_state=SEED,
        refit=False,
        n_jobs=1,          # các mô hình bên trong đã tự dùng n_jobs=-1
        verbose=1,
        error_score="raise",
    )
    start = time.time()
    search.fit(x_train, y_train_enc, **get_fit_params(name, y_train_enc))
    elapsed = time.time() - start

    best_params[name] = search.best_params_
    summary.append({"model": name, "best_cv_f1_macro": round(search.best_score_, 4),
                    "tuning_seconds": round(elapsed, 1)})
    print(f"Best f1_macro={search.best_score_:.4f}  params={search.best_params_}")

    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    keep = ["rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time"] + \
           [c for c in results.columns if c.startswith("param_")]
    save_table(results[keep].round(4), f"tuning_{name}{tag}.csv", index=False)

os.makedirs(RESULT_DIR, exist_ok=True)
path = os.path.join(RESULT_DIR, f"best_params{tag}.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(best_params, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(f"\nĐã lưu siêu tham số: {path}")

save_table(pd.DataFrame(summary), f"tuning_summary{tag}.csv", index=False)
