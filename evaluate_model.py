"""Đánh giá model.pkl (do main.py tạo ra): lưu bảng + biểu đồ kết quả.

Chạy main.py trước để có model/model.pkl, sau đó: python evaluate_model.py
"""
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from data_utils import MODEL_PATH, split_data, save_table, save_figure
from model_config import merge_labels

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

_, x_test, _, y_test = split_data()   # cùng random_state với main.py
y_test = merge_labels(y_test)         # main.py huấn luyện trên nhãn đã gộp
y_pred = model.predict(x_test)
labels = sorted(y_test.unique())

# ---------- BẢNG ----------
report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True, zero_division=0)).T.round(3)
save_table(report, "classification_report.csv")

cm = confusion_matrix(y_test, y_pred, labels=labels)
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
save_table(cm_df, "confusion_matrix.csv")

# ---------- BIỂU ĐỒ ----------
# 1. Confusion matrix (số lượng và chuẩn hóa theo hàng, mỗi loại một ảnh)
cm_norm = cm / cm.sum(axis=1, keepdims=True)
for data, title, fmt, file_name in [
    (cm, "Confusion matrix (số lượng)", "d", "confusion_matrix.png"),
    (cm_norm, "Confusion matrix (chuẩn hóa theo hàng)", ".2f", "confusion_matrix_normalized.png"),
]:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                    color="white" if data[i, j] > data.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save_figure(fig, file_name)
    plt.close(fig)

# 2. Precision / recall / f1 theo lớp
metrics = report.loc[labels, ["precision", "recall", "f1-score"]]
fig, ax = plt.subplots(figsize=(11, 6))
metrics.plot.bar(ax=ax)
ax.set_ylim(0, 1)
ax.set_title("Precision / Recall / F1 theo từng lớp")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
save_figure(fig, "metrics_per_class.png")
plt.close(fig)
