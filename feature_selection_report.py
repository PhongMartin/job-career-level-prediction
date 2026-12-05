"""Báo cáo đặc trưng TRƯỚC và SAU khi chọn lọc (SelectPercentile + chi2) của mô hình trong model/model.pkl.

Quy trình trong pipeline:
  1. Trích đặc trưng : TF-IDF (title, description, industry), One-Hot (location, function)  -> N đặc trưng
  2. Chọn đặc trưng  : chi-squared, giữ lại top X% đặc trưng có điểm chi2 cao nhất           -> K đặc trưng
  3. Phân loại       : đưa K đặc trưng vào mô hình

Chạy main.py trước để có model/model.pkl, sau đó: python feature_selection_report.py

Kết quả: result/table/feature_selection_summary.csv       (số đặc trưng trước/sau theo từng cột)
         result/table/feature_selection_all_features.csv  (mọi đặc trưng + điểm chi2 + được giữ hay không)
         result/table/feature_selection_top30.csv         (30 đặc trưng được giữ có điểm chi2 cao nhất)
         result/images/feature_selection_counts.png, feature_selection_top20_chi2.png
"""
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data_utils import MODEL_PATH, save_table, save_figure

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

preprocessor = model.named_steps["preprocessor"]
selector = model.named_steps["selector"]

# ---------- Lấy thông tin đặc trưng ----------
names = preprocessor.get_feature_names_out()              # dạng "description__python developer"
features = pd.DataFrame({
    "feature": [n.split("__", 1)[1] for n in names],
    "group": [n.split("__", 1)[0] for n in names],         # cột gốc: title, location, ...
    "chi2_score": np.nan_to_num(selector.scores_),
    "p_value": selector.pvalues_,
    "selected": selector.get_support(),
})
# One-Hot đặt tên dạng "function_sales": bỏ phần lặp "function_" cho gọn
features["feature"] = [f[len(g) + 1:] if f.startswith(g + "_") else f for f, g in zip(features["feature"], features["group"])]
features = features.sort_values("chi2_score", ascending=False).reset_index(drop=True)

n_before, n_after = len(features), int(features["selected"].sum())
print(f"Mô hình: {type(model.named_steps['classifier']).__name__}")
print(f"Giữ lại top {selector.percentile}% đặc trưng theo chi2")
print(f"Số đặc trưng TRƯỚC chọn lọc: {n_before}")
print(f"Số đặc trưng SAU chọn lọc  : {n_after}")

# ---------- BẢNG ----------
# 1. Tóm tắt theo từng cột gốc
summary = features.groupby("group").agg(truoc_chon_loc=("feature", "size"), sau_chon_loc=("selected", "sum"))
summary["sau_chon_loc"] = summary["sau_chon_loc"].astype(int)
summary["giu_lai_%"] = (summary["sau_chon_loc"] / summary["truoc_chon_loc"] * 100).round(2)
summary["loai_ky_thuat"] = summary.index.map({
    "title": "TF-IDF", "description": "TF-IDF (1-2 từ)", "industry": "TF-IDF",
    "location": "One-Hot", "function": "One-Hot",
})
summary.loc["TỔNG"] = [n_before, n_after, round(n_after / n_before * 100, 2), ""]
save_table(summary, "feature_selection_summary.csv")
print(summary)

# 2. Toàn bộ đặc trưng kèm điểm chi2 và trạng thái được giữ / bị loại
save_table(features.round({"chi2_score": 4}), "feature_selection_all_features.csv", index=False)

# 3. Top 30 đặc trưng được giữ
top30 = features[features["selected"]].head(30)
save_table(top30.round({"chi2_score": 4}), "feature_selection_top30.csv", index=False)

# ---------- BIỂU ĐỒ ----------
colors = {"title": "#4C72B0", "location": "#55A868", "description": "#C44E52",
          "function": "#8172B2", "industry": "#CCB974"}

# 1. Số đặc trưng trước và sau chọn lọc theo từng cột (trục log vì chênh lệch rất lớn)
body = summary.drop(index="TỔNG")
fig, ax = plt.subplots(figsize=(10, 5.5))
pos = np.arange(len(body))
ax.bar(pos - 0.2, body["truoc_chon_loc"], width=0.4, label="Trước chọn lọc", color="#9AA5B1")
ax.bar(pos + 0.2, body["sau_chon_loc"], width=0.4, label="Sau chọn lọc", color="#4C72B0")
for i, (b, a) in enumerate(zip(body["truoc_chon_loc"], body["sau_chon_loc"])):
    ax.text(i - 0.2, b, f"{b:,}", ha="center", va="bottom", fontsize=9)
    ax.text(i + 0.2, a, f"{a:,}", ha="center", va="bottom", fontsize=9)
ax.set_yscale("log")
ax.set_xticks(pos, body.index)
ax.set_ylabel("Số đặc trưng (thang log)")
ax.set_title(f"Số đặc trưng trước ({n_before:,}) và sau ({n_after:,}) chọn lọc chi2, giữ top {selector.percentile}%")
ax.legend()
save_figure(fig, "feature_selection_counts.png")
plt.close(fig)

# 2. Top 20 đặc trưng được giữ theo điểm chi2
top20 = features[features["selected"]].head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh([f"{g}: {f}" for g, f in zip(top20["group"], top20["feature"])], top20["chi2_score"],
        color=[colors.get(g, "#888888") for g in top20["group"]])
ax.set_xlabel("Điểm chi2 (càng cao càng liên quan tới career_level)")
ax.set_title("Top 20 đặc trưng được giữ lại sau chọn lọc")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
ax.legend(handles, colors.keys(), title="Cột gốc", loc="lower right")
save_figure(fig, "feature_selection_top20_chi2.png")
plt.close(fig)
