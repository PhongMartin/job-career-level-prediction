"""Thống kê dữ liệu: lưu bảng vào result/table, biểu đồ vào result/images.

Chạy: python explore_data.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from data_utils import load_raw_data, load_clean_data, save_table, save_figure, TARGET

raw = load_raw_data()
df = load_clean_data()

# ---------- BẢNG ----------
# 1. Thông tin tổng quan các cột
overview = pd.DataFrame({
    "so_gia_tri_thieu": raw.isna().sum(),
    "so_gia_tri_khac_nhau": raw.nunique(),
})
save_table(overview, "data_overview.csv")

# 2. Phân bố nhãn career_level
class_dist = df[TARGET].value_counts().to_frame("so_luong")
class_dist["ti_le_%"] = (class_dist["so_luong"] / class_dist["so_luong"].sum() * 100).round(2)
save_table(class_dist, "class_distribution.csv")

# 3. Top location / function / industry
top_location = df["location"].value_counts().head(15).to_frame("so_luong")
top_function = df["function"].value_counts().to_frame("so_luong")
top_industry = df["industry"].value_counts().head(15).to_frame("so_luong")
save_table(top_location, "top_location.csv")
save_table(top_function, "top_function.csv")
save_table(top_industry, "top_industry.csv")

# 4. Độ dài mô tả (số từ) theo career_level
df["desc_length"] = df["description"].str.split().str.len()
desc_stats = df.groupby(TARGET)["desc_length"].describe().round(1)
save_table(desc_stats, "description_length_by_career_level.csv")

# ---------- BIỂU ĐỒ ----------
# 1. Phân bố nhãn
fig, ax = plt.subplots(figsize=(9, 5))
class_dist["so_luong"].sort_values().plot.barh(ax=ax, color="#4C72B0")
for i, v in enumerate(class_dist["so_luong"].sort_values()):
    ax.text(v, i, f" {v}", va="center")
ax.set_title("Phân bố career_level")
ax.set_xlabel("Số lượng")
save_figure(fig, "class_distribution.png")
plt.close(fig)

# 2. Top location
fig, ax = plt.subplots(figsize=(9, 6))
top_location["so_luong"].sort_values().plot.barh(ax=ax, color="#55A868")
ax.set_title("Top 15 location")
ax.set_xlabel("Số lượng")
save_figure(fig, "top_location.png")
plt.close(fig)

# 3. Top function
fig, ax = plt.subplots(figsize=(9, 6))
top_function["so_luong"].sort_values().plot.barh(ax=ax, color="#C44E52")
ax.set_title("Phân bố function")
ax.set_xlabel("Số lượng")
save_figure(fig, "top_function.png")
plt.close(fig)

# 4. Độ dài mô tả theo career_level
fig, ax = plt.subplots(figsize=(10, 6))
order = class_dist.index.tolist()
ax.boxplot([df.loc[df[TARGET] == c, "desc_length"] for c in order],
           tick_labels=order, showfliers=False)
ax.set_title("Độ dài description (số từ) theo career_level")
ax.set_ylabel("Số từ")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
save_figure(fig, "description_length_by_career_level.png")
plt.close(fig)
