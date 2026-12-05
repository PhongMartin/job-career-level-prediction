"""Top đặc trưng quan trọng nhất của mô hình tốt nhất trong model/model.pkl.

Chạy main.py trước để có model/model.pkl, sau đó: python feature_importance.py
"""
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from data_utils import MODEL_PATH, save_table, save_figure

TOP_N = 20

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

feature_names = model.named_steps["preprocessor"].get_feature_names_out()
selected = model.named_steps["selector"].get_support()
feature_names = feature_names[selected]
classifier = model.named_steps["classifier"]
if hasattr(classifier, "feature_importances_"):      # RandomForest, XGBoost, LightGBM
    importances = classifier.feature_importances_
else:                                                # LogisticRegression: độ lớn trung bình của hệ số
    importances = abs(classifier.coef_).mean(axis=0)

fi = pd.Series(importances, index=feature_names, name="importance").sort_values(ascending=False)
top = fi.head(TOP_N).to_frame()
save_table(top, "feature_importance_top20.csv")

fig, ax = plt.subplots(figsize=(9, 7))
top["importance"].sort_values().plot.barh(ax=ax, color="#8172B2")
ax.set_title(f"Top {TOP_N} đặc trưng quan trọng ({type(classifier).__name__})")
ax.set_xlabel("Importance")
save_figure(fig, "feature_importance_top20.png")
plt.close(fig)
