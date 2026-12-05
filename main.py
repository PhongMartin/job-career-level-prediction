import json
import os
import pickle
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
from data_utils import split_data, save_table, MODEL_PATH, RESULT_DIR, TABLE_DIR
from model_config import get_models, get_fit_params, merge_labels, EncodedClassifier

# 1. Đọc dữ liệu, tiền xử lý và chia data train / data test
# (đọc file, bỏ dòng thiếu, rút gọn location, chia 80/20 nằm trong data_utils.py)
x_train, x_test, y_train, y_test = split_data()

# 2. Gộp các nhãn quá hiếm (cách gộp khai báo trong model_config.py) và mã hóa nhãn thành số
y_train = merge_labels(y_train)
y_test = merge_labels(y_test)
label_encoder = LabelEncoder().fit(y_train)
y_train_enc = label_encoder.transform(y_train)

# 3. Đọc kết quả của tune_hyperparameters.py và cross_validate_models.py
params_path = os.path.join(RESULT_DIR, "best_params.json")
cv_path = os.path.join(TABLE_DIR, "cv_summary.csv")
if not (os.path.exists(params_path) and os.path.exists(cv_path)):
    raise SystemExit("Chưa có kết quả tune/cross-validation -> chạy tune_hyperparameters.py "
                     "rồi cross_validate_models.py trước.")
with open(params_path, encoding="utf-8") as file:
    best_params = json.load(file)
cv_summary = pd.read_csv(cv_path, index_col=0)

# 4. Huấn luyện từng mô hình với siêu tham số tốt nhất, xuất classification_report làm dẫn chứng
models, rows = {}, []
for name, (pipeline, _) in get_models().items():
    if name not in best_params or name not in cv_summary.index:
        continue
    model = clone(pipeline).set_params(**best_params[name])
    model.fit(x_train, y_train_enc, **get_fit_params(name, y_train_enc))
    model = EncodedClassifier(model, label_encoder)      # để predict trả về nhãn chữ
    y_pred = model.predict(x_test)

    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred, zero_division=0))
    report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True, zero_division=0)).T
    save_table(report.round(3), f"classification_report_{name}.csv")

    models[name] = model
    rows.append({
        "model": name,
        "cv_f1_macro": cv_summary.loc[name, "cv_f1_macro_mean"],
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "test_f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    })

# 5. Chọn mô hình tốt nhất theo macro F1 của cross-validation (không chọn theo tập test để tránh rò rỉ)
comparison = pd.DataFrame(rows).set_index("model")
best_name = comparison["cv_f1_macro"].idxmax()
comparison["duoc_chon"] = comparison.index == best_name
save_table(comparison.round(4), "model_comparison.csv")
print("\n===== So sánh các mô hình =====")
print(comparison.round(4))
print(f"\n=> Mô hình tốt nhất: {best_name} (CV macro F1 = {comparison.loc[best_name, 'cv_f1_macro']:.4f})")

# 6. Lưu mô hình tốt nhất vào thư mục model/
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
with open(MODEL_PATH, "wb") as file:
    pickle.dump(models[best_name], file)
