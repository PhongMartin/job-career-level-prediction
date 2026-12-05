"""Định nghĩa 4 mô hình + không gian siêu tham số cho RandomizedSearchCV.

Mỗi mô hình là 1 Pipeline giống main.py: preprocessor -> selector -> classifier
(tiền xử lý nằm TRONG pipeline nên khi cross-validation không bị rò rỉ dữ liệu).

4 mô hình: RandomForest, XGBoost, LightGBM, LogisticRegression.
"""
import warnings
from scipy.stats import randint, uniform, loguniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 1101
N_SPLITS = 5     # số fold (sau khi gộp nhãn thì lớp nhỏ nhất đủ mẫu để chia 5 fold)
N_REPEATS = 3    # lặp cross-validation 3 lần với cách chia khác nhau để giảm dao động

# Gộp các lớp quá hiếm vào lớp gần nghĩa nhất: {lớp hiếm: lớp được gộp vào}
# Muốn đổi cách gộp chỉ cần sửa dict này (để trống {} = giữ nguyên 6 lớp).
LABEL_MERGE = {
    "managing_director_small_medium_company": "director_business_unit_leader",
    "specialist": "senior_specialist_or_project_manager",
}


def merge_labels(y, merge=True):
    """Gộp nhãn hiếm theo LABEL_MERGE. merge=False thì giữ nguyên nhãn gốc."""
    return y.replace(LABEL_MERGE) if merge else y


def get_tag(merge=True):
    """Hậu tố tên file kết quả: bản gộp nhãn không có hậu tố, bản nhãn gốc có _original."""
    return "" if merge else "_original"


def get_fit_params(name, y_encoded):
    """XGBoost không có class_weight cho bài toán đa lớp -> truyền sample_weight cân bằng."""
    if name == "XGBoost":
        from sklearn.utils.class_weight import compute_sample_weight
        return {"classifier__sample_weight": compute_sample_weight("balanced", y_encoded)}
    return {}


def build_preprocessor():
    # Giống hệt preprocessor trong main.py
    return ColumnTransformer(transformers=[
        ("title", TfidfVectorizer(stop_words='english'), "title"),
        ("location", OneHotEncoder(handle_unknown="ignore"), ["location"]),
        ("description", TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=0.01, max_df=0.99), "description"),
        ("function", OneHotEncoder(handle_unknown="ignore"), ["function"]),
        ("industry", TfidfVectorizer(stop_words='english'), "industry")
    ])


def _pipeline(classifier):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("selector", SelectPercentile(chi2, percentile=5)),
        ("classifier", classifier),
    ])


# Siêu tham số của bước chọn đặc trưng, dùng chung cho mọi mô hình
_selector_space = {"selector__percentile": [3, 5, 10, 20]}


class EncodedClassifier:
    """Bọc pipeline đã huấn luyện trên nhãn số (XGBoost bắt buộc) để predict/classes_ trả về nhãn chữ.

    Mọi mô hình lưu vào model.pkl đều qua lớp này nên app.py, evaluate_model.py... dùng giống nhau.
    """

    def __init__(self, pipeline, label_encoder):
        self.pipeline = pipeline
        self.label_encoder = label_encoder

    @property
    def classes_(self):
        return self.label_encoder.classes_

    @property
    def named_steps(self):
        return self.pipeline.named_steps

    def predict(self, x):
        return self.label_encoder.inverse_transform(self.pipeline.predict(x))

    def predict_proba(self, x):
        return self.pipeline.predict_proba(x)


def build_random_forest():
    """Pipeline RandomForest mặc định (main.py dùng hàm này để huấn luyện mô hình cuối)."""
    return _pipeline(RandomForestClassifier(
        random_state=SEED, class_weight="balanced", n_estimators=200, n_jobs=-1))


def get_models():
    """Trả về dict {tên: (pipeline, param_distributions)}. Mô hình thiếu thư viện sẽ bị bỏ qua."""
    models = {}

    models["RandomForest"] = (build_random_forest(), {
        **_selector_space,
        "classifier__n_estimators": randint(100, 501),
        "classifier__max_depth": [None, 20, 40, 60],
        "classifier__min_samples_split": randint(2, 11),
        "classifier__min_samples_leaf": randint(1, 5),
        "classifier__max_features": ["sqrt", "log2"],
    })

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = (
            _pipeline(XGBClassifier(random_state=SEED, tree_method="hist", n_jobs=-1)),
            {
                **_selector_space,
                "classifier__n_estimators": randint(100, 501),
                "classifier__max_depth": randint(3, 11),
                "classifier__learning_rate": loguniform(0.01, 0.3),
                "classifier__subsample": uniform(0.6, 0.4),          # 0.6 - 1.0
                "classifier__colsample_bytree": uniform(0.5, 0.5),   # 0.5 - 1.0
            },
        )
    except ImportError:
        print("!!! CHƯA CÀI xgboost -> BỎ QUA XGBoost. Cài bằng: pip install xgboost")

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = (
            _pipeline(LGBMClassifier(random_state=SEED, class_weight="balanced", n_jobs=-1, verbose=-1)),
            {
                **_selector_space,
                "classifier__n_estimators": randint(100, 501),
                "classifier__num_leaves": randint(15, 128),
                "classifier__learning_rate": loguniform(0.01, 0.3),
                "classifier__subsample": uniform(0.6, 0.4),
                "classifier__subsample_freq": [1],
                "classifier__colsample_bytree": uniform(0.5, 0.5),
                "classifier__min_child_samples": randint(2, 30),
            },
        )
    except ImportError:
        print("!!! CHƯA CÀI lightgbm -> BỎ QUA LightGBM. Cài bằng: pip install lightgbm")

    models["LogisticRegression"] = (
        _pipeline(LogisticRegression(random_state=SEED, class_weight="balanced", max_iter=2000)),
        {
            **_selector_space,
            "classifier__C": loguniform(1e-2, 1e2),
        },
    )

    print("Các mô hình sẽ chạy:", list(models), f"({len(models)}/4)")
    return models
