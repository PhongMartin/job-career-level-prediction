"""Nạp model/model.pkl và dự đoán career_level cho 1 tin tuyển dụng (app.py dùng file này)."""
import pickle
import pandas as pd
from data_utils import MODEL_PATH


def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def get_choices(model):
    """Các giá trị location / function mà mô hình đã học (dùng cho ô chọn trong app)."""
    encoders = model.named_steps["preprocessor"].named_transformers_
    return list(encoders["location"].categories_[0]), list(encoders["function"].categories_[0])


def predict(model, title, location, description, function, industry):
    """Trả về pandas Series: xác suất của từng career_level, sắp xếp từ cao xuống thấp."""
    x = pd.DataFrame([{
        "title": title, "location": location, "description": description,
        "function": function, "industry": industry,
    }])
    proba = model.predict_proba(x)[0]
    return pd.Series(proba, index=model.classes_).sort_values(ascending=False)


def predict_many(model, df):
    """Dự đoán nhiều tin cùng lúc. df cần có các cột title, location, description, function, industry.

    Trả về mảng xác suất (số dòng x số lớp), cột theo thứ tự model.classes_.
    """
    return model.predict_proba(df)


if __name__ == "__main__":
    # Chạy thử không cần giao diện: python predict.py
    model = load_model()
    locations, functions = get_choices(model)
    print(predict(model, "Senior Software Engineer", locations[0], "Develop and maintain backend services.",
                  functions[0], "Information Technology"))
