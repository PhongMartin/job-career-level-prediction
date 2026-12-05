"""Hàm dùng chung cho các file phân tích/vẽ biểu đồ (không đụng tới main.py).

- load_clean_data(): đọc + tiền xử lý giống main.py
- split_data():      chia train/test giống hệt main.py (cùng random_state)
- save_table():      lưu bảng vào result/table
- save_figure():     lưu biểu đồ vào result/images
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/final_project.ods"
MODEL_PATH = "model/model.pkl"
RESULT_DIR = "result"
TABLE_DIR = "result/table"
IMAGE_DIR = "result/images"
TARGET = "career_level"


def fitter_location(location):
    if location[-4:-2] == ", " and location[-2:].isupper():
        return location[-2:]
    else:
        return location


def load_raw_data():
    return pd.read_excel(DATA_PATH, dtype=str)


def load_clean_data():
    df = load_raw_data()
    df = df.dropna(axis=0)
    df["location"] = df["location"].apply(fitter_location)
    return df


def split_data():
    df = load_clean_data()
    x = df.drop(TARGET, axis=1)
    y = df[TARGET]
    return train_test_split(
        x, y,
        test_size=0.2,
        random_state=1101,
        stratify=y
    )


def save_table(df, name, index=True):
    os.makedirs(TABLE_DIR, exist_ok=True)
    path = os.path.join(TABLE_DIR, name)
    df.to_csv(path, index=index, encoding="utf-8-sig")  # utf-8-sig để Excel mở không lỗi font
    print(f"Đã lưu bảng: {path}")


def save_figure(fig, name):
    os.makedirs(IMAGE_DIR, exist_ok=True)
    path = os.path.join(IMAGE_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Đã lưu ảnh: {path}")
