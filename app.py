"""Ứng dụng web demo dự đoán cấp bậc công việc (1 tin hoặc nhiều tin cùng lúc).

Chạy: python app.py   rồi mở http://127.0.0.1:5000
(giao diện nằm ở templates/index.html, phần dự đoán nằm ở predict.py)
"""
import csv
import io
import os
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from data_utils import MODEL_PATH
from predict import load_model, get_choices, predict, predict_many

COLUMNS = ["title", "location", "description", "function", "industry"]   # các cột đầu vào của mô hình
REQUIRED = ["title", "description"]                                       # cột bắt buộc phải có
MAX_ROWS = 1000                                                           # số dòng tối đa mỗi lần

# Thang cấp bậc, xếp từ CAO xuống THẤP: nhãn -> (tên hiển thị, mô tả ngắn)
# Nhãn nào model không có thì tự bị bỏ qua, nhãn lạ sẽ được thêm vào cuối thang.
LADDER_INFO = {
    "managing_director_small_medium_company": ("Tổng giám đốc", "Điều hành cả một công ty vừa và nhỏ"),
    "director_business_unit_leader": ("Giám đốc", "Điều hành một đơn vị kinh doanh"),
    "bereichsleiter": ("Trưởng bộ phận", "Phụ trách cả một bộ phận"),
    "manager_team_leader": ("Quản lý / Trưởng nhóm", "Dẫn dắt một nhóm làm việc"),
    "senior_specialist_or_project_manager": ("Chuyên viên cao cấp", "Chuyên môn sâu hoặc quản lý dự án"),
    "specialist": ("Chuyên viên", "Thực hiện công việc chuyên môn"),
}

# 10 ví dụ mẫu để thử nhanh (cũng là nội dung file mẫu cho chế độ nhiều tin)
EXAMPLES = [
    {"name": "Kỹ sư phần mềm", "title": "Senior Software Engineer", "location": "CA", "function": "information_technology_telecommunications",
     "industry": "Information Technology",
     "description": "Design, develop and maintain backend services for our cloud platform. Work with product teams, "
                    "review code and mentor junior developers. 5+ years of experience required."},
    {"name": "Trưởng nhóm bán hàng", "title": "Sales Team Leader", "location": "TX", "function": "sales", "industry": "Retail",
     "description": "Lead a team of sales representatives, set monthly targets, coach the team and report results "
                    "to the regional manager."},
    {"name": "Giám đốc kinh doanh", "title": "Director Business Unit", "location": "NY", "function": "management",
     "industry": "Management Consulting",
     "description": "Responsible for the profit and loss of the business unit, define strategy, lead department heads "
                    "and manage key customer relationships."},
    {"name": "Trưởng phòng marketing", "title": "Head of Marketing Department", "location": "IL", "function": "marketing",
     "industry": "Consumer Goods",
     "description": "Manage the entire marketing department including brand, digital and communications. "
                    "Define the annual marketing budget and lead team managers across all product lines."},
    {"name": "Quản lý dự án", "title": "Senior Project Manager", "location": "WA", "function": "planning_controlling",
     "industry": "Construction",
     "description": "Plan and deliver large construction projects on time and within budget. Coordinate contractors, "
                    "manage risks and report project status to stakeholders."},
    {"name": "Giám đốc tài chính", "title": "Chief Financial Officer", "location": "MA", "function": "finance_accounting",
     "industry": "Banking",
     "description": "Member of the executive board responsible for the finance strategy of the company, "
                    "investor relations, financial reporting and overall business performance."},
    {"name": "Trưởng nhóm nhân sự", "title": "HR Team Lead", "location": "GA", "function": "human_resources",
     "industry": "Staffing and Recruiting",
     "description": "Lead a team of recruiters and HR business partners. Coach team members, manage hiring "
                    "priorities and ensure a great candidate experience."},
    {"name": "Trưởng nhóm chăm sóc KH", "title": "Customer Service Team Leader", "location": "FL", "function": "customer_service",
     "industry": "Telecommunications",
     "description": "Supervise a team of customer support agents, monitor service quality, handle escalations "
                    "and prepare weekly performance reports."},
    {"name": "Chuyên viên phân tích", "title": "Senior Data Analyst", "location": "OH", "function": "research_development",
     "industry": "Healthcare",
     "description": "Analyze clinical and operational data, build dashboards and statistical models, "
                    "and present insights to senior leadership. Strong SQL and Python skills required."},
    {"name": "Trưởng bộ phận sản xuất", "title": "Head of Production", "location": "MI", "function": "production_manufacturing",
     "industry": "Automotive",
     "description": "Overall responsibility for the production department with several hundred employees. "
                    "Manage plant managers, budget, quality and delivery targets."},
]

app = Flask(__name__)

if not os.path.exists(MODEL_PATH):
    raise SystemExit(f"Chưa có {MODEL_PATH}. Hãy chạy `python main.py` trước.")
model = load_model()
locations, functions = get_choices(model)

# Thang của model này: đúng thứ tự cao -> thấp
classes = list(model.classes_)
ladder = [{"key": k, "name": LADDER_INFO[k][0], "desc": LADDER_INFO[k][1]} for k in LADDER_INFO if k in classes]
ladder += [{"key": k, "name": k.replace("_", " ").capitalize(), "desc": ""} for k in classes if k not in LADDER_INFO]


# ---------- Hàm hỗ trợ cho chế độ nhiều tin ----------
def read_table(file):
    """Đọc file .csv / .xlsx / .ods upload thành DataFrame (mọi ô là chuỗi)."""
    name = (file.filename or "").lower()
    if name.endswith((".csv", ".txt")):
        raw = file.read()
        for encoding in ("utf-8-sig", "utf-16", "cp1252"):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        df = pd.read_csv(io.StringIO(text), dtype=str, sep=None, engine="python")   # tự nhận dấu , hoặc ;
    elif name.endswith((".xlsx", ".xls", ".ods")):
        df = pd.read_excel(file, dtype=str)
    else:
        raise ValueError("Chỉ nhận file .csv, .xlsx hoặc .ods.")
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def predict_table(df):
    """Dự đoán cho cả bảng. Trả về (danh sách kết quả, số dòng bị bỏ qua, có bị cắt bớt không)."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"File thiếu cột bắt buộc: {', '.join(missing)}. "
                         f"Các cột cần có: {', '.join(COLUMNS)} (location, function, industry không bắt buộc).")
    df = df.reindex(columns=COLUMNS).fillna("").astype(str)
    truncated = len(df) > MAX_ROWS
    df = df.head(MAX_ROWS)
    valid = (df["title"].str.strip() != "") & (df["description"].str.strip() != "")
    skipped = int((~valid).sum())
    df = df[valid]
    if df.empty:
        raise ValueError("Không có dòng nào có đủ title và description.")

    probs = predict_many(model, df)
    rows = []
    for (line, record), p in zip(zip(df.index + 1, df.to_dict("records")), probs):
        order = np.argsort(-p)
        rows.append({
            "line": int(line), **record,
            "top": classes[order[0]], "confidence": float(p[order[0]]),
            "runner_up": classes[order[1]] if len(order) > 1 else None,
            "probabilities": {classes[j]: float(p[j]) for j in order},
        })
    return rows, skipped, truncated


def batch_json(df):
    try:
        rows, skipped, truncated = predict_table(df)
    except ValueError as err:
        return jsonify(error=str(err)), 400
    return jsonify(rows=rows, skipped=skipped, truncated=truncated, max_rows=MAX_ROWS)


# ---------- Các đường dẫn ----------
@app.get("/")
def index():
    return render_template("index.html", locations=locations, functions=functions, examples=EXAMPLES,
                           ladder=ladder, algorithm=type(model.named_steps["classifier"]).__name__,
                           max_rows=MAX_ROWS)


@app.post("/predict")
def predict_route():
    data = request.get_json()
    if not data.get("title", "").strip() or not data.get("description", "").strip():
        return jsonify(error="Cần nhập ít nhất tiêu đề và mô tả công việc."), 400
    result = predict(model, data["title"], data["location"], data["description"],
                     data["function"], data.get("industry", ""))
    return jsonify(
        top=result.index[0],
        confidence=float(result.iloc[0]),
        runner_up=result.index[1],
        probabilities={k: float(v) for k, v in result.items()},
    )


@app.post("/predict_batch")
def predict_batch_route():
    """Dự đoán nhiều tin gửi dạng JSON (dùng cho nút chạy thử 10 ví dụ mẫu)."""
    items = request.get_json().get("items", [])
    return batch_json(pd.DataFrame(items, dtype=str))


@app.post("/predict_file")
def predict_file_route():
    """Dự đoán nhiều tin từ file .csv / .xlsx / .ods người dùng tải lên."""
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify(error="Chưa chọn file."), 400
    try:
        df = read_table(file)
    except ValueError as err:
        return jsonify(error=str(err)), 400
    except Exception:
        return jsonify(error="Không đọc được file. Hãy kiểm tra định dạng (.csv, .xlsx, .ods) và dòng tiêu đề cột."), 400
    return batch_json(df)


@app.get("/template.csv")
def template_csv():
    """File mẫu: đúng các cột cần có, điền sẵn 10 ví dụ."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(EXAMPLES)
    return Response("﻿" + buffer.getvalue(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=joblevel_mau.csv"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
