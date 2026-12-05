# JobLevel: dự đoán cấp bậc công việc (`career_level`)

**JobLevel** là project học máy dự đoán **cấp bậc của một vị trí tuyển dụng** (chuyên viên, quản lý, trưởng bộ phận,
giám đốc) chỉ từ nội dung tin đăng. Project gồm quy trình huấn luyện đầy đủ và một app web để thử dự đoán.

## Giới thiệu

**Bài toán.** Một tin tuyển dụng thường không ghi rõ vị trí này thuộc cấp bậc nào. Project này học từ các tin đã được
gán nhãn để đoán cấp bậc (`career_level`) của tin mới, giúp phân loại, lọc và so sánh tin tuyển dụng nhanh hơn.

**Dữ liệu.** Khoảng 8.000 tin tuyển dụng, mỗi tin có 5 thông tin đầu vào: `title` (tiêu đề), `description` (mô tả),
`location` (địa điểm), `function` (lĩnh vực), `industry` (ngành). Nhãn gồm 6 cấp bậc nhưng **rất mất cân bằng**:
lớp lớn nhất có hơn 4.000 tin, còn lớp nhỏ nhất chỉ có 4 tin. Vì vậy project gộp các lớp quá hiếm vào lớp gần nghĩa
(xem phần "Xử lý lớp hiếm") và chấm điểm bằng macro F1 thay vì chỉ accuracy.

**Cách làm.**
1. Biến văn bản thành số: TF-IDF cho `title`, `description`, `industry`; One-Hot cho `location`, `function`.
2. Chọn lọc đặc trưng bằng chi-squared (giữ lại top X% đặc trưng liên quan nhất).
3. Tìm siêu tham số bằng `RandomizedSearchCV`, rồi so sánh 4 mô hình bằng cross-validation:
   RandomForest, XGBoost, LightGBM và LogisticRegression.
4. Chọn mô hình tốt nhất theo điểm cross-validation (không chọn theo tập test để tránh rò rỉ), lưu vào `model/model.pkl`
   và xuất `classification_report` của từng mô hình làm dẫn chứng.

**App web (Flask).** Dán một tin tuyển dụng, hoặc tải lên file Excel/CSV chứa hàng trăm tin, app trả về cấp bậc dự đoán
kèm độ tin cậy trên một **thang cấp bậc** trực quan. Có chế độ sáng/tối và lịch sử các lần dự đoán.

**Công nghệ.** Python, pandas, scikit-learn, XGBoost, LightGBM, matplotlib, Flask.

## 1. Cài đặt

Cần **Python 3.12 trở lên**. Các thư viện đã ghim đúng phiên bản trong `requirements.txt`:

```bash
pip install -r requirements.txt
```

Nếu `pip` báo xung đột phiên bản trên máy bạn, có thể nới lỏng bằng cách đổi `==` thành `>=`
(code cần tối thiểu scikit-learn 1.4 và matplotlib 3.9).

## 2. Trình tự chạy code

Chạy từ thư mục gốc (nơi có `main.py`), lần lượt từng bước:

| Bước | Lệnh | Làm gì | Kết quả |
|---|---|---|---|
| 1 | `python explore_data.py` | Thống kê dữ liệu | bảng + ảnh trong `result/` |
| 2 | `python tune_hyperparameters.py` | Tìm siêu tham số (RandomizedSearchCV) cho 4 mô hình | `result/best_params.json` |
| 3 | `python cross_validate_models.py` | Cross-validation, so sánh 4 mô hình | `result/table/cv_summary.csv` + ảnh |
| 4 | `python main.py` | Huấn luyện cả 4 mô hình, **xuất classification_report từng mô hình**, chọn mô hình tốt nhất | **`model/model.pkl`**, `classification_report_<mô hình>.csv`, `model_comparison.csv` |
| 5 | `python evaluate_model.py` | Confusion matrix, precision/recall/F1 | bảng + ảnh trong `result/` |
| 6 | `python feature_importance.py` | Top 20 đặc trưng quan trọng của mô hình | bảng + ảnh trong `result/` |
| 7 | `python feature_selection_report.py` | Đặc trưng **trước và sau khi chọn lọc** | 3 bảng + 2 ảnh `feature_selection_*` |
| 8 | `python app.py` | Mở app demo, vào http://127.0.0.1:5000 (cần `model/model.pkl`) | – |

- Bước 2 chạy lâu nhất. Chạy thử nhanh: `python tune_hyperparameters.py --n-iter 3`.
- `main.py` tự dùng `result/best_params.json` nếu có, nên chạy bước 2 trước bước 4.
- `main.py` cần kết quả bước 2 và 3 (`best_params.json`, `cv_summary.csv`), nếu thiếu sẽ báo cách xử lý.
- Bước 5, 6, 7, 8 cần có `model/model.pkl` (bước 4). Bước 3 cần `best_params.json` (bước 2).
- Chạy lại bước nào cũng được, kết quả cũ sẽ bị ghi đè.

Chạy liền một mạch:

```bash
python explore_data.py && python tune_hyperparameters.py && python cross_validate_models.py \
  && python main.py && python evaluate_model.py && python feature_importance.py && python feature_selection_report.py
python app.py
```

### App demo

App có hai tab:

- **Từng tin**: nhập tiêu đề, mô tả... hoặc chọn 1 trong **10 ví dụ mẫu** (có nút ví dụ ngẫu nhiên).
  Kết quả hiện thành **thang cấp bậc**: điểm đánh dấu vàng leo lên bậc được dự đoán, mỗi bậc có thanh xác suất.
- **Cả danh sách**: tải lên file `.csv`, `.xlsx` hoặc `.ods` (tối đa 1000 dòng), app dự đoán cho từng dòng và hiện
  thống kê số tin theo từng cấp bậc, bảng kết quả (lọc được theo cấp bậc), nút **tải kết quả về `.csv`**.
  Bấm vào một dòng để xem chi tiết trên thang cấp bậc. Nút "Tải file mẫu Excel" (hoặc CSV) cho file đúng định dạng kèm sheet hướng dẫn,
  nút "Chạy thử với 10 ví dụ mẫu" để thử ngay.

Muốn thử với nhiều dữ liệu: chạy `python make_sample_xlsx.py` để tạo `joblevel_300_tin.xlsx` (300 tin thật lấy từ tập test,
kèm cột `career_level` là cấp bậc thật để đối chiếu; app bỏ qua cột này).

File tải lên cần có dòng tiêu đề, cột bắt buộc là `title`, `description`; các cột `location`, `function`, `industry`
không bắt buộc. Dòng thiếu tiêu đề hoặc mô tả sẽ bị bỏ qua và được báo lại.

Ngoài ra có kiểm tra ô nhập, đếm từ, phím tắt `Ctrl + Enter`, lịch sử các lần dự đoán, nút đổi giao diện sáng/tối
(nhớ lựa chọn) và cảnh báo khi mô hình chưa chắc chắn (độ tin cậy dưới 50%).
Đổi tên/mô tả các bậc và danh sách ví dụ ở `app.py` (`LADDER_INFO`, `EXAMPLES`); đổi màu ở phần `:root` trong `templates/index.html`.

## 3. Cấu trúc thư mục

```
├── data/final_project.ods     # dữ liệu gốc
├── main.py                    # huấn luyện 4 mô hình, chọn mô hình tốt nhất -> model/model.pkl (không có code vẽ ảnh)
├── app.py                     # app web demo (Flask)
├── templates/index.html       # giao diện của app (HTML + CSS + JS trong 1 file)
├── predict.py                 # nạp model và dự đoán (app.py dùng file này)
├── template_file.py           # tạo file Excel mẫu cho tab "Cả danh sách"
├── make_sample_xlsx.py        # tạo file Excel ~300 tin (lấy từ tập test) để thử dự đoán hàng loạt
│
├── data_utils.py              # đọc/làm sạch/chia dữ liệu, lưu bảng, lưu ảnh, đường dẫn
├── model_config.py            # 4 mô hình + siêu tham số + cách gộp nhãn hiếm
├── explore_data.py            # thống kê dữ liệu
├── tune_hyperparameters.py    # tìm siêu tham số
├── cross_validate_models.py   # cross-validation 4 mô hình
├── evaluate_model.py          # đánh giá model cuối
├── feature_importance.py      # đặc trưng quan trọng
├── feature_selection_report.py # đặc trưng trước/sau khi chọn lọc
│
├── model/model.pkl            # mô hình đã huấn luyện
└── result/
    ├── table/                 # các bảng (.csv)
    ├── images/                # các biểu đồ (.png)
    └── best_params.json       # siêu tham số tốt nhất
```

## 4. Cách làm

```
Dữ liệu -> làm sạch -> chia train 80% / test 20% -> gộp nhãn hiếm
   train -> RandomizedSearchCV -> siêu tham số tốt nhất
   train -> Cross-validation (5 fold x 3 lần) -> so sánh 4 mô hình
   train -> huấn luyện 4 mô hình (main.py) -> chấm điểm trên test, xuất classification_report từng mô hình
   chọn mô hình có CV macro F1 cao nhất -> lưu model/model.pkl
```

- **Biến văn bản thành số**: `title`, `description`, `industry` -> TF-IDF; `location`, `function` -> One-Hot;
  rồi chọn lọc đặc trưng bằng chi-squared.
- **4 mô hình**: RandomForest, XGBoost, LightGBM, LogisticRegression (khai báo ở `model_config.py`).
  Nếu chưa cài `xgboost` / `lightgbm`, code sẽ báo `!!! CHƯA CÀI ...` và bỏ qua mô hình đó.
- **Tiền xử lý nằm trong pipeline** để cross-validation không bị rò rỉ dữ liệu.
- **Chấm điểm bằng macro F1** vì dữ liệu mất cân bằng.
- **Chọn mô hình tốt nhất theo cross-validation, không theo tập test.** Tập test như đề thi cuối kỳ: nếu dùng nó để chọn
  mô hình thì điểm test bị lạc quan. Vì vậy test chỉ dùng để báo cáo (classification_report) làm dẫn chứng.
  Bảng `model_comparison.csv` đặt điểm CV và điểm test cạnh nhau, đánh dấu mô hình được chọn.
- **Chọn lọc đặc trưng**: sau TF-IDF/One-Hot có hàng nghìn đặc trưng, chi-squared giữ lại top X% (X tìm ở bước 2).
  `feature_selection_report.py` cho biết số đặc trưng trước/sau theo từng cột và điểm chi2 của từng đặc trưng.

## 5. Xử lý lớp hiếm

`managing_director_small_medium_company` chỉ có 4 mẫu, `specialist` 30 mẫu -> không thể học và đánh giá đáng tin.
Đã gộp vào lớp gần nghĩa (sửa ở `LABEL_MERGE` trong `model_config.py`):

- `managing_director_small_medium_company` -> `director_business_unit_leader`
- `specialist` -> `senior_specialist_or_project_manager`

Kết hợp `class_weight="balanced"` (XGBoost dùng `sample_weight`) và lặp cross-validation để giảm dao động.
Muốn đối chiếu với 6 lớp gốc: chạy bước 2 và 3 kèm `--no-merge` (file kết quả có hậu tố `_original`).
Điểm của hai bản không so sánh trực tiếp được; khi báo cáo cần nêu rõ cách gộp.

## 6. Đọc kết quả ở đâu

| Muốn biết | Mở file |
|---|---|
| Mô hình nào tốt nhất | `result/table/cv_summary.csv`, `result/images/cv_summary_bar.png` |
| Siêu tham số tốt nhất | `result/best_params.json` |
| Báo cáo từng mô hình (dẫn chứng chọn mô hình) | `result/table/classification_report_<mô hình>.csv`, `result/table/model_comparison.csv` |
| Sai ở lớp nào | `result/table/confusion_matrix.csv`, `result/images/confusion_matrix.png` |
| Từ nào quan trọng | `result/table/feature_importance_top20.csv` |
| Đặc trưng trước/sau chọn lọc | `result/table/feature_selection_summary.csv`, `feature_selection_all_features.csv`, `feature_selection_top30.csv`, `result/images/feature_selection_counts.png` |
