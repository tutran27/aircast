# AirCast - Air Quality Forecasting

Hệ thống thu thập dữ liệu thời tiết & chất lượng không khí, huấn luyện mô hình dự báo đa mục tiêu trước 24 giờ (`pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`), quản lý thí nghiệm/phiên bản qua **MLflow** và điều phối tự động bằng **Apache Airflow (`DockerOperator`)**.

---

## 📖 Tổng quan dự án

* **Bài toán & Dữ liệu:** Thu thập dữ liệu thời tiết và chất lượng không khí theo từng giờ từ Open-Meteo để dự báo đồng thời nồng độ 6 chất ô nhiễm (PM2.5, PM10, CO, NO2, SO2, Ozone) cho 24 giờ tới.
* **Cập nhật dữ liệu hằng ngày:** Sau khi nạp lịch sử ban đầu, hệ thống tự động tải dữ liệu 4 ngày gần nhất mỗi ngày và gộp vào dữ liệu có sẵn trên máy (giữ bản ghi mới nhất khi trùng thời gian), giúp bù các giờ trễ từ nguồn dữ liệu mà không bị trùng lặp.
* **Huấn luyện & MLOps:** Hằng tuần, hệ thống tự động huấn luyện nhiều mô hình (từ mô hình tuyến tính, cây quyết định đến mạng sâu LSTM), chọn ứng viên tốt nhất để so sánh với mô hình đang chạy thực tế; chỉ thăng hạng khi chất lượng cải thiện và luôn giữ lại bản cũ để dự phòng. Các tác vụ xử lý đều chạy trong container riêng, tách biệt khỏi bộ điều phối.

---

## 📌 Cấu trúc dự án

```text
aircast/
├── dags/
│   ├── docker_config.py   # Cấu hình DockerOperator dùng chung (image, network, mounts)
│   ├── ingestion_dag.py   # DAG thu thập dữ liệu hằng ngày (@daily)
│   └── training_dag.py    # DAG kiểm tra dữ liệu, train & verify predict (@weekly)
├── data/                  # Dữ liệu CSV tích lũy (air_quality.csv)
├── artifacts/             # Model bundle (baseline.joblib) & test_metrics.csv
├── models/
│   └── lstm.py            # Định nghĩa kiến trúc PyTorch LSTM, Dataset & hàm fit/evaluate
├── src/
│   ├── config.py          # Cấu hình Settings (tọa độ, targets, lags, rolling, MLflow, DL params)
│   ├── ingestion.py       # Thu thập dữ liệu từ Open-Meteo API
│   ├── storage.py         # Lưu & nạp CSV (khử trùng lặp, sắp xếp theo time & city)
│   ├── features.py        # Feature engineering (asfreq, interpolate, sin/cos time, lags, rolling, sequences)
│   ├── evaluate.py        # Đánh giá đa mục tiêu (MAE, MSE, R2 theo từng chất)
│   ├── train.py           # Train Tabular + LSTM, log MLflow, so găng & promote @production/@previous
│   └── predict.py         # Tải model @production từ MLflow để dự báo cho các thành phố
├── scripts/
│   └── backfill.py        # Tải dữ liệu lịch sử theo từng chunk 30 ngày
├── notebooks/             # Jupyter notebooks phục vụ EDA & thử nghiệm
├── Dockerfile.airflow     # Image Apache Airflow 3.4.0 (tích hợp sẵn Docker & HTTP providers)
├── Dockerfile.mlflow      # Image MLflow Tracking Server + psycopg2
├── Dockerfile.trainer     # Image worker chạy ML/DL (PyTorch CPU, sklearn, xgboost, lightgbm, mlflow)
├── docker-compose.yaml    # Stack Postgres, MLflow, Airflow và profile trainer
├── .env.example           # Mẫu biến môi trường (Postgres, Airflow UID, Docker GID, MLflow URI)
├── requirements.txt       # Thư viện cho môi trường trainer / local ML
└── README.md
```

---

## 🐳 Kiến trúc Docker & Services

* **`postgres`**: Lưu metadata cho MLflow (`aircast`) và Airflow (`airflow`).
* **`mlflow`**: Tracking Server & Model Registry tại `http://localhost:5000`.
* **`airflow`**: Apache Airflow 3.4.0 tại `http://localhost:8080`, giao tiếp với Docker daemon qua `/var/run/docker.sock` để chạy tác vụ trong container riêng (`DockerOperator`).
* **`trainer`** (`profiles: [train]`): Đóng gói thành image `aircast-model:latest`, dùng làm runtime chung cho cả Airflow `DockerOperator` lẫn chạy thủ công.

---

## 🚀 Hướng dẫn chạy bằng Docker (Khuyên dùng)

### 1. Tạo file `.env`
Sao chép từ `.env.example` và cập nhật `AIRFLOW_UID`, `DOCKER_GID`, `HOST_PROJECT_DIR` cùng tài khoản đăng nhập Airflow UI (`AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD`):

```bash
cp .env.example .env
id -u                              # Điền vào AIRFLOW_UID
stat -c '%g' /var/run/docker.sock  # Điền vào DOCKER_GID (mặc định 116)
pwd                                # Điền vào HOST_PROJECT_DIR
```

### 2. Build & khởi động hệ thống
```bash
# 1. Build image worker cho trainer & Airflow DockerOperator
docker compose build trainer

# 2. Build Airflow/MLflow và bật stack nền (postgres, mlflow, airflow)
docker compose up -d --build
```

Sau khi khởi động:
* **MLflow UI:** `http://localhost:5000`
* **Airflow UI:** `http://localhost:8080` (đăng nhập bằng `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD`, mặc định `admin` / `admin`)

### 3. Chạy thủ công container `trainer` (tùy chọn)
```bash
# Chạy full pipeline train kết nối MLflow trong Docker
docker compose run --rm trainer

# Chạy riêng PyTorch LSTM
docker compose run --rm trainer python -m models.lstm

# Chạy dự báo từ model @production trên MLflow
docker compose run --rm trainer python -m src.predict

# Test train độc lập không cần bật MLflow Server
docker compose run --rm --no-deps -e MLFLOW_TRACKING_URI=sqlite:////tmp/mlflow.db trainer
```

---

## 💻 Hướng dẫn chạy Local (không dùng Docker)

### 1. Cài đặt môi trường ảo
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Chạy từng bước
```bash
# Thu thập dữ liệu lịch sử vào data/air_quality.csv (bắt buộc truyền --start và --end)
python -m scripts.backfill --start 2026-01-01 --end 2026-11-27

# Hoặc thu thập theo khoảng ngày cụ thể
python -m src.ingestion 2026-01-01 2026-11-27

# Huấn luyện mô hình (cần MLflow đang chạy tại http://127.0.0.1:5000 hoặc đặt MLFLOW_TRACKING_URI)
python -m src.train

# Chạy dự báo
python -m src.predict
```

---

## 🔄 Quy trình Airflow DAGs & MLflow Registry

* **`aircast_ingestion` (`@daily`)**:
  * Chạy `python -m src.ingestion <ds-3days> <ds>` bên trong container `aircast-model:latest` (mount trực tiếp `data/` từ máy host).
  * Tự động tải 4 ngày gần nhất, nối vào dữ liệu lịch sử đang có trong `data/air_quality.csv`, khử trùng lặp (`keep="last"`) để cập nhật dữ liệu mới mà không làm phình hay trùng lặp file local.
* **`aircast_training` (`@weekly`)**:
  1. `check_data`: Kiểm tra dữ liệu có tối thiểu 200 dòng.
  2. `run_training`: Chạy `python -m src.train`, huấn luyện các mô hình Tabular (`ridge`, `random_forest`, `xgboost`, `lightgbm`) và Deep Learning (`lstm`), chọn mô hình tốt nhất theo Val MAE, đăng ký vào `AirQualityForecaster` với alias `@candidate`, so găng trên tập test với `@production` hiện tại và tự động chuyển bản cũ sang `@previous` nếu bản mới tốt hơn.
  3. `verify_prediction`: Chạy `python -m src.predict` kiểm chứng model `@production`.

---

## ⚙️ Các thông số cấu hình chính (`src/config.py`)

* **`CITIES`**: Tọa độ các thành phố thu thập dữ liệu (mặc định: `da_nang`).
* **`TARGETS`**: `["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone"]`.
* **`LAGS`**: `[1, 3, 6, 12, 24, 48, 72]`.
* **`ROLLING_WINDOWS`**: `[6, 12, 24, 72]`.
* **`HORIZON`**: `24` (dự báo trước 24 giờ).
* **`TABULAR_MODELS`**: `["ridge", "random_forest", "xgboost", "lightgbm"]`.
* **`DL_MODELS`**: `["lstm", "rnn"]` (hiện đang khởi tạo `lstm` trong `build_dl_models`).
* **`TRACKING_URI`**: Đọc từ biến môi trường `MLFLOW_TRACKING_URI` (mặc định `http://127.0.0.1:5000`).
