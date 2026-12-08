# AirCast - Air Quality Forecasting

Hệ thống thu thập dữ liệu thời tiết & chất lượng không khí, huấn luyện mô hình dự báo đa mục tiêu trước 24 giờ (`pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`), quản lý thí nghiệm/phiên bản qua **MLflow** và điều phối tự động bằng **Apache Airflow (`DockerOperator`)**.

---

## 📌 Cấu trúc dự án

```text
aircast/
├── dags/
│   ├── docker_config.py      # Cấu hình mount & network dùng chung cho DockerOperator
│   ├── ingestion_dag.py      # DAG thu thập dữ liệu hàng ngày (aircast_ingestion)
│   └── training_dag.py       # DAG huấn luyện & promote model hàng tuần (aircast_training)
├── models/
│   └── lstm.py               # Mô hình PyTorch LSTM & vòng lặp huấn luyện/đánh giá
├── scripts/
│   └── backfill.py           # Script tải dữ liệu lịch sử theo từng chunk 30 ngày
├── src/
│   ├── config.py             # Class Settings & instance `settings` tập trung
│   ├── ingestion.py          # Thu thập dữ liệu từ Open-Meteo (ERA5 + Air Quality) & lưu CSV
│   ├── storage.py            # Đọc/ghi data/air_quality.csv (deduplicate theo time, city)
│   ├── features.py           # Feature engineering (Sin/Cos giờ, Lags, Rolling, Sequences, Target)
│   ├── train.py              # Huấn luyện Tabular + DL, log MLflow & promote @production
│   ├── evaluate.py           # Tính MAE, MSE, R2 theo từng target
│   └── predict.py            # Nạp model @production từ MLflow để dự báo 24h tới
├── data/                     # Dữ liệu tích lũy (air_quality.csv)
├── artifacts/                # Model bundle cục bộ (baseline.joblib) & test_metrics.csv
├── notebooks/                # Jupyter notebooks EDA & thử nghiệm
├── tests/                    # Unit tests
├── Dockerfile.airflow        # Image Apache Airflow 3.4.0
├── Dockerfile.mlflow         # Image MLflow Server
├── Dockerfile.trainer        # Image aircast-model (chạy ingestion, train, predict)
├── docker-compose.yaml       # Stack PostgreSQL + MLflow + Airflow + Trainer
├── .env.example              # Biến môi trường mẫu
└── requirements.txt          # Thư viện cho image trainer/local
```

---

## 🏗️ Kiến trúc triển khai

* **PostgreSQL (`postgres`):** Lưu metadata cho cả MLflow (database `aircast`) và Airflow (database `airflow`).
* **MLflow (`mlflow`):** Tracking experiments (`aircast`) và quản lý phiên bản mô hình `AirQualityForecaster` với các alias `@candidate`, `@production`, `@previous`.
* **Apache Airflow (`airflow`):** Dùng `LocalExecutor` và `DockerOperator` để điều phối các task chạy cô lập trong container `aircast-model:latest` (mount `./data` và `./artifacts`).

---

## 🚀 Hướng dẫn cài đặt & Chạy bằng Docker (Khuyên dùng)

### 1. Cấu hình biến môi trường

Tạo file `.env` từ `.env.example` và cập nhật `AIRFLOW_UID` / `DOCKER_GID` theo máy Linux hiện tại:

```bash
cp .env.example .env
id -u                              # Điền vào AIRFLOW_UID
stat -c '%g' /var/run/docker.sock  # Điền vào DOCKER_GID
```

### 2. Build & Khởi chạy hệ thống

Build image `aircast-model:latest` (dùng cho `DockerOperator`) rồi bật toàn bộ stack:

```bash
docker compose build trainer
docker compose up -d --build
```

Sau khi khởi động, truy cập:
* **Airflow UI:** `http://localhost:8080` (tài khoản mặc định: `admin` / `admin` theo `.env`)
* **MLflow UI:** `http://localhost:5000`

### 3. Các DAG trên Airflow

* **`aircast_ingestion` (`@daily`):** Kéo dữ liệu 3 ngày gần nhất tới `ds` qua `src.ingestion`, tự động khử trùng lặp và lưu vào `data/air_quality.csv`.
* **`aircast_training` (`@weekly`):** Chạy tuần tự `check_data` (tối thiểu 200 dòng) ➔ `run_training` (`src.train`, so sánh `Test MAE` với `@production` hiện tại trước khi promote) ➔ `verify_prediction` (`src.predict`).

---

## 💻 Chạy thủ công qua CLI (Local / Dev)

Cài môi trường ảo (khi chạy trực tiếp trên máy không qua Docker):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Các lệnh chính:

```bash
# Backfill dữ liệu lịch sử (chia từng đoạn 30 ngày)
python3 -m scripts.backfill --start 2026-01-01 --end 2026-12-01

# Thu thập & lưu dữ liệu theo khoảng ngày
python3 -m src.ingestion 2026-11-28 2026-12-01

# Huấn luyện & đăng ký model lên MLflow
python3 -m src.train

# Dự báo 24h tiếp theo bằng model @production
python3 -m src.predict
```

---

## ⚙️ Cấu hình chính (`src/config.py` — `settings`)

* **`CITIES`**: Tọa độ các thành phố thu thập dữ liệu (mặc định: `da_nang`).
* **`TARGETS`**: `pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`.
* **`LAGS`**: `[1, 3, 6, 12, 24, 48, 72]` (giờ).
* **`ROLLING_WINDOWS`**: `[6, 12, 24, 72]` (giờ).
* **`HORIZON`**: `24` (dự báo trước 24 giờ).
* **`TABULAR_MODELS`**: `['ridge', 'random_forest', 'xgboost', 'lightgbm']`.
* **`DL_MODELS`**: `['lstm', 'rnn']` (với `SEQUENCE_WINDOW = 24`, `EPOCHS = 100`).
