# AirCast - Air Quality Forecasting

Hệ thống thu thập dữ liệu thời tiết và dự báo chất lượng không khí (Air Quality & Weather Forecasting) sử dụng Machine Learning cho chuỗi thời gian (Time-Series).

---

## 📌 Cấu trúc dự án

```text
aircast/
├── data/                  # Thư mục chứa dữ liệu (air_quality.csv)
├── src/
│   ├── config.py          # Cấu hình tham số (tọa độ, biến thời tiết, lags, rolling, horizon)
│   ├── ingestion.py       # Thu thập dữ liệu từ Open-Meteo API
│   ├── storage.py         # Lưu trữ & nạp dữ liệu (xử lý deduplication, incremental append)
│   ├── features.py        # Kỹ nghệ đặc trưng (Lags, Rolling windows, Sin/Cos time, Target)
│   ├── train.py           # Huấn luyện mô hình (sắp tới)
│   ├── evaluate.py        # Đánh giá mô hình (sắp tới)
│   └── predict.py         # Dự báo (sắp tới)
├── notebooks/             # Jupyter notebooks phục vụ phân tích EDA & thử nghiệm
├── requirements.txt       # Danh sách các thư viện cần thiết
└── README.md
```

---

## 🚀 Hướng dẫn cài đặt & Cách chạy

### 1. Cài đặt môi trường

Khởi tạo và kích hoạt môi trường ảo (virtual environment), sau đó cài đặt các gói phụ thuộc:

```bash
# Tạo môi trường ảo
python3 -m venv .venv

# Kích hoạt môi trường ảo
# Trên Linux/macOS:
source .venv/bin/activate
# Trên Windows:
# .venv\Scripts\activate

# Cài đặt thư viện
pip install -r requirements.txt
```

---

### 2. Cách chạy từng bước

#### Bước 1: Thu thập dữ liệu thời tiết & chất lượng không khí (Data Ingestion)
Thu thập dữ liệu thô từ Open-Meteo API và kiểm tra mẫu dữ liệu:
```bash
python3 -m src.ingestion
```

#### Bước 2: Lưu và nạp dữ liệu tích lũy (Storage)
Chạy script lưu dữ liệu vào `data/air_quality.csv` (tự động khử trùng lặp và sắp xếp theo chuỗi thời gian):
```bash
python3 -m src.storage
```

#### Bước 3: Tạo đặc trưng (Feature Engineering)
Xử lý dữ liệu liên tục theo giờ (`asfreq`), nội suy, mã hóa chu kỳ Sin/Cos cho thời gian, tạo đặc trưng trễ (`LAGS`), cửa sổ trượt (`ROLLING`) và nhãn dự báo (`HORIZON = 24h`):
```bash
python3 -m src.features
```

---

## ⚙️ Các thông số cấu hình chính (`src/config.py`)

* **`CITIES`**: Danh sách tọa độ các thành phố thu thập dữ liệu (mặc định: `da_nang`).
* **`LAGS`**: `[1, 3, 6, 12, 24, 48, 72]` (các bước trễ quan sát quá khứ).
* **`ROLLING_WINDOWS`**: `[6, 12, 24, 72]` (cửa sổ trượt tính trung bình/độ biến động).
* **`HORIZON`**: `24` (tầm dự báo trước 24 giờ).
