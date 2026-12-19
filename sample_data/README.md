# Dữ liệu mẫu

Các mẫu nhỏ để xem cấu trúc cột mà không cần tải bộ đầy đủ. Mẫu được **chọn có chủ đích**, không đại diện cho toàn bộ dữ liệu, nên không dùng để tính tỷ lệ hay rút ra kết luận.

| Tệp | Nội dung | Nguồn |
|---|---|---|
| `nyc_taxi_sample.csv` | 200 chuyến ngày 15/01/2025, giữ nguyên 20 cột gốc | [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
| `taxi_zone_lookup.csv` | Bảng tra khu vực đầy đủ, 265 dòng | [NYC TLC](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv) |
| `lade_jilin_sample.csv` | 79 đơn: trọn một ngày giao của 4 tài xế, mỗi khu vực một người | [Cainiao LaDe-D](https://huggingface.co/datasets/Cainiao-AI/LaDe-D), giấy phép Apache-2.0 |

## NYC Taxi

| Nhóm chuyến | Số dòng |
|---|---:|
| Không có cờ chất lượng | 150 |
| 10 cặp cước và hoàn cước | 20 |
| Tổng tiền âm, không có dòng dương tương ứng | 10 |
| Cước âm nhưng tổng tiền dương | 10 |
| Quãng đường ≤ 0 (không tính dòng thuộc các nhóm trên) | 10 |

## LaDe-D

Mẫu đã được thay đổi so với bản gốc:

- Đánh số lại `order_id`, `courier_id`, `region_id` và `aoi_id`.
- Dịch mọi tọa độ hợp lệ theo cùng một độ lệch không công bố. Khoảng cách giữa các điểm gần như không đổi, nhưng vị trí trên bản đồ **không còn đúng thực tế**.
- Thời gian và các cột còn lại giữ nguyên.

Vì vậy không thể nối mẫu này với bộ LaDe-D đầy đủ theo mã đơn.

## Đọc bằng PySpark

```python
trips = spark.read.csv("sample_data/nyc_taxi_sample.csv", header=True, inferSchema=True)
orders = spark.read.csv("sample_data/lade_jilin_sample.csv", header=True, inferSchema=True)
```

Các pipeline trong `src/` đọc tệp Parquet đầy đủ. Xem cách tải trong [README](../README.md).
