# VSF Data & AI — Onboarding

Repository lưu tài liệu tìm hiểu và bài thực hành Data & AI trong quá trình onboarding.

## Cấu trúc

```text
docs/          Báo cáo và tài liệu phân tích
notebooks/     Notebook khám phá dữ liệu (EDA)
src/           Mã nguồn dùng lại
sample_data/   Dữ liệu ví dụ được phép chia sẻ
pyproject.toml Khai báo metadata và dependency tùy chọn
```

Báo cáo ngày đầu: [docs/day1_report.md](docs/day1_report.md). Báo cáo phân nhóm bài toán ML theo các lĩnh vực kinh doanh công khai của Vingroup, trình bày quy trình dữ liệu chống leakage, chọn mô hình, loss, đánh giá và triển khai. Các tình huống được nêu là ví dụ nghiên cứu, không mô tả hệ thống nội bộ đang vận hành.

Các thư mục chưa có nội dung dùng `.gitkeep` để Git theo dõi. Không đưa dữ liệu cá nhân, dữ liệu nội bộ hoặc tài liệu không được phép công khai lên repository.

## Day 2 — Ba cách dùng PySpark để xử lý dữ liệu

Tối ưu hiệu năng, dựng hành trình tài xế và phân tầng bronze/silver/gold trên hai bộ dữ liệu bên dưới. Xem [báo cáo Day 2, mục 5–7](docs/day2_report.md). Cần có các tệp nguồn của cả hai bài trước khi chạy. Dùng nhóm dependency `.[lade]` vì bài tối ưu có phép thử pandas UDF.

```powershell
. .\scripts\activate_spark.ps1
python -X utf8 -u -m src.day2_taxi.tuning --run-dir data/day2_tlc/runs/tuning-local --figures-dir docs/day2_figures
python -X utf8 -u -m src.day2_lade.routes --run-dir data/day2_lade/runs/routes-local --figures-dir docs/day2_lade_figures
python -X utf8 -u -m src.day2_taxi.layers --run-dir data/day2_tlc/runs/layers-local --figures-dir docs/day2_figures
```

Mỗi lần chạy cần `--run-dir` mới. Các notebook đọc `tuning-local-2`, `routes` và `layers`, nên đổi biến `run` nếu dùng tên khác. Bài tối ưu tạm ghi khoảng 400 MB CSV rồi tự xóa, và ghi đè hai biểu đồ `tuning_*.png` bằng số đo của máy đang chạy.

### Dữ liệu đến trễ và watermark

Phát lại ngày 15/01/2025 với giờ đến giả lập và so các mức watermark. Xem [báo cáo Day 2, mục 3.4](docs/day2_report.md) và [notebook](notebooks/day2_watermark.ipynb).

```powershell
python -X utf8 -u -m src.day2_taxi.late_data --run-dir data/day2_tlc/runs/late_data-local --figures-dir docs/day2_figures
```

### Ghi luồng vào Delta Lake

Nối tiếp bài watermark: cập nhật bảng bằng `MERGE`, khôi phục sau khi sập, đọc phiên bản cũ và gộp tệp nhỏ. Xem [báo cáo Day 2, mục 3.5](docs/day2_report.md) và [notebook](notebooks/day2_delta_lake.ipynb). Delta 3.3.2 dành cho Spark 3.5. Cài gói Python và tải hai tệp jar một lần.

```powershell
python -m pip install "delta-spark==3.3.2"
$jars = 'data/day2_tlc/jars'
New-Item -ItemType Directory -Path $jars -Force | Out-Null
$maven = 'https://repo1.maven.org/maven2/io/delta'
Invoke-WebRequest "$maven/delta-spark_2.12/3.3.2/delta-spark_2.12-3.3.2.jar" -OutFile "$jars/delta-spark_2.12-3.3.2.jar"
Invoke-WebRequest "$maven/delta-storage/3.3.2/delta-storage-3.3.2.jar" -OutFile "$jars/delta-storage-3.3.2.jar"
python -X utf8 -u -m src.day2_taxi.delta_sink --run-dir data/day2_tlc/runs/delta-local
```

## Day 2 — Green SM Express với LaDe-D Jilin

Bài chính dùng phân tập `delivery_jl` của [Cainiao LaDe-D](https://huggingface.co/datasets/Cainiao-AI/LaDe-D) để theo dõi đơn đang giao. Xem [báo cáo Day 2](docs/day2_report.md) và [notebook EDA](notebooks/day2_lade_eda.ipynb).

Mở PowerShell tại repo, kích hoạt Spark và chọn kernel Python 3.12 trong `.venv` khi mở notebook. Nếu dựng lại dependency, dùng `python -m pip install -e '.[lade]'` sau khi kích hoạt môi trường.

```powershell
. .\scripts\activate_spark.ps1
$raw = 'data/day2_lade/raw'
New-Item -ItemType Directory -Path $raw -Force | Out-Null
Invoke-WebRequest 'https://huggingface.co/api/datasets/Cainiao-AI/LaDe-D/parquet/default/delivery_jl/0.parquet' -OutFile "$raw/delivery_jl.parquet"
```

Chạy pilot và tiếp tục bằng một tiến trình Python mới với **cùng thư mục pilot**. Lệnh `full` chỉ cần chạy sau khi pilot đạt.

```powershell
python -X utf8 -u -m src.day2_lade.pipeline pilot --run-dir data/day2_lade/runs/pilot
python -X utf8 -u -m src.day2_lade.pipeline resume --run-dir data/day2_lade/runs/pilot
python -X utf8 -u -m src.day2_lade.pipeline full --run-dir data/day2_lade/runs/jilin
python -X utf8 -u -m src.day2_lade.eda --run-dir data/day2_lade/runs/jilin --figures-dir docs/day2_lade_figures
```

Dùng đường dẫn mới cho `pilot` hoặc `full` khi chạy lại. Giữ cùng đường dẫn cho cặp `pilot` và `resume`. Kết quả kiểm tra nằm trong `normal/comparison.json` và `perturbed/comparison.json`. Các tệp dữ liệu, checkpoint và output trung gian được Git bỏ qua.

## Bài thực hành trước — NYC Yellow Taxi với PySpark

Đề tài dùng [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) tháng 01/2025 để minh họa phân tích lượt đón theo khu vực cho Green SM. Xem [báo cáo Day 2](docs/day2_report.md) và [notebook EDA](notebooks/day2_taxi_eda.ipynb).

### Chạy trong PowerShell

Môi trường đã kiểm tra dùng Python 3.12, Java 17, PySpark 3.5.10 và các binary Hadoop 3.3.4 trong `.venv/hadoop334/bin`. Script kích hoạt đặt Python worker và Hadoop PATH cho phiên terminal hiện tại. Khi cần dựng lại dependency Python, cài bằng `python -m pip install -e '.[day2]'` trong .venv của repo.

```powershell
. .\scripts\activate_spark.ps1
```

Nếu máy chưa có hai tệp nguồn, tải một lần vào thư mục dữ liệu cục bộ.

```powershell
$raw = 'data/day2_tlc/raw'
New-Item -ItemType Directory -Path $raw -Force | Out-Null
Invoke-WebRequest 'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet' -OutFile "$raw/yellow_tripdata_2025-01.parquet"
Invoke-WebRequest 'https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv' -OutFile "$raw/taxi_zone_lookup.csv"
```

Chạy trước ngày 15/01, sau đó chạy toàn bộ tháng.

```powershell
python -u -m src.day2_taxi.pipeline --date 2025-01-15 --run-dir data/day2_tlc/runs/day15
python -u -m src.day2_taxi.pipeline --run-dir data/day2_tlc/runs/january
python -u -m src.day2_taxi.eda --run-dir data/day2_tlc/runs/january --figures-dir docs/day2_figures
python -u -m src.day2_taxi.extended_eda --run-dir data/day2_tlc/runs/january --figures-dir docs/day2_figures
```

Mỗi lần chạy pipeline cần đường dẫn `--run-dir` mới để tách checkpoint và kết quả. Khi chạy lại cả tháng, dùng tên mới như `january-repeat` và cùng tên đó cho lệnh EDA. Mỗi run có hai bảng Parquet `batch_15m` và `stream_15m`, cùng `metrics.json`. Với notebook, chọn kernel Python từ `.venv` và dùng phiên đã kích hoạt Spark. Đổi biến `run` nếu dùng thư mục kết quả khác. Các tệp dữ liệu và checkpoint nằm trong `data/day2_tlc/` và được Git bỏ qua.
