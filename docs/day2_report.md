# Báo cáo Day 2 — Xử lý dữ liệu vận tải bằng PySpark

## 1. Tóm tắt

Bài thực hành dùng PySpark xử lý hai bộ dữ liệu công khai gần với hoạt động của Green SM: lượt đón taxi và đơn giao hàng. Mục tiêu là nắm quy trình batch, streaming, tối ưu và kiểm soát chất lượng dữ liệu trên một bài toán cụ thể.

**Kết quả chính**

- **Batch và streaming cho cùng kết quả** trên 3.465.306 lượt đón và 31.415 đơn giao, không lệch dòng nào.
- **Một phép join giảm từ 15,77 giây xuống 0,96 giây** nhờ broadcast và AQE, kết quả không đổi.
- **85% thời lượng giao hàng là thời gian chờ** tài xế giao xong các đơn trước. Thời gian xử lý mỗi đơn có trung vị 12 phút.
- **51.840 cặp cước và hoàn cước** được phát hiện. Nếu chỉ lọc `total > 0`, tổng tiền cao hơn số ròng khoảng 1,9%.

## 2. Dữ liệu và phạm vi

| | NYC Yellow Taxi | LaDe-D Jilin |
|---|---|---|
| Nguồn | NYC Taxi & Limousine Commission | Cainiao |
| Thời gian | Tháng 01/2025 | 12/05 đến 28/10, không ghi năm |
| Quy mô | 3.475.226 chuyến, 20 cột | 31.415 đơn, 17 cột |
| Phạm vi | 262 khu vực trong 5 quận | 4 khu vực, 57 tài xế |
| Gần với dịch vụ | Gọi xe | Green SM Express |
| Câu hỏi | Nhu cầu tập trung ở đâu, khi nào? | Đơn đang ở trạng thái nào, vì sao giao lâu? |

**Giới hạn của nguồn**

- Dữ liệu taxi chỉ có chuyến đã phục vụ, không có yêu cầu bị hủy hoặc chưa được đáp ứng.
- LaDe-D không có năm, nên pipeline dùng năm quy ước 2000 để sắp thứ tự thời gian. Dữ liệu cũng không có giờ khách đặt và giờ cam kết giao.
- Kết quả mô tả New York và Jilin, không phải số liệu của Green SM.

## 3. Phương pháp xử lý

```text
Tệp gốc ──> Chuẩn hóa, kiểm tra ──┬──> Batch ─────────────┬──> Đối chiếu ──> Phân tích
                                  └──> Phát lại streaming ┘
```

### 3.1. Chuẩn hóa

- **Taxi.** Giữ chuyến có giờ đón trong tháng 01 và khu vực thuộc NYC. Loại 22 chuyến ngoài tháng và 9.898 chuyến có khu vực không rõ hoặc ngoài NYC. Còn lại **3.465.306** chuyến.
- **LaDe-D.** Khóa đơn là `(city, order_id)`. Kiểm tra trùng khóa, sai định dạng giờ và giao trước khi nhận. Không có dòng nào bị loại.

### 3.2. Batch và Structured Streaming

| | Taxi | LaDe-D |
|---|---|---|
| Chỉ số | Lượt đón theo khu vực × 15 phút | Trạng thái đơn, số đơn đang giao theo khu vực × 15 phút |
| Batch | `groupBy` trên cửa sổ 15 phút | Xác định các mốc 15 phút mà đơn còn mở |
| Streaming | Mỗi ngày một tệp, cộng kết quả các micro-batch | Lưu trạng thái từng đơn bằng `applyInPandasWithState` |
| Phục hồi | Checkpoint, ghi đè theo `batch_id` | Checkpoint, nhật ký theo `batch_id` |

Streaming được mô phỏng bằng cách phát lại tệp có sẵn. Với LaDe-D, mỗi đơn được tách thành hai sự kiện `accepted` và `delivered`. Sự kiện trùng không làm đổi trạng thái. Nếu `delivered` đến trước, mốc giao được giữ lại để ghép sau.

### 3.3. Kết quả đối chiếu

| Phép thử | Đầu vào | Số ô so sánh | Số lệch |
|---|---:|---:|---:|
| Taxi, cả tháng | 3.465.306 lượt đón | 245.195 | 0 |
| LaDe-D, toàn bộ | 62.830 sự kiện | 65.084 | 0 |
| LaDe-D, một ngày | 601 sự kiện | 384 | 0 |
| LaDe-D, một ngày có lỗi và khởi động lại | 603 sự kiện | 384 | 0 |

Phép thử cuối chèn 2 sự kiện trùng và 1 sự kiện đến sai thứ tự, dừng sau batch đầu rồi chạy tiếp bằng một tiến trình mới. Kết quả vẫn khớp với batch.

### 3.4. Dữ liệu đến trễ và watermark

Một ngày taxi (124.963 lượt) được phát lại với **giờ đến giả lập**: 85% đến trong 2 phút, 10% trong 15 phút, 4% trong 1 giờ và 1% trễ 1–4 giờ. Mỗi micro-batch ứng với 30 phút giờ đến. Watermark là giờ xảy ra lớn nhất đã thấy trừ đi khoảng cho phép trễ. Cửa sổ kết thúc trước mốc này được chốt và xóa khỏi trạng thái.

| Watermark | Lượt bị loại | Tỷ lệ | Ô sai so với batch | Số ô phải giữ, cao nhất |
|---|---:|---:|---:|---:|
| Không đặt | 0 | 0,00% | 0 | 7.805, tăng liên tục |
| 10 phút | 1.689 | 1,35% | 1.220 | 407 |
| **1 giờ** | 851 | 0,68% | 708 | 924 |
| 3 giờ | 15 | 0,01% | 15 | 1.798 |

![Đánh đổi giữa mất dữ liệu và trạng thái](day2_figures/watermark_tradeoff.png)

- **Đánh đổi.** Watermark dài mất ít dữ liệu hơn nhưng giữ nhiều trạng thái hơn. Với phân bố trễ này, 3 giờ gần như không mất dữ liệu mà vẫn giữ ít hơn khoảng 4 lần so với không đặt.
- **Watermark không cắt chính xác theo số phút.** Có 11.172 lượt trễ hơn 10 phút nhưng chỉ 1.689 lượt bị loại, vì watermark chỉ tiến lên giữa các micro-batch. Số bị loại khớp hoàn toàn với số tự tính theo quy tắc này.
- **Chế độ `append`** chỉ xuất mỗi ô một lần sau khi chốt. Với watermark 1 giờ, kết quả có sau khi cửa sổ kết thúc trung vị 105 phút, và 4.331 lượt ở cuối luồng chưa được xuất vì không còn dữ liệu mới đẩy watermark lên. Chế độ `update` có kết quả sớm hơn nhưng số còn thay đổi.

### 3.5. Ghi luồng vào Delta Lake

Luồng watermark 3 giờ ở trên được ghi vào một bảng Delta 3.3.2. Chương trình bị cố ý làm sập **sau khi ghi nhưng trước khi lưu checkpoint**, nên Spark phải chạy lại batch đó.

| Cách ghi | Sau khi chạy lại | Dòng trùng |
|---|---|---:|
| `MERGE` theo khóa khu vực × 15 phút | Đủ 124.948 lượt, đúng như dự tính | 0 |
| Append thường | 2.210 dòng cho 2.005 chuyến | **205** |
| Append có `txnAppId` và `txnVersion` | 2.005 dòng cho 2.005 chuyến | 0 |

- **Checkpoint chưa đủ để tránh ghi trùng.** Nơi ghi cũng phải chịu được việc ghi lại, bằng khóa hoặc mã giao dịch.
- **Toàn vẹn dữ liệu.** Một lần ghi có dòng vi phạm ràng buộc bị từ chối hoàn toàn. Thao tác xóa nhầm 95 dòng được khôi phục đủ bằng `RESTORE`.
- **Phiên bản cũ tốn dung lượng.** Bảng chỉ dùng 1 tệp nhưng trên đĩa còn 62 tệp để đọc lại các phiên bản trước. Cần lịch chạy `VACUUM` và `OPTIMIZE`.

Với quy mô của bài này, Parquet vẫn đủ dùng. Delta cần thiết khi bảng được cập nhật liên tục, phải sửa từng dòng hoặc có nhiều job cùng ghi.

## 4. Nhu cầu đón taxi

- **Tập trung cao.** 10 khu vực đứng đầu chiếm **37,6%** lượt đón, riêng Manhattan chiếm **89,1%**. Midtown Center dẫn đầu với 169.977 lượt.
- **Có nhịp theo giờ.** Cao điểm là thứ Năm 18:00–19:00, trung bình khoảng 10.592 lượt.
- **Khác nhau giữa các khu.** Cuối tuần, Midtown Center giảm 39,2% lượt đón mỗi ngày, còn sân bay JFK tăng 4,1%.
- **Điểm nóng khá ổn định.** Hai ngày liên tiếp có trung bình 8,6/10 khu vực cùng nằm trong top 10.

![Lượt đón trung bình theo thứ và giờ](day2_figures/weekday_hour.png)

**Ý nghĩa:** có thể bắt đầu điều phối từ danh sách điểm nóng cố định, nhưng cần lịch riêng theo khu vực và loại ngày. Một trung bình chung cho cả thành phố sẽ bị Manhattan chi phối.

## 5. Tối ưu hiệu năng Spark

Mỗi thí nghiệm chỉ đổi cách viết hoặc cấu hình, và chương trình dừng nếu các cách cho kết quả khác nhau. Mỗi cách chạy khởi động 1 lần, đo 5 lần rồi lấy trung vị. Cache được xóa trước từng lần.

| Thí nghiệm | Cách làm | Thời gian (s) | Shuffle (MB) | Số task |
|---|---|---:|---:|---:|
| Đọc và đếm | CSV | 10,56 | 0,01 | 11 |
| | **Parquet** | **0,87** | 0,01 | 10 |
| Join bảng khu vực | Sort-merge | 15,77 | 23,93 | 403 |
| | Sort-merge + AQE | 4,24 | 23,91 | 6 |
| | Broadcast | 2,32 | 0,00 | 203 |
| | **Broadcast + AQE** | **0,96** | 0,00 | 4 |
| Số partition | 200 (mặc định) | 3,35 | 0,19 | 202 |
| | **8** | **0,94** | 0,12 | 10 |
| Hàm xử lý | Python UDF | 9,89 | 0,00 | 10 |
| | pandas UDF | 8,29 | 0,00 | 10 |
| | **Hàm có sẵn** | **0,50** | 0,00 | 10 |
| Dùng lại dữ liệu | Tính lại | 33,11 | 0,03 | 30 |
| | **`persist()`** | **15,02** | 0,03 | 30 |

*Đo trên Windows, máy 12 luồng CPU, Spark 3.5.10 chạy local với 2 luồng. AQE và tự động broadcast được tắt ở cấu hình nền để thấy riêng từng tác dụng. Số giây sẽ khác trên máy khác.*

**Giải thích từ execution plan**

- **Parquet** lưu theo cột, nên Spark chỉ đọc cột cần dùng.
- **Broadcast** gửi bảng nhỏ tới mọi task. Hai bước shuffle và hai bước sắp xếp trước phép join biến mất.
- **AQE** gộp các partition quá nhỏ. Lượng shuffle gần như giữ nguyên, nhưng số task giảm từ 403 xuống 6.
- **Hàm có sẵn** chạy trong JVM, không phải chuyển dữ liệu qua lại với Python. Trên Windows, mỗi task dùng Python còn phải mở một tiến trình mới. Thời gian này chiếm phần lớn, nên pandas UDF chỉ nhanh hơn Python UDF một chút.
- **`persist()`** có lợi khi bước dùng chung tốn kém và được dùng nhiều lần.

### Dữ liệu lệch (skew)

Khi join theo khu vực với 16 partition, partition lớn nhất có 387.824 dòng, gấp **1,79 lần** trung bình. Thêm 32 salt giảm tỷ lệ này xuống **1,24 lần**, đổi lại bảng khu vực phải nhân lên 32 lần.

Mức lệch ở đây nhẹ và bảng khu vực nhỏ, nên broadcast vẫn là lựa chọn phù hợp. Salt dành cho phép join giữa hai bảng lớn. Phép thử này đo phân bố dòng, chưa đo thời gian chạy.

## 6. Hành trình tài xế giao hàng

Thời lượng giao có trung vị **175 phút** và p90 **387 phút**. Để biết vì sao lâu, các đơn rời được ghép thành chuỗi điểm giao của từng tài xế.

### 6.1. Cách tính

1. Sắp các đơn theo giờ giao bằng `row_number` và `lag`. Không tài xế nào giao hai đơn trong cùng một phút, nên thứ tự là duy nhất.
2. Xác định lúc tài xế *rảnh*: khi giao xong đơn liền trước, hoặc khi nhận đơn nếu muộn hơn.
3. Tách thời lượng thành **chờ** (từ lúc nhận đến lúc tài xế rảnh) và **xử lý** (từ lúc rảnh đến lúc giao xong).
4. Tính khoảng cách đường chim bay giữa hai điểm liên tiếp. Tọa độ GPS nằm ngoài vùng Jilin được coi là thiếu.

### 6.2. Kết quả

| Thành phần | Trung bình (phút) | Trung vị (phút) | Tỷ trọng |
|---|---:|---:|---:|
| Chờ tài xế giao đơn trước | 173,6 | 153 | 85% |
| Xử lý đơn | 29,9 | 12 | 15% |
| **Tổng** | **203,5** | **175** | **100%** |

*Trung vị không cộng được với nhau. Tỷ trọng tính trên tổng thời gian.*

![Thời gian chờ và xử lý theo khu vực](day2_lade_figures/lade_wait_by_region.png)

- **Nhận đơn theo lô.** 78,4% đơn được nhận cùng phút với ít nhất một đơn khác của cùng tài xế.
- **Giao càng muộn, chờ càng lâu.** Tổng thời lượng trung bình tăng từ 128 phút ở 5 điểm đầu lên 286 phút từ điểm 21. Phần tăng nằm ở thời gian chờ.
- **Khu vực 165 cần xem riêng.** Thời gian xử lý trung bình là 52 phút, các khu khác là 23–31 phút. Chênh lệch đến từ một nhóm đơn rất chậm, vì trung vị chỉ 14 phút.
- **Khối lượng điển hình** là 16 đơn và 8,6 km mỗi ngày cho một tài xế.

**Ý nghĩa:** không nên đánh giá tài xế bằng thời gian từ nhận đến giao. Nếu dữ liệu của Green SM Express có mẫu tương tự, giảm số đơn mỗi lô hoặc đổi thứ tự giao đáng được thử trước.

**Giới hạn:** cách tách giả định tài xế làm lần lượt từng đơn. Phần *xử lý* của đơn đầu còn gồm phân loại hàng, di chuyển từ kho và thời gian nghỉ.

## 7. Chất lượng dữ liệu theo tầng

| Tầng | Nội dung | Số dòng |
|---|---|---:|
| Bronze | Dữ liệu gốc, thêm mã dòng và tên tệp nguồn | 3.475.226 |
| Silver | Chuẩn hóa kiểu dữ liệu, gắn cờ, chia theo ngày | 3.465.306 |
| Cách ly | Chuyến ngoài phạm vi, kèm lý do | 9.920 |
| Gold 1 | Ngày × khu đón × khu trả | 260.580 |
| Gold 2 | Khu vực × giờ, có ghi số 0 | 194.928 |

**Nguyên tắc: gắn cờ thay vì xóa.** Chuyến có cước sai vẫn là một lượt đón hợp lệ. Mỗi mục đích dùng một điều kiện lọc riêng: 3.266.216 chuyến dùng được cho thời gian và quãng đường, 3.269.377 chuyến cho cước.

| Vấn đề trong silver | Số dòng | Cách xử lý |
|---|---:|---|
| Cặp cước và hoàn cước | 103.354 | Loại cả hai dòng khi tính cước |
| Quãng đường ≤ 0 | 89.402 | Loại khi phân tích quãng đường |
| Cước âm nhưng tổng tiền dương | 81.395 | Tách riêng, gần như toàn bộ là chuyến Flex Fare |
| Tổng tiền âm, không có dòng đối ứng | 11.180 | Loại khi tính cước |
| Thời lượng ≤ 0 hoặc trên 3 giờ | 3.367 | Loại khi phân tích thời gian |

Một chuyến có thể có nhiều vấn đề. "Hoàn cước" là cách hiểu hợp lý nhất cho các cặp dòng trùng chuyến và trái dấu tổng tiền, nguồn dữ liệu không ghi rõ lý do.

**Kiểm tra:** silver cộng phần cách ly khớp bronze cả về số dòng và tổng tiền. Ghi lại riêng ngày 15/01 không làm đổi kết quả. Tổng lượt đón của hai bảng gold khớp silver.

## 8. Đề xuất cho Green SM

| Ưu tiên | Việc cần làm | Dữ liệu cần có | Đo bằng |
|---|---|---|---|
| 1 | Dự báo lượt đón theo khu vực × giờ | Vài tháng dữ liệu, lịch lễ, thời tiết | WAPE, sai số giờ cao điểm |
| 2 | Theo dõi riêng thời gian chờ và xử lý đơn | Giờ đặt, nhận, lấy hàng, giao, cam kết | Trung vị, p90, tỷ lệ đúng hẹn |
| 3 | Cảnh báo theo luồng khi dữ liệu đến trễ | Giờ xảy ra và giờ nhận sự kiện | Độ trễ, số cảnh báo sai mỗi ngày |
| 4 | Hỗ trợ điều phối xe | Yêu cầu, hủy, vị trí xe rỗi | Thời gian chờ p90, km chạy rỗng |

Với ưu tiên 1, mức cần vượt là cách đoán *cùng giờ tuần trước*, có WAPE **25,2%** trong tuần 25–31/01. Bảng Gold 2 đã sẵn sàng làm đầu vào.

## 9. Kết luận

- **Về kỹ thuật.** Đã xây được luồng batch và streaming đối chiếu được với nhau, đọc execution plan để tối ưu, và phân tầng dữ liệu có kiểm tra.
- **Về nghiệp vụ.** Cách định nghĩa chỉ số ảnh hưởng lớn đến kết luận, rõ nhất ở thời gian giao hàng và doanh thu.
- **Còn thiếu.** Streaming mới chạy trên dữ liệu phát lại, độ trễ là giả lập. Bài LaDe-D chưa có chính sách xóa trạng thái. Toàn bộ phép đo chạy trên một máy, chưa thử trên cụm.

## Tài liệu và mã nguồn

- **Dữ liệu:** [NYC TLC Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [từ điển dữ liệu](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf) · [Cainiao LaDe-D](https://huggingface.co/datasets/Cainiao-AI/LaDe-D) · [dữ liệu mẫu](../sample_data/README.md)
- **Spark 3.5:** [Structured Streaming](https://spark.apache.org/docs/3.5.8/structured-streaming-programming-guide.html) · [applyInPandasWithState](https://spark.apache.org/docs/3.5.10/api/python/reference/pyspark.sql/api/pyspark.sql.GroupedData.applyInPandasWithState.html)
- **Notebook Taxi:** [EDA](../notebooks/day2_taxi_eda.ipynb) · [tối ưu](../notebooks/day2_spark_tuning.ipynb) · [phân tầng](../notebooks/day2_taxi_layers.ipynb) · [watermark](../notebooks/day2_watermark.ipynb) · [Delta Lake](../notebooks/day2_delta_lake.ipynb)
- **Notebook LaDe-D:** [EDA](../notebooks/day2_lade_eda.ipynb) · [hành trình](../notebooks/day2_lade_routes.ipynb)
- **Cách chạy lại:** [README](../README.md)
