# Day 1 Report: Quy trình Data Science và bài toán ML trong hệ sinh thái Vingroup

**Ngày:** 18/12/2026

**Mục đích:** Tóm tắt lĩnh vực kinh doanh của một số đơn vị trong hệ sinh thái Vingroup và cách tiếp cận bài toán Data Science/ML có thể phát sinh ở từng lĩnh vực. Các ví dụ ML là hướng nghiên cứu, **không phải thông tin về hệ thống nội bộ đang triển khai**.

## 1. Hệ sinh thái Vingroup: hiểu đúng hoạt động kinh doanh

Vingroup hoạt động trên nhiều trụ cột, gồm công nghiệp – công nghệ, bất động sản và dịch vụ, hạ tầng, năng lượng xanh, văn hóa – thể thao và doanh nghiệp xã hội. Sáu đơn vị dưới đây tạo ra những loại dữ liệu và quyết định khác nhau. Theo [tài liệu cơ cấu Vingroup tháng 12/2026](https://ircdn.vingroup.net/storage/Uploads/0_Quan%20he%20co%20dong/0_Vingroup_2026/T12/2026.12_Vingroup%20Corporate%20Presentation.pdf#page=7), lợi ích của Vingroup tại Green SM là 5% tính đến 30/09/2026; vì vậy báo cáo gọi chung là *đơn vị trong hệ sinh thái*, không mặc định tất cả là công ty con.

| Đơn vị | Hoạt động, sản phẩm hoặc dịch vụ chính | Loại quyết định có thể dùng dữ liệu |
|---|---|---|
| [Vinhomes](https://vinhomes.vn/vi) | Phát triển, quản lý khu đô thị; căn hộ, biệt thự, nhà phố thương mại | Dự báo nhu cầu theo dự án; tìm khách phù hợp; vận hành tòa nhà |
| [VinFast](https://vinfastauto.com/vn_vi/san-pham) | Ô tô điện, xe máy điện, xe buýt điện và dịch vụ liên quan | Dự báo nhu cầu xe; chất lượng sản xuất; bảo trì, hỗ trợ khách |
| [Vinpearl](https://vinpearl.com/vi/about-us) | Khách sạn, resort, vui chơi giải trí, golf, hội nghị | Dự báo công suất; gợi ý điểm đến; bố trí nhân sự |
| [Vinmec](https://www.vinmec.com/vie/bai-viet/gioi-thieu-ve-he-thong-y-te-vinmec-vi) | Bệnh viện, phòng khám, chăm sóc sức khỏe | Dự báo lượng khám; xếp lịch; hỗ trợ chuyên môn có giám sát |
| [GSM / Green SM](https://greensm.com/vn-vi/about) | Nền tảng di chuyển bằng xe điện; ô tô, xe máy và giao hàng | Dự báo chuyến; ETA; điều phối; phát hiện sự cố |
| [Vinschool](https://vinschool.edu.vn/tuyen-sinh/cau-hoi-thuong-gap/) | Hệ thống giáo dục từ mầm non đến trung học | Dự báo tuyển sinh; phân tích phản hồi; hỗ trợ học tập |

Điểm chung của các đơn vị là có dữ liệu giao dịch, hành vi hoặc vận hành. Khác biệt lớn nằm ở **đơn vị quan sát**, **thời điểm ra quyết định** và **chi phí sai**: sai dự báo công suất phòng khác với bỏ sót dấu hiệu lỗi xe hoặc đưa ra nhận định thiếu căn cứ về bệnh nhân/học sinh. Vì vậy phải định nghĩa bài toán trước khi chọn thuật toán.

## 2. Quy trình Data Science từ thu thập đến giám sát

### Bước 1 — Xác định quyết định và thiết kế nhãn

Viết câu hỏi thành dạng có thể đo: *ai cần quyết định gì, lúc nào, cho đối tượng nào, và kết quả tốt được đo bằng gì?* Ví dụ: “lúc 6 giờ, dự báo số yêu cầu đặt xe trong từng khu vực cho mỗi giờ tiếp theo để bố trí xe”. Xác định một dòng dữ liệu là **khu vực–giờ**, nhãn là số chuyến phát sinh trong giờ dự báo, còn đặc trưng chỉ lấy từ trước 6 giờ. Với dự đoán khách hủy chuyến tại lúc đặt xe, trạng thái hoặc lý do hủy ghi sau đó không được làm đặc trưng.

Ghi rõ cửa sổ quan sát, cửa sổ dự đoán, độ trễ dữ liệu, chi phí false positive/false negative và baseline hiện tại. Nếu nhãn cần 30 ngày mới biết, các bản ghi mới hơn 30 ngày chưa thể tùy tiện gán là âm tính. Mục tiêu ML (sai số, xác suất, xếp hạng) phải nối với mục tiêu nghiệp vụ (thời gian chờ, tỷ lệ lấp đầy, lỗi được phát hiện).

### Bước 2 — Thu thập, kiểm kê và quản trị dữ liệu

Lập danh mục nguồn: giao dịch, CRM, ứng dụng, lịch đặt, cảm biến, ảnh, văn bản hỗ trợ. Với mỗi nguồn cần biết chủ sở hữu, khóa định danh, `event_time` (khi sự kiện xảy ra), `ingestion_time` (khi hệ thống nhận được), đơn vị đo, tần suất cập nhật, tỷ lệ thiếu và quyền sử dụng. Hai thời điểm này khác nhau: dữ liệu tới muộn có thể có `event_time` trước mốc dự đoán nhưng chưa hề có sẵn khi quyết định thực tế được đưa ra.

Lưu bản thô có phiên bản; ghi quy tắc ghép bảng để tránh nhân đôi bản ghi. Chỉ lấy dữ liệu phục vụ mục đích đã định và hạn chế thông tin cá nhân không cần thiết. Với dữ liệu Vinmec và Vinschool, việc truy cập, tách định danh và đánh giá mục đích sử dụng cần được kiểm soát chặt hơn. Ở giai đoạn này nên kiểm tra schema, lỗi định dạng, giá trị ngoài phạm vi vật lý và bản ghi trùng theo quy tắc cố định. Chưa dùng thống kê toàn bộ tập để quyết định cách điền khuyết hay chọn đặc trưng.

### Bước 3 — Chia tập **trước khi fit tiền xử lý**

Chia dữ liệu gốc thành train, validation và test theo cách mô phỏng triển khai:

- **Theo thời gian** cho dự báo và hành vi: train trước, validation sau, test ở giai đoạn mới nhất. Rolling backtest qua nhiều mốc cho biết mô hình có ổn định theo mùa hay không.
- **Theo thực thể** khi cần tổng quát sang người, xe, cơ sở hoặc lô sản xuất mới: mọi bản ghi của cùng thực thể phải nằm trong cùng một phần chia. Ảnh crop từ cùng ảnh gốc hay các khung hình sát nhau cũng phải đi cùng nhau.
- **Stratified split** khi bài toán phân loại có lớp hiếm và các mẫu tương đối độc lập; vẫn phải giữ nguyên nhóm hoặc thời gian nếu đó là cấu trúc quan trọng hơn tỷ lệ lớp.

**Nguyên tắc leakage:** Bộ điền khuyết, scaler, encoder, vocabulary, PCA, feature selection, target encoding và resampling phải `fit` trên train, rồi `transform` validation/test. Trong cross-validation, chúng nằm bên trong từng fold. Target encoding cần tính out-of-fold. Không dùng nhãn tương lai, thống kê toàn kỳ hoặc kết quả test để thiết kế feature. Chỉ sau khi khóa lựa chọn mô hình mới đánh giá test một lần; nếu tiếp tục sửa theo test, cần một test mới.

### Bước 4 — Khám phá và trực quan hóa trên train

EDA trả lời ba câu: dữ liệu có đáng tin không, có quy luật nào đáng học, và có nhóm nào dễ bị bỏ sót? Kiểm tra số bản ghi theo thời gian/nguồn, tỷ lệ thiếu, ngoại lệ, phân bố nhãn, tương quan hợp lý, mùa vụ và khác biệt theo khu vực/cơ sở. Biểu đồ cần gắn với câu hỏi: histogram/boxplot cho phân bố và outlier; line chart cho xu hướng; heatmap giờ–khu vực cho Green SM; funnel cho hành trình khách; biểu đồ missingness theo nguồn; biểu đồ tỷ lệ nhãn theo phân khúc.

Trực quan hóa cũng cần sau huấn luyện để phân tích residual, confusion matrix, precision–recall curve, calibration và lỗi theo nhóm; sau triển khai để theo dõi drift. Không dựa vào một biểu đồ để khẳng định quan hệ nhân quả. Nếu muốn biết thay đổi giao diện có làm tăng đặt phòng, cần A/B test hoặc thiết kế kiểm định phù hợp, không chỉ so sánh trước–sau.

### Bước 5 — Làm sạch và tạo đặc trưng

Phân biệt **lỗi dữ liệu** với **giá trị hiếm nhưng thật**. Tọa độ sai, đơn vị tiền tệ lẫn lộn, timestamp đảo chiều là lỗi cần sửa hoặc loại có ghi lý do. Đơn hàng lớn hoặc tín hiệu cảm biến lạ có thể chính là trường hợp quan trọng; xóa mọi outlier sẽ làm mất tín hiệu. Với biến số, thử median imputation, cờ `is_missing`, log transform hoặc robust scaling; ngưỡng winsorization học trên train. Với category, one-hot khi ít mức, hashing/embedding khi nhiều mức; có nhóm `unknown` cho category mới. Với thời gian, forward fill chỉ lấy giá trị **quá khứ** trong cùng đối tượng, không backfill từ tương lai.

Feature phải phù hợp kiểu dữ liệu: lag và rolling mean từ quá khứ cho dự báo; tần suất, độ mới, chuỗi phiên cho hành vi; thống kê theo thiết bị/ca cho cảm biến; TF-IDF hoặc embedding cho văn bản; ảnh chuẩn hóa kích thước và augmentation chỉ trên train. Kiểm tra feature có thực sự sẵn vào lúc suy luận, không chỉ có trong bảng offline. Quản lý phiên bản dữ liệu, feature và định nghĩa nhãn để tái lập kết quả.

**Mất cân bằng được xử lý tại bước này và bước chọn loss/ngưỡng**, không làm thay đổi validation/test. Trước hết đếm số ca dương tuyệt đối, kiểm tra độ tin cậy của nhãn và tỷ lệ thật khi triển khai. Có thể thu thêm ca hiếm, dùng class weights, focal loss, undersampling hoặc oversampling/SMOTE **chỉ trong train/fold**. SMOTE không phù hợp mặc định cho chuỗi thời gian, nhiều category hoặc dữ liệu có ràng buộc vật lý. Với ảnh, augmentation phải giữ nguyên ý nghĩa nhãn. Sau resampling phải kiểm tra calibration trên validation có tỷ lệ lớp tự nhiên.

### Bước 6 — Huấn luyện, đánh giá và kiểm định

Bắt đầu bằng baseline dễ giải thích: dự báo theo mùa, danh sách phổ biến, quy tắc nghiệp vụ, hồi quy tuyến tính hoặc logistic regression. Chọn loss để huấn luyện và metric theo quyết định; hai thứ có thể khác nhau. Với lớp hiếm, xem precision, recall, PR-AUC, số cảnh báo/ngày và chi phí ở **ngưỡng vận hành**; ROC-AUC cao vẫn có thể cho rất nhiều cảnh báo sai. Với dự báo, báo MAE/RMSE, sai số theo horizon và khoảng dự báo; với ranking, báo NDCG@K/Recall@K và tỷ lệ sản phẩm được phủ. Luôn phân tích theo cơ sở, thời gian và nhóm đối tượng.

Kiểm định giả thuyết khi cần kết luận một khác biệt đáng tin: mô hình mới có cải thiện so với baseline, hay thay đổi sản phẩm có nâng kết quả kinh doanh. Chốt trước chỉ số chính, đơn vị so sánh, cỡ mẫu và thời gian. Dùng paired bootstrap theo người/ngày/thiết bị phù hợp để ước lượng khoảng tin cậy; A/B test để đo tác động khi có thể ngẫu nhiên hóa. Báo **độ lớn tác động và khoảng tin cậy**, không chỉ p-value. Nhiều phép thử hoặc tuning lặp lại trên một validation có thể làm kết quả lạc quan giả.

### Bước 7 — Triển khai và giám sát

Kiểm tra độ trễ cập nhật dữ liệu, latency, chi phí suy luận, trường hợp thiếu feature và cơ chế fallback. Shadow mode cho phép chạy dự đoán trên dữ liệu thật trước khi tác động quyết định. Khi mở rộng, theo dõi ba lớp: **dữ liệu** (schema, missingness, drift), **mô hình** (metric khi nhãn đến, calibration, lỗi theo nhóm) và **kinh doanh** (thời gian chờ, chuyển đổi, chi phí, sự hài lòng). Drift là tín hiệu cần điều tra; chưa đủ để kết luận phải retrain. Lưu ca dự đoán sai được chuyên gia xác minh để cải thiện nhãn và mô hình.

## 3. Chọn phương pháp ML theo loại bài toán

| Bài toán và ví dụ | Bắt đầu bằng | Khi nào chuyển sang model khác | Loss / metric chính |
|---|---|---|---|
| **Dự báo nhu cầu:** chuyến Green SM, phòng Vinpearl, lượt khám Vinmec | Seasonal naive, ETS/ARIMA | Boosting với lag/calendar khi nhiều chuỗi và biến ngoại sinh; deep forecasting khi dữ liệu rất lớn | MAE/MSE/quantile loss; MAE, WAPE, coverage khoảng dự báo |
| **Phân loại xác suất:** hủy chuyến, vắng lịch, churn | Logistic regression | Gradient boosting cho bảng có phi tuyến; neural model khi kết hợp văn bản/ảnh/chuỗi | Binary cross-entropy, weighted BCE hoặc focal; PR-AUC, recall, calibration |
| **Gợi ý/xếp hạng:** dự án Vinhomes, xe VinFast, điểm đến Vinpearl | Quy tắc phù hợp + phổ biến theo nhóm | Content-based khi item mới; collaborative filtering khi tương tác đủ dày; Learning to Rank khi có log hiển thị | Pointwise BCE, pairwise BPR, listwise; NDCG@K, Recall@K, chuyển đổi |
| **ETA và điều phối:** Green SM | Khoảng cách + trung bình theo giờ/vùng | Boosting dự đoán ETA; sau đó tối ưu ghép cặp/tuyến dưới ràng buộc | MAE/Huber/quantile; thời gian chờ, tỷ lệ hoàn thành |
| **Bất thường:** thiết bị xe, tòa nhà, giao dịch | Ngưỡng nghiệp vụ + seasonal residual | Có nhãn: classifier; ít nhãn: Isolation Forest/One-Class SVM; dữ liệu phức tạp: autoencoder | BCE hoặc reconstruction MAE/MSE; precision@budget, recall lỗi |
| **Ảnh chất lượng:** kiểm tra linh kiện/cơ sở | Quy trình kiểm tra có nhãn | CNN/ViT fine-tuning; detector/segmentation khi cần vị trí lỗi; one-class visual anomaly khi chỉ có ảnh bình thường | Cross-entropy, focal, box loss, Dice; recall, mAP, IoU |
| **Văn bản:** phản hồi, ticket, tài liệu | TF-IDF + Logistic Regression/BM25 | Transformer/embedding khi cần ngữ cảnh và tìm kiếm ngữ nghĩa | Cross-entropy/BCE; macro-F1, Recall@K, chất lượng trả lời |

**Hiểu loss:** MSE `mean((y−ŷ)²)` phạt mạnh lỗi lớn; MAE `mean(|y−ŷ|)` bền hơn với outlier; Huber kết hợp hai kiểu; quantile loss tạo dự báo phân vị để dự phòng công suất. Binary cross-entropy `−mean[y log p+(1−y)log(1−p)]` học xác suất; weighted BCE/focal dành thêm trọng số cho ca quan trọng hoặc khó nhưng cần kiểm tra calibration. BPR `−log σ(score_positive−score_negative)` học thứ tự; Dice loss chú ý vùng lỗi nhỏ trên ảnh. Loss là mục tiêu tối ưu trong train, còn metric và ngưỡng phục vụ quyết định thực tế.

### Phát hiện bất thường cần chọn theo nhãn và cấu trúc dữ liệu

Nếu đã có nhãn lỗi đáng tin, **supervised classifier** thường là lựa chọn đầu tiên dù lớp dương hiếm. Nếu chỉ có mẫu bình thường, thử Isolation Forest cho bảng, One-Class SVM cho tập vừa đã scale hoặc autoencoder khi cấu trúc phức tạp. Với chuỗi theo mùa, dùng residual sau khi trừ mức bình thường theo giờ/ngày rồi phát hiện vượt ngưỡng hoặc change point. Với mạng giao dịch, xét quan hệ trên đồ thị. Ngưỡng cảnh báo phải gắn với số trường hợp đội vận hành xử lý được; đánh giá bằng số lỗi phát hiện, false alarms/ngày và phát hiện sớm bao lâu. Reconstruction error thấp không chứng minh an toàn: một autoencoder quá mạnh có thể tái tạo cả lỗi.

### Y tế và giáo dục cần đánh giá riêng

Dự báo lượng khám hoặc tuyển sinh là bài toán vận hành tương đối giống các ngành khác. Mô hình liên quan chẩn đoán hoặc hỗ trợ học sinh đòi hỏi nhãn do chuyên gia định nghĩa, kiểm tra sai lệch theo nhóm, giải thích được giới hạn và quy trình người có chuyên môn xem xét. Với y tế, bỏ sót ca quan trọng có thể đắt hơn cảnh báo sai; cần đo sensitivity ở mức specificity chấp nhận được và thẩm định ngoài cơ sở phát triển. Với học sinh, không dùng một điểm dự đoán đơn lẻ để gắn nhãn năng lực hay tự động quyết định can thiệp.

## 4. Khi nào và cách tối ưu mô hình

Chỉ tuning khi baseline, split, nhãn và pipeline đã đúng. Nếu lỗi chủ yếu đến từ dữ liệu thiếu, nhãn sai hoặc feature không có lúc phục vụ, grid search khó giải quyết. Làm **error analysis trước**: lỗi tập trung ở nhóm nào, thời điểm nào, sản phẩm mới hay điều kiện ngoại lệ nào? Sau đó ưu tiên sửa dữ liệu/feature, chọn loss/ngưỡng, rồi mới tăng độ phức tạp mô hình.

**Tối ưu siêu tham số:** Random search là điểm đầu hợp lý; Bayesian optimization hoặc successive halving khi mỗi lần huấn luyện đắt; grid search cho không gian nhỏ. Dùng validation hoặc cross-validation đúng cấu trúc thời gian/nhóm và early stopping. Với boosting, thử learning rate, số cây, độ sâu/số lá, min samples và regularization. Với dự báo, lag, cửa sổ và horizon có thể quan trọng hơn tham số nhỏ. Ghi version dữ liệu, feature, seed, tham số, thời gian chạy và metric. Tuning quá nhiều vòng trên cùng validation cũng gây overfit; test cuối cùng vẫn phải giữ độc lập.

**Tối ưu thời gian và chi phí:** Đo thời gian theo từng công đoạn trước khi sửa: đọc dữ liệu, join, tạo feature, huấn luyện, dự đoán. Dùng định dạng cột như Parquet, lọc cột và thời gian sớm, partition theo khóa truy vấn phù hợp, cache chỉ bảng được dùng lại, tránh tính lặp. Lấy mẫu có kiểm soát để thử ý tưởng và bỏ phương án yếu, rồi huấn luyện đầy đủ cho phương án đã chọn. Với tập lớn, dùng batch/mini-batch, parallelism phù hợp, early stopping và giới hạn không gian tìm kiếm; không tăng số worker nếu chi phí trao đổi dữ liệu lớn hơn lợi ích. Khi phục vụ, cân nhắc precompute gợi ý, batch inference, model nhỏ hơn hoặc quantization nếu độ trễ/chi phí là nút thắt; phải kiểm tra chất lượng sau tối ưu. Mục tiêu là **chất lượng đủ tốt trong ràng buộc thời gian, bộ nhớ và tiền**, không chỉ điểm offline cao nhất.

**Kiểm định tác động:** Một mô hình mới tốt hơn 0,5% trên validation chưa chắc đáng triển khai. Cần khoảng tin cậy, mức cải thiện theo phân khúc, latency, chi phí vận hành và A/B test khi có thể. Đặt guardrail để một nhóm quan trọng không giảm mạnh dù điểm trung bình tăng. Mục 5 nêu cách kiểm tra riêng khả năng chạy tốt trên dữ liệu mới.

## 5. Model có còn tốt trên dữ liệu mới không?

Đánh giá phải bao trùm **toàn bộ pipeline**: quy tắc lấy dữ liệu, làm sạch, tạo feature, model, ngưỡng và bước ra quyết định. Một thuật toán tốt trên dữ liệu cũ vẫn có thể thất bại nếu nguồn dữ liệu đổi định dạng, nhãn đổi nghĩa, sản phẩm mới xuất hiện hoặc feature online tới muộn. Không dùng một điểm test duy nhất làm bằng chứng cho mọi điều kiện tương lai.

**Trước triển khai — kiểm tra khả năng tổng quát:**

1. Giữ một tập **out-of-time** gần thời điểm triển khai, chưa được dùng để chọn feature, model hay ngưỡng. Với dữ liệu thời gian, chạy nhiều vòng *rolling-origin backtest*: ở mỗi vòng chỉ fit pipeline trên quá khứ và dự đoán giai đoạn tiếp theo. Chừa `gap` nếu feature/nhãn có độ trễ hoặc cửa sổ quan sát giao nhau. Báo trung bình **và vòng tệ nhất**, không chỉ vòng tốt nhất. [TimeSeriesSplit của scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).
2. Kiểm tra **out-of-group** theo mục tiêu thật: cơ sở Vinpearl mới, dòng xe/lô sản xuất VinFast mới, khu vực Green SM mới hoặc nhóm khách chưa gặp. Chia theo thực thể khi cần đo khả năng tổng quát sang thực thể mới; kiểm tra riêng sản phẩm/khách hàng mới với bài toán gợi ý.
3. So model với baseline trên **cùng các lát dữ liệu**. Báo metric chính, khoảng tin cậy, calibration, latency và chi phí; phân tích theo mùa, vùng, nhóm khách, tỷ lệ nhãn và điều kiện hiếm. Một điểm trung bình tăng nhưng vòng gần nhất hoặc nhóm quan trọng giảm mạnh là tín hiệu chưa nên triển khai.
4. Kiểm tra tính nhất quán **train–serving**: cùng một sự kiện đầu vào phải tạo feature và dự đoán tương ứng ở offline và online. So schema, missingness, đơn vị đo, thời điểm feature có mặt và phân bố đầu vào. Phân bố khác đi là tín hiệu điều tra, không tự nó chứng minh chất lượng dự đoán đã giảm. [Google Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml/).

**PBO khi đã thử rất nhiều phương án:** Probability of Backtest Overfitting (PBO) được đề xuất trong nghiên cứu về chiến lược tài chính. Ý tưởng của CSCV là chia dữ liệu lịch sử thành các khối, chọn phương án thắng trên phần *in-sample*, rồi đo tần suất phương án ấy xếp dưới mức trung vị trên phần *out-of-sample*. Tần suất cao cho thấy quá trình chọn phương án dễ bị overfit do thử nhiều cấu hình. Có thể dùng như **chẩn đoán bổ sung** nếu đã thử nhiều mô hình/chính sách trên cùng lịch sử và có log đầy đủ các thử nghiệm. PBO không phải “xác suất model chắc chắn hỏng sau triển khai”; việc ghép các khối thời gian cũng có thể không phản ánh thứ tự triển khai hoặc mùa vụ. Do đó vẫn cần out-of-time holdout và rolling backtest. [Bailey và cộng sự, *The Probability of Backtest Overfitting*](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf#page=13).

**Sau triển khai — xác nhận bằng dữ liệu thật:** Chạy shadow mode hoặc champion–challenger trước khi chuyển quyết định sang model mới. Khi nhãn thực đến, tính lại metric theo tuần/tháng và từng phân khúc; theo dõi calibration, số cảnh báo, độ trễ và kết quả kinh doanh. Đặt trước ngưỡng điều tra/rollback, ví dụ metric giảm liên tục qua nhiều cửa sổ hoặc tỷ lệ lỗi ở nhóm rủi ro vượt mức được chấp nhận; mức cụ thể phải do nghiệp vụ quyết định. Khi chất lượng giảm, phân biệt lỗi pipeline, drift dữ liệu, nhãn thay đổi và thay đổi hành vi trước khi retrain. Với thay đổi tác động đến người dùng, A/B test là bước đánh giá tác động cuối cùng nếu có thể thực hiện an toàn. [Google, hướng dẫn giám sát model](https://developers.google.com/machine-learning/managing-ml-projects/production).

## 6. Khung áp dụng ngắn cho từng đơn vị

| Đơn vị | Bài toán khởi đầu để thảo luận | Dữ liệu cần xác nhận | Cách đo giá trị |
|---|---|---|---|
| Vinhomes | Dự báo nhu cầu tư vấn theo dự án; xếp hạng dự án phù hợp | Yêu cầu tư vấn, ngân sách, dự án còn mở, lịch sử hiển thị | Tỷ lệ đặt lịch/tư vấn, chất lượng lead; không chỉ click |
| VinFast | Dự báo nhu cầu theo dòng xe; cảnh báo lỗi/kiểm tra chất lượng | Đơn hàng, lô/thiết bị, ảnh/sensor và nhãn lỗi | Sai số dự báo; lỗi bỏ sót, cảnh báo sai, thời gian kiểm tra |
| Vinpearl | Dự báo công suất phòng; gợi ý điểm đến | Booking, hủy, lịch lễ, giá, tồn phòng, lượt xem | Công suất, tỷ lệ đặt, hủy, doanh thu sau chi phí |
| Green SM | Dự báo nhu cầu theo giờ/vùng; ETA, điều phối | Yêu cầu xe, vị trí, thời gian, trạng thái tài xế | Thời gian chờ, hoàn thành chuyến, quãng đường rỗng |
| Vinmec | Dự báo lượt khám và hỗ trợ xếp lịch | Lịch hẹn, chuyên khoa, năng lực phục vụ, quy tắc dữ liệu | Thời gian chờ, công suất; an toàn và giám sát chuyên môn |
| Vinschool | Dự báo tuyển sinh; phân tích phản hồi | Đăng ký, cơ sở, chương trình, phản hồi được phép dùng | Sai số dự báo, tốc độ xử lý; tác động tới học sinh |

Các ví dụ trên cần được kiểm tra với người phụ trách nghiệp vụ và dữ liệu thực tế trước khi lập dự án. Một bài toán đầu tiên tốt nên có quyết định rõ, nhãn đủ tin cậy, baseline đo được và phạm vi thử nghiệm nhỏ.

## 7. Checklist chốt trước khi đưa một model vào dùng

1. Quyết định, đối tượng, thời điểm dự đoán và chi phí sai đã được định nghĩa chưa?
2. Nguồn dữ liệu, quyền sử dụng, độ trễ và chất lượng nhãn đã được xác nhận chưa?
3. Split có đúng theo thời gian/nhóm không? Mọi bước học tiền xử lý có fit chỉ trên train/fold không?
4. EDA, kiểm tra mất cân bằng và phân tích lỗi đã bao phủ các nhóm quan trọng chưa?
5. Rolling backtest, out-of-time và out-of-group có cho thấy chất lượng ổn định trên dữ liệu mới không?
6. Model có vượt baseline theo metric nghiệp vụ, với khoảng tin cậy và chi phí chấp nhận được không?
7. Latency, bộ nhớ, phương án fallback, giám sát drift và người xử lý cảnh báo đã rõ chưa?
8. Tác động thực tế đã được kiểm định bằng thử nghiệm phù hợp, với guardrail cho nhóm rủi ro chưa?

## Nguồn tham khảo về lĩnh vực kinh doanh

- [Vingroup Corporate Presentation, tháng 12/2026](https://ircdn.vingroup.net/storage/Uploads/0_Quan%20he%20co%20dong/0_Vingroup_2026/T12/2026.12_Vingroup%20Corporate%20Presentation.pdf#page=51).
- [Vinhomes](https://vinhomes.vn/vi), [VinFast](https://vinfastauto.com/vn_vi/san-pham), [Vinpearl](https://vinpearl.com/vi/about-us).
- [Vinmec](https://www.vinmec.com/vie/bai-viet/gioi-thieu-ve-he-thong-y-te-vinmec-vi), [Green SM](https://greensm.com/vn-vi/about), [Vinschool](https://vinschool.edu.vn/tuyen-sinh/cau-hoi-thuong-gap/).
