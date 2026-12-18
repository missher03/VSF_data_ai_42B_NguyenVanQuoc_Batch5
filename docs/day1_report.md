# Day 1 Report: Quy trình dữ liệu và lựa chọn mô hình ML trong hệ sinh thái Vingroup

**Mục đích:** Tài liệu tự học khi bắt đầu làm việc, giúp nhận diện loại bài toán, thiết kế dữ liệu, chọn phương pháp học máy và đánh giá kết quả theo từng lĩnh vực kinh doanh.

**Ngày biên soạn:** 18/12/2026.
**Phạm vi:** Các tình huống ML dưới đây là ví dụ và đề xuất nghiên cứu từ thông tin kinh doanh công khai; không khẳng định các doanh nghiệp đang triển khai những mô hình này.

## Tóm tắt điều hành

Một bài toán ML tốt bắt đầu bằng quyết định kinh doanh cần cải thiện, thời điểm phải ra quyết định và chi phí của từng loại sai sót. Sau đó mới xác định dữ liệu, nhãn, mô hình và hạ tầng. Điểm quan trọng nhất của quy trình là **chia dữ liệu trước khi học bất kỳ tham số tiền xử lý nào**. Với bài toán theo thời gian, cần đóng băng mốc dự đoán và chỉ dùng thông tin có thể biết tại mốc đó. Những phép kiểm tra thuần túy như xem schema, kiểm tra định dạng hoặc loại bản ghi trùng theo quy tắc đã định trước có thể thực hiện trước chia tập; nhưng các phép học từ phân bố như điền khuyết bằng trung vị, chuẩn hóa, mã hóa danh mục, chọn đặc trưng, PCA và resampling phải `fit` trên train rồi `transform` validation/test.

Sáu nhóm bài toán xuyên suốt hệ sinh thái là: (1) dự báo và tối ưu nguồn lực; (2) xếp hạng, gợi ý và dự đoán chuyển đổi; (3) phát hiện bất thường và bảo trì; (4) thị giác máy tính và kiểm soát chất lượng; (5) NLP, tìm kiếm và xử lý phản hồi; (6) y tế, giáo dục và các quyết định cần giám sát chuyên môn. Mỗi nhóm có cách tạo nhãn, loss và chỉ số đánh giá khác nhau. Không nên áp dụng một thuật toán cho mọi công ty chỉ vì cùng có dữ liệu khách hàng.

## 1. Bối cảnh kinh doanh và cách phân loại bài toán

Vingroup công bố sáu trụ cột hoạt động: công nghiệp – công nghệ, bất động sản và dịch vụ, hạ tầng, năng lượng xanh, văn hóa – thể thao, và doanh nghiệp xã hội. Những đơn vị được xem xét trong báo cáo gồm Vinhomes (phát triển và quản lý bất động sản), VinFast (xe điện), Vinpearl (du lịch, lưu trú, giải trí), Vinmec (y tế), Vinschool (giáo dục) và GSM/Green SM (nền tảng di chuyển điện). Theo tài liệu cơ cấu của Vingroup, tỷ lệ lợi ích tại Green SM là 5% vào ngày 30/09/2026; vì vậy báo cáo dùng cụm “đơn vị trong hệ sinh thái” thay vì gọi đồng loạt là công ty con. [Vingroup – cơ cấu doanh nghiệp](https://ircdn.vingroup.net/storage/Uploads/0_Quan%20he%20co%20dong/0_Vingroup_2026/T12/2026.12_Vingroup%20Corporate%20Presentation.pdf#page=7).

Các sản phẩm cốt lõi được xác nhận trên trang chính thức: [Vinhomes](https://vinhomes.vn/vi), [VinFast](https://vinfastauto.com/vn_vi/san-pham), [Vinpearl](https://vinpearl.com/vi/about-us), [Vinmec](https://www.vinmec.com/vie/bai-viet/gioi-thieu-ve-he-thong-y-te-vinmec-vi), [Green SM](https://greensm.com/vn-vi/about) và [Vinschool](https://vinschool.edu.vn/tuyen-sinh/cau-hoi-thuong-gap/).

| Nhóm quyết định | Ví dụ tại các đơn vị | Đầu ra ML | Quyết định tiếp theo |
|---|---|---|---|
| Dự báo nhu cầu | Green SM: chuyến xe theo quận/giờ; Vinpearl: phòng theo ngày; Vinmec: lượt khám theo khoa | Số lượng và khoảng bất định | Bố trí xe, nhân sự, phòng, lịch |
| Xếp hạng/gợi ý | Vinhomes: dự án phù hợp; VinFast: mẫu xe; Vinpearl: điểm đến | Điểm phù hợp hoặc thứ hạng | Hiển thị, tư vấn, tiếp thị |
| Phân loại rủi ro | Khách rời bỏ dịch vụ; thiết bị có nguy cơ hỏng; lịch hẹn có nguy cơ vắng mặt | Xác suất sự kiện | Chủ động chăm sóc hoặc kiểm tra |
| Bất thường/chất lượng | Dữ liệu xe, thiết bị tòa nhà, giao dịch, ảnh sản xuất | Điểm bất thường hoặc vùng lỗi | Điều tra, bảo trì, kiểm định |
| Văn bản/tri thức | Phản hồi khách hàng, yêu cầu hỗ trợ, tài liệu nghiệp vụ | Chủ đề, nhãn, tài liệu liên quan | Phân tuyến, trả lời có kiểm tra |
| Chuyên biệt y tế/giáo dục | Hỗ trợ lịch khám, hỗ trợ học tập | Điểm hỗ trợ quyết định | Chuyên gia xem xét và can thiệp |

## 2. Xác định bài toán trước khi chạm dữ liệu

Mô tả bài toán bằng sáu câu: **ai** ra quyết định, **khi nào**, **đối tượng** nào, **hành động** nào có thể thay đổi, **kết quả** nào đo được và **giới hạn** nào phải tuân thủ. Ví dụ “dự báo nhu cầu xe” chưa đủ; cần nói “vào 6 giờ sáng, dự báo số yêu cầu đón trong từng ô địa lý cho mỗi giờ tiếp theo để điều xe, với chi phí thiếu xe lớn hơn chi phí dư xe”. Thiết kế này quyết định granularity, nhãn, khoảng dự báo, cách chia tập và loss.

Phân biệt dự đoán với tối ưu. Mô hình có thể dự đoán thời gian đón khách, xác suất hủy hoặc nhu cầu mỗi khu vực. Bộ tối ưu sau đó chọn phương án điều phối dưới các ràng buộc về số xe, ca làm, khoảng cách và mức dịch vụ. Đánh giá chỉ số dự báo không thay thế được đánh giá hiệu quả điều phối.

Xác định đơn vị quan sát: một khách hàng–ngày, một chuyến xe, một sản phẩm–tuần, một thiết bị–giờ hay một ảnh. Ghi rõ nhãn được biết sau bao lâu. Chỉ dùng đặc trưng có sẵn tại thời điểm phục vụ. Khi nhãn phát sinh muộn, cần khoảng đệm để tránh gán nhãn “không xảy ra” cho các trường hợp chưa đủ thời gian quan sát. Với dữ liệu phân nhóm, một người, xe hoặc cơ sở có thể xuất hiện nhiều lần; cách chia tập phải phản ánh mục tiêu triển khai cho đối tượng cũ hay đối tượng mới.

Chỉ số kinh doanh nên được viết cạnh chỉ số ML. AUC có thể cao nhưng không nói được chi phí chăm sóc khách hàng, công suất xe hay số lỗi bị bỏ sót. Trước khi huấn luyện, phải đặt baseline: quy tắc hiện tại, dự báo mùa vụ, danh sách phổ biến hoặc hồi quy đơn giản. So sánh với baseline giúp biết ML có tạo thêm giá trị hay không.

## 3. Thứ tự đúng của quy trình dữ liệu và chống leakage

**Bước 1 – Định nghĩa mốc dự đoán và nhãn.** Ví dụ dự báo khách hủy chuyến tại lúc đặt xe; các sự kiện sau lúc đặt, kể cả lý do hủy, không được làm đặc trưng. Tài liệu hóa cửa sổ quan sát, cửa sổ dự đoán và độ trễ dữ liệu.

**Bước 2 – Kiểm tra cấu trúc dữ liệu và áp dụng quy tắc bất biến.** Kiểm tra schema, kiểu dữ liệu, khóa, phạm vi hợp lệ, trùng lặp và nguồn dữ liệu. Có thể loại bản ghi hỏng theo quy tắc đã chốt độc lập với nhãn. Nếu quy tắc được chọn sau khi xem toàn bộ phân bố hoặc kết quả test, nó đã trở thành bước học và cần quyết định lại trên train.

**Bước 3 – Chia train/validation/test ngay ở cấp dữ liệu gốc.** Chia theo thời gian cho dự báo và hành vi; chia theo người/thiết bị/cơ sở khi mục tiêu là dự đoán cho thực thể chưa thấy; dùng stratification khi cần giữ tỷ lệ nhãn trong bài toán phân loại độc lập. Giữ một test cuối cùng chưa đụng đến. Nếu có nhiều ảnh của cùng bệnh nhân hoặc nhiều bản ghi của cùng xe, tất cả phải vào cùng một nhánh chia khi đo khả năng tổng quát sang thực thể mới.

**Bước 4 – Khám phá sâu trên train.** Vẽ phân bố, xu hướng thời gian, tỷ lệ thiếu, quan hệ giữa biến và nhãn. Có thể kiểm tra thống kê tổng quát trên validation/test để phát hiện lỗi giao nhận dữ liệu, nhưng không dùng phát hiện đó để chọn đặc trưng, ngưỡng hay biến đổi rồi vẫn tuyên bố test là độc lập.

**Bước 5 – Fit tiền xử lý trên train.** Trung vị/mode để điền khuyết, tham số scaling, từ điển category, danh sách từ vựng, PCA, bộ chọn biến, ngưỡng winsorization theo phân vị và bộ resampling đều chỉ học trên train. Trong cross-validation, các bước đó phải nằm **bên trong từng fold** của pipeline; fit một lần trên toàn train trước CV vẫn làm leakage giữa các fold.

**Bước 6 – Huấn luyện, chọn mô hình và ngưỡng trên validation.** Chọn loss, đặc trưng, siêu tham số, cách hiệu chỉnh xác suất và ngưỡng tác nghiệp bằng validation hoặc CV. Sau khi khóa thiết kế, có thể huấn luyện lại trên train+validation rồi đánh giá một lần trên test. Không điều chỉnh tiếp theo test; nếu cần, phải tạo một test mới ở thời gian tiếp theo.

**Bước 7 – Kiểm tra tính sẵn có lúc phục vụ.** Feature dùng trong notebook nhưng chỉ được cập nhật ngày hôm sau không thể dùng cho quyết định thời gian thực. Cần kiểm thử lệch giữa feature offline và online, giá trị thiếu khi API chạy và phiên bản định nghĩa feature.

### 3.1 Những dạng leakage dễ bỏ qua

**Temporal leakage:** Dùng doanh thu cả tháng để dự báo tuần đầu tháng; dùng số ngày tới lần bảo trì khi dự đoán hỏng hóc. **Target leakage:** Dùng trường được nhập sau khi có kết quả, như mã xử lý khiếu nại để dự báo khiếu nại có nghiêm trọng không. **Entity leakage:** Ảnh gần giống nhau của một bệnh nhân nằm ở cả train và test. **Preprocessing leakage:** Fit scaler, imputer, feature selection, SMOTE hoặc target encoding trước khi chia. **Evaluation leakage:** Chọn 20 mô hình theo điểm test rồi chỉ công bố mô hình tốt nhất.

## 4. Kiểm tra chất lượng, làm sạch và biểu diễn dữ liệu

Tạo “hợp đồng dữ liệu” cho mỗi bảng: khóa chính, thời gian sự kiện, thời gian ghi nhận, kiểu dữ liệu, đơn vị đo, khoảng hợp lệ, mức thiếu được chấp nhận, chủ sở hữu và lịch cập nhật. Phân biệt `event_time` với `ingestion_time`: dữ liệu tới muộn có thể làm mô hình dùng thông tin mà hệ thống thực tế chưa biết. Lưu dữ liệu thô không chỉnh sửa để có thể tái tạo và đối soát.

Giá trị thiếu có ba cơ chế thường gặp: thiếu gần như ngẫu nhiên, thiếu phụ thuộc biến quan sát, và thiếu phụ thuộc bản thân giá trị chưa quan sát. Không nên luôn điền bằng trung bình. Với biến số, thử trung vị, hằng số có ý nghĩa nghiệp vụ hoặc mô hình điền khuyết; thêm cờ `is_missing` khi bản thân việc thiếu có tín hiệu. Với thời gian, forward fill chỉ dùng giá trị quá khứ trong cùng đối tượng, có giới hạn khoảng cách; tuyệt đối không backfill từ tương lai. Với category, dùng nhóm `unknown` hoặc mã hóa có cơ chế xử lý category mới.

Ngoại lệ cần phân biệt **lỗi đo** và **giá trị hiếm nhưng thật**. Sai đơn vị tiền tệ, tọa độ ngoài phạm vi, timestamp đảo chiều là lỗi cần sửa hoặc loại theo quy tắc. Một đơn hàng giá trị lớn thật có thể rất quan trọng cho bài toán gian lận. Winsorization theo phân vị, biến đổi log, robust scaling hoặc mô hình ít nhạy với ngoại lệ có thể phù hợp hơn là xóa mọi điểm cực trị. Ngưỡng xử lý phải học trên train.

Dữ liệu danh mục có thể mã hóa one-hot khi ít mức; hashing khi số mức rất lớn; embedding cho mô hình sâu; target encoding phải tính **out-of-fold** để không đưa nhãn của chính dòng vào đặc trưng. Mã định danh khách hàng hoặc sản phẩm không nên xem như con số có thứ tự. Dữ liệu văn bản cần chuẩn hóa Unicode, tách cấu trúc và loại thông tin cá nhân không cần thiết. Ảnh cần thống nhất định dạng, độ phân giải, màu và phép tăng cường chỉ trên train. Tín hiệu cảm biến cần đồng bộ tần suất, xử lý mất gói và hiệu chuẩn đơn vị.

Lưu cả tỷ lệ dòng bị loại, lý do loại, tỷ lệ thiếu theo nguồn và theo thời gian. Nếu một chi nhánh có tỷ lệ thiếu cao hơn hẳn, mô hình có thể học sự khác biệt về quy trình ghi dữ liệu thay vì hành vi kinh doanh thực.

## 5. Tạo đặc trưng theo kiểu dữ liệu

**Dữ liệu bảng:** Tạo tỷ lệ, độ trễ, số lần gần đây, giá trị tích lũy, xu hướng và tương tác có ý nghĩa. Với Vinhomes có thể là khoảng giá khách quan tâm; với VinFast là lượt tư vấn theo dòng xe; với Vinpearl là thời gian từ tìm kiếm đến đặt phòng. Mọi thống kê lịch sử phải cắt tại thời điểm dự đoán. Rolling mean dùng cửa sổ quá khứ, không dùng cửa sổ centered chứa tương lai.

**Chuỗi thời gian:** Tạo lag ở các chu kỳ thích hợp, rolling statistics, ngày trong tuần, mùa, lễ và công suất. Khi dự báo nhiều bước, phân biệt biến biết trước tương lai (lịch, ngày lễ đã công bố) với biến chỉ biết sau (nhu cầu thực tế, thời tiết chưa dự báo). Đối với tần suất thấp hoặc dữ liệu mới, dùng mô hình phân cấp: toàn quốc → vùng → cơ sở; dự báo tại mức nhỏ phải cộng hợp lý lên mức lớn.

**Hành vi và gợi ý:** Tạo tương tác có timestamp, tần suất, độ mới, chuỗi phiên, nội dung sản phẩm. Sự kiện xem và mua mang ý nghĩa khác nhau, nhưng trọng số không nên chọn tùy tiện; đánh giá bằng nhãn và kết quả kinh doanh. Cần xử lý item mới và user mới bằng đặc trưng nội dung, mức phổ biến có điều kiện hoặc quy tắc nghiệp vụ.

**Văn bản:** Baseline TF-IDF và n-gram thường đủ tốt cho phân loại chủ đề nhỏ. Embedding giúp tìm kiếm ngữ nghĩa nhưng cần đánh giá tiếng Việt chuyên ngành, phủ định và từ viết tắt. **Ảnh:** Crop vùng quan tâm, resize, augment giữ nguyên nhãn; kiểm tra trùng ảnh và ảnh từ cùng một thực thể trước chia tập. **Đồ thị:** Quan hệ khách–sản phẩm, thiết bị–linh kiện hoặc khu vực–tuyến đường có thể biểu diễn bằng cạnh và đặc trưng lân cận, nhưng phải chống việc đưa cạnh tương lai vào graph train.

## 6. Khi nào cần trực quan hóa dữ liệu

Trực quan hóa không phải bước trang trí cuối báo cáo. Cần dùng tại các thời điểm: (1) sau khi nhận train để phát hiện lỗi schema và phân bố; (2) trước chọn mô hình để nhìn mùa vụ, phi tuyến, nhóm và độ lệch; (3) sau chia tập để so sánh train/validation/test theo thời gian, không dùng kết quả test để chỉnh mô hình; (4) khi phân tích lỗi để tìm phân khúc yếu; (5) sau triển khai để theo dõi drift và tác động.

Biểu đồ nên trả lời câu hỏi cụ thể. Histogram, boxplot và biểu đồ giá trị thiếu cho dữ liệu bảng; line chart và seasonal plot cho chuỗi thời gian; heatmap theo giờ–khu vực cho GSM; funnel cho hành trình khách; confusion matrix và precision–recall curve cho phân loại; calibration plot cho xác suất; residual plot cho hồi quy; lift chart cho chiến dịch; biểu đồ tỷ lệ cảnh báo sai theo thiết bị cho anomaly. Với bất cân bằng nặng, ROC curve có thể trông đẹp dù precision rất thấp; nên xem precision–recall curve và bảng số lượng cảnh báo thật.

Tránh “nhìn biểu đồ rồi kể chuyện nhân quả”. Một nhóm khách đặt phòng nhiều hơn sau chiến dịch có thể do mùa du lịch hoặc chính sách giá. Hình ảnh gợi ý giả thuyết; kiểm định và thiết kế thực nghiệm mới giúp đánh giá giả thuyết đó. Biểu đồ phải ghi đơn vị, khoảng thời gian, cỡ mẫu và các trường hợp bị loại.

## 7. Khi nào cần kiểm định giả thuyết và thiết kế thực nghiệm

Kiểm định giả thuyết phù hợp khi cần phân biệt tín hiệu thật với dao động mẫu: hai quy trình có khác nhau không, một tính năng mới có cải thiện chuyển đổi không, hay một mô hình mới có tốt hơn baseline đủ rõ để triển khai. Trước kiểm định cần xác định giả thuyết, biến kết quả chính, đơn vị ngẫu nhiên hóa, mức ý nghĩa, cỡ mẫu và thời gian chạy. Không nên thử nhiều metric rồi chỉ báo metric có p-value nhỏ nhất.

**A/B test** là lựa chọn mạnh khi có thể phân ngẫu nhiên người dùng, phiên, khu vực hoặc cơ sở mà không gây nhiễu chéo. Vinpearl có thể thử cách xếp hạng gói nghỉ dưỡng; Vinhomes có thể thử thứ tự nội dung tư vấn; GSM có thể thử chính sách điều phối ở cấp khu vực nếu kiểm soát được tương tác giữa các khu vực. Khi không thể ngẫu nhiên hóa, dùng thiết kế quan sát như difference-in-differences hoặc matching, nhưng phải nêu giả định và yếu tố gây nhiễu.

Với mô hình dự đoán, dùng bootstrap theo **đơn vị độc lập** (người, thiết bị, ngày hoặc cơ sở), không bootstrap từng bản ghi nếu nhiều bản ghi phụ thuộc nhau. So sánh cùng tập mẫu giữa hai mô hình bằng paired bootstrap hoặc kiểm định phù hợp. Báo khoảng tin cậy và độ lớn tác động, không chỉ p-value. Nhiều so sánh cần điều chỉnh hoặc một kế hoạch thử nghiệm trước. Với thời gian, backtesting nhiều giai đoạn cho thông tin ổn định hơn một lần chia ngẫu nhiên.

Trong y tế, kiểm định thống kê không thay thế đánh giá lâm sàng và thiết kế nghiên cứu phù hợp. Với giáo dục, thay đổi cách can thiệp phải xét tác động lên học sinh và nguy cơ bất bình đẳng. Một cải thiện trung bình có thể che đi việc chất lượng giảm ở nhóm quan trọng.

## 8. Dữ liệu mất cân bằng: nhận diện và xử lý

Mất cân bằng xuất hiện khi lỗi thiết bị, hủy chuyến, gian lận, bệnh hiếm hoặc khách rời bỏ dịch vụ ít hơn nhiều so với trường hợp bình thường. Vấn đề không chỉ là tỷ lệ nhãn 1:100; cần xét số lượng tuyệt đối của lớp hiếm, chi phí bỏ sót, độ tin cậy của nhãn và mức khác biệt giữa train với thực tế phục vụ. Không tự động cân bằng về 50/50.

**Ở cấp dữ liệu:** Thu thêm ca hiếm có nhãn tốt; xem xét undersampling lớp phổ biến khi rất lớn; oversampling hoặc SMOTE chỉ trong train/fold và chủ yếu cho đặc trưng số có cấu trúc phù hợp. SMOTE có thể tạo bản ghi không hợp lệ cho nhiều category, chuỗi thời gian, dữ liệu có ràng buộc vật lý hoặc các điểm hiếm cực đoan. Với ảnh, augment chỉ những phép không đổi bản chất nhãn. Không resample validation/test: chúng phải phản ánh tỷ lệ thực tế.

**Ở cấp mô hình:** Dùng class weights, sample weights hoặc focal loss khi mục tiêu là học kỹ ca khó; điều chỉnh ngưỡng theo chi phí bỏ sót và khả năng xử lý cảnh báo; calibration để xác suất còn có nghĩa sau khi đổi phân bố huấn luyện. Nếu oversample làm lệch prior, xác suất thô có thể không phản ánh prevalence thực tế.

**Ở cấp đánh giá:** Báo confusion matrix ở ngưỡng tác nghiệp, precision, recall, PR-AUC, số cảnh báo/ngày, số lỗi bỏ sót và chi phí. ROC-AUC chỉ là chỉ số bổ sung. Tính metric theo từng phân khúc, vì một mô hình có thể phát hiện tốt lỗi phổ biến ở nhà máy lớn nhưng bỏ sót lỗi hiếm ở cơ sở khác. Với 0 hoặc rất ít mẫu dương trong test, metric có độ bất định lớn; cần thêm dữ liệu hoặc báo giới hạn kết luận.

## 9. Phân loại, hồi quy và dự báo: chọn model và loss

**Hồi quy bảng:** Bắt đầu bằng giá trị trung bình theo nhóm hoặc hồi quy tuyến tính/Ridge để có mức chuẩn dễ giải thích. Dùng Random Forest hoặc Gradient Boosting (XGBoost, LightGBM, CatBoost) khi quan hệ phi tuyến, biến tương tác và dữ liệu bảng đủ lớn. Mạng sâu chỉ đáng thử nếu dữ liệu rất lớn hoặc có nhiều nguồn phi cấu trúc. Loss MSE phạt mạnh lỗi lớn, phù hợp khi lỗi lớn thực sự rất đắt; MAE bền hơn với outlier; Huber nằm giữa hai loại; pinball/quantile loss dùng cho phân vị, ví dụ dự báo mức nhu cầu cao để dự phòng xe.

**Phân loại nhị phân:** Logistic Regression làm baseline có xác suất và hệ số dễ kiểm tra; cây/boosting thường mạnh với bảng; neural network phù hợp khi dữ liệu lớn hoặc kết hợp ảnh, văn bản, chuỗi. Binary cross-entropy là loss chuẩn cho xác suất; weighted cross-entropy tăng trọng số lớp hiếm; focal loss giảm ảnh hưởng của ca dễ. Brier score hoặc log loss đánh giá xác suất; threshold phải chọn riêng theo chi phí kinh doanh, không mặc định 0,5.

**Đa lớp:** Dùng softmax cross-entropy khi mỗi mẫu thuộc đúng một lớp; multilabel dùng nhiều nhãn nhị phân và binary cross-entropy khi một phản hồi có thể vừa về giá vừa về chất lượng. Macro-F1 cho biết chất lượng bình quân qua lớp hiếm, micro-F1 thiên về lớp nhiều mẫu. Khi lớp có thứ tự, ví dụ mức độ nghiêm trọng 1–5, ordinal regression hoặc loss tôn trọng thứ tự có thể phù hợp hơn softmax thông thường.

**Dự báo chuỗi:** Seasonal naive là baseline bắt buộc. ETS/ARIMA hữu ích khi ít chuỗi và cấu trúc mùa vụ tương đối ổn định; boosting với lag và calendar features hữu ích khi có nhiều chuỗi, nhiều biến ngoại sinh và phi tuyến; deep forecasting khi số chuỗi, chiều dài lịch sử và năng lực vận hành đủ lớn. Dùng rolling-origin backtest, đo nhiều horizon và nhiều phân khúc. WAPE dễ diễn giải ở cấp tổng nhưng có thể che lỗi ở chuỗi nhỏ; sMAPE có vấn đề gần 0; MAE/RMSE nên được báo kèm đơn vị. Quantile loss tạo khoảng dự báo tác nghiệp thay vì chỉ một con số.

## 10. Gợi ý, xếp hạng và dự đoán chuyển đổi

Với Vinhomes, VinFast và Vinpearl, tập lựa chọn thường lớn, khách có nhiều bước trước giao dịch và nhãn mua/đặt tương đối thưa. Thiết kế theo hai tầng: **candidate generation** chọn vài chục hoặc vài trăm lựa chọn hợp lệ; **ranking** sắp theo mục tiêu. Candidate có thể lấy từ quy tắc địa lý, ngân sách, sản phẩm phổ biến theo nhóm, item similarity hoặc embedding. Không gợi ý lựa chọn không còn khả dụng hoặc vi phạm điều kiện nghiệp vụ.

Content-based phù hợp khi có đặc trưng sản phẩm và nhiều sản phẩm mới. Collaborative filtering, matrix factorization hoặc item-kNN phù hợp khi có lịch sử tương tác đủ dày. Learning to Rank, như LambdaMART, phù hợp khi có danh sách candidate và nhãn tương tác có vị trí hiển thị; phải xử lý selection bias vì sản phẩm ở vị trí cao thường được xem nhiều hơn. Sequential model phù hợp khi hành vi gần đây khác nhiều với sở thích dài hạn và dữ liệu chuỗi đủ lớn.

Loss có thể là pointwise binary cross-entropy cho click/conversion, pairwise BPR loss để sản phẩm đã tương tác xếp trên sản phẩm âm, hoặc listwise loss tối ưu thứ tự danh sách. Chọn negative samples cẩn thận: không được xem mọi sản phẩm chưa click là bị từ chối; có thể khách chưa từng nhìn thấy. Offline đánh giá bằng Recall@K, NDCG@K, coverage, novelty và kết quả theo user mới/item mới. Online đánh giá bằng A/B test về đặt lịch, đặt phòng, tỷ lệ mua và trải nghiệm; guardrail gồm tỷ lệ hủy và đa dạng lựa chọn.

## 11. Phát hiện bất thường: khi nào dùng phương pháp nào

“Bất thường” có thể là lỗi thiết bị, gian lận, giao dịch sai, tín hiệu cảm biến lạ hoặc hành vi hiếm nhưng hợp lệ. Trước hết xác định **đơn vị phát hiện**, cửa sổ thời gian, loại lỗi, khả năng xác minh và số cảnh báo đội vận hành xử lý được. Bất thường có thể theo điểm, theo chuỗi hoặc theo bối cảnh: lượng đặt xe cao là bình thường vào giờ tan tầm nhưng lạ lúc 3 giờ sáng ở cùng khu vực.

**Có nhãn lỗi đáng tin:** Dùng supervised classification với class weights, boosting hoặc mô hình chuỗi; thường hiệu quả hơn anomaly detection thuần túy. **Ít nhãn nhưng có tập bình thường tốt:** One-Class SVM cho tập vừa và đặc trưng đã scale; Isolation Forest cho dữ liệu bảng tương đối lớn; autoencoder khi cấu trúc phức tạp và cần học biểu diễn. **Chuỗi thời gian:** Seasonal residual + ngưỡng robust, change-point detection, forecasting residual hoặc mô hình sequence. **Đồ thị:** Phân tích mẫu liên kết, cộng đồng lạ hoặc cạnh bất thường khi rủi ro nằm ở mạng quan hệ. **Ảnh:** One-class visual anomaly hoặc segmentation nếu lỗi không có nhiều nhãn; detector có giám sát nếu đã gắn nhãn đủ.

Loss tùy phương pháp: supervised binary cross-entropy/focal loss; autoencoder dùng reconstruction loss như MAE/MSE; forecasting residual dùng loss dự báo rồi gắn ngưỡng; contrastive/self-supervised loss học biểu diễn. Reconstruction error thấp không bảo đảm “bình thường”: autoencoder quá mạnh có thể tái tạo cả lỗi. Ngưỡng phải chọn trên validation có nhãn hoặc theo công suất điều tra; test giữ tỷ lệ bất thường thực. Báo precision@alert-budget, recall theo loại lỗi, thời gian phát hiện sớm, cảnh báo sai/ngày và chi phí xử lý. Quy trình phản hồi của chuyên gia tạo nhãn mới để cải thiện mô hình.

## 12. Thị giác máy tính và kiểm soát chất lượng

VinFast có thể có bài toán phát hiện lỗi bề mặt hoặc linh kiện; Vinhomes và Vinpearl có thể có bài toán kiểm tra cơ sở vật chất. Đây là ví dụ về **loại bài toán**, không khẳng định nguồn ảnh hoặc hệ thống nội bộ hiện có. Đầu tiên xác định mức đầu ra: nhãn ảnh, hộp bao, mask vùng lỗi hay điểm bất thường. Nhãn phải được thống nhất giữa người gắn nhãn; với lỗi hiếm, cần quy trình kiểm tra lại trường hợp nghi vấn.

CNN hoặc Vision Transformer pretrained và fine-tuning là lựa chọn phổ biến khi đủ ảnh gắn nhãn. Classification dùng cross-entropy; object detection kết hợp classification loss và box regression loss (IoU/L1); segmentation thường dùng cross-entropy kết hợp Dice loss, nhất là khi vùng lỗi nhỏ. Khi chỉ có ảnh bình thường, dùng one-class visual anomaly, reconstruction hoặc embedding nearest-neighbor. Cần kiểm tra tính hợp lệ của augmentation: lật ảnh có thể biến hướng trái/phải thành không hợp lệ; thay màu có thể xóa tín hiệu lỗi màu.

Chia theo lô sản xuất, thiết bị, địa điểm hoặc thời gian nếu muốn đánh giá khả năng tổng quát sang điều kiện mới. Không để các khung hình sát nhau hoặc ảnh crop từ cùng ảnh gốc vào cả train và test. Metric gồm recall lỗi, precision cảnh báo, mAP cho detection, Dice/IoU cho segmentation và độ trễ chạy trên thiết bị. Bản đồ lỗi và ví dụ false positive/false negative là phần bắt buộc của error analysis.

## 13. NLP, tìm kiếm tài liệu và phản hồi khách hàng

Các công ty đều có phản hồi hoặc yêu cầu hỗ trợ bằng văn bản, nhưng mục tiêu khác nhau: phân tuyến ticket, tóm tắt cuộc trao đổi, tìm tài liệu kỹ thuật, phân tích nguyên nhân khiếu nại. Bước đầu cần lập taxonomy nhãn nhất quán và lấy mẫu kiểm tra theo nguồn, thời gian, ngôn ngữ, tiếng Việt có dấu/không dấu. Dữ liệu nhạy cảm phải được giới hạn theo mục đích và quyền truy cập.

TF-IDF + Logistic Regression hoặc Linear SVM là baseline tốt cho phân loại chủ đề. Transformer tiếng Việt phù hợp khi cần hiểu ngữ cảnh, phủ định, nhiều cách diễn đạt và có đủ dữ liệu gắn nhãn; loss thường là cross-entropy hoặc binary cross-entropy cho nhiều nhãn. Tìm kiếm tài liệu bắt đầu bằng từ khóa/BM25, sau đó embedding retrieval và reranking nếu từ vựng người hỏi khác tài liệu. Hệ thống tạo câu trả lời từ tài liệu cần truy xuất nguồn, kiểm tra câu trả lời bám nguồn và cho phép nhân viên xác nhận.

Đánh giá phân loại bằng macro-F1, confusion matrix và hiệu quả phân tuyến. Đánh giá tìm kiếm bằng Recall@K/MRR trên bộ câu hỏi có đáp án; đánh giá câu trả lời bằng đúng sự thật, đủ nguồn, tỷ lệ từ chối đúng và lỗi nghiêm trọng do người có chuyên môn chấm. Không dùng BLEU hoặc độ trôi chảy làm thước đo duy nhất cho câu trả lời nghiệp vụ.

## 14. Y tế và giáo dục: yêu cầu đánh giá riêng

Vinmec có thể xem xét dự báo nhu cầu khám, phân bổ lịch và phân tích phản hồi như các bài toán vận hành. Bài toán hỗ trợ chẩn đoán hoặc phân tầng nguy cơ bệnh nhân là nhóm khác: nhãn có thể phụ thuộc quy trình khám, dữ liệu có thiên lệch theo cơ sở, sai âm tính có thể rất nghiêm trọng. Cần chuyên gia định nghĩa nhãn và ngưỡng, chia theo bệnh nhân và thời gian/cơ sở, đánh giá calibration, sensitivity ở mức specificity có thể chấp nhận, phân tích theo nhóm bệnh nhân và thẩm định ngoài cơ sở phát triển. Model chỉ hỗ trợ quyết định của nhân viên y tế.

Vinschool có thể nghiên cứu dự báo tuyển sinh, hỗ trợ phân bổ nguồn lực hoặc phát hiện học sinh có nguy cơ cần hỗ trợ. Nhãn “kết quả học tập” phụ thuộc chương trình, lớp, giáo viên và điều kiện học tập; việc dùng điểm số để gắn nhãn năng lực có nguy cơ gây thiên lệch. Nên ưu tiên can thiệp hỗ trợ, giải thích cho giáo viên, kiểm tra false positives và false negatives, và đánh giá tác động dài hạn của can thiệp. Không coi dự đoán là quyết định tự động về học sinh.

Ở cả hai ngành, đánh giá mô hình chỉ là một phần. Cần đánh giá quyền truy cập dữ liệu, tính phù hợp của mục đích sử dụng, quy trình chuyên gia xem xét, khả năng khiếu nại/sửa sai và theo dõi sau triển khai. Các ví dụ trong báo cáo không thay thế yêu cầu chuyên môn và quy định áp dụng tại thời điểm thực hiện.

## 15. Tối ưu mô hình và siêu tham số: khi nào làm

Không tối ưu chỉ vì có thể chạy grid search. Bắt đầu khi baseline đã đúng, pipeline không leakage, dữ liệu và nhãn đủ tin cậy, metric liên quan đến quyết định, và khoảng cách giữa kết quả hiện tại với mục tiêu đủ lớn. Nếu lỗi chủ yếu do nhãn sai, dữ liệu thiếu hoặc sản phẩm hiếm, thêm mô hình phức tạp thường không giúp. Error analysis trước tuning: tách lỗi theo nhóm khách, cơ sở, thời điểm, độ mới sản phẩm và mức độ hiếm.

Thứ tự cải thiện hợp lý: (1) sửa định nghĩa nhãn và chất lượng dữ liệu; (2) chọn đặc trưng và split đúng; (3) cải thiện baseline và loss/metric; (4) tuning vài tham số nhạy nhất; (5) thử lớp mô hình mới; (6) tối ưu ngưỡng và calibration; (7) tối ưu tốc độ, bộ nhớ, chi phí phục vụ. Với cây boosting, tham số quan trọng gồm learning rate, số cây, độ sâu/số lá, min child samples và regularization. Với mạng sâu gồm learning rate, batch size, regularization, kiến trúc và early stopping. Với chuỗi thời gian, lựa chọn lag và horizon quan trọng hơn nhiều tham số nhỏ.

Random search là điểm khởi đầu hiệu quả khi nhiều tham số; Bayesian optimization hoặc Optuna phù hợp khi mỗi lần huấn luyện đắt; successive halving/early stopping cắt thử nghiệm kém sớm. Grid search chỉ hợp lý cho không gian nhỏ. Mọi thử nghiệm dùng cùng protocol, seed và tập validation; ghi version dữ liệu, feature, code, tham số, thời gian và chi phí. Tuning quá nhiều lần trên một validation cũng có thể overfit; dùng nested CV hoặc validation mới cho quyết định quan trọng.

Tối ưu mô hình sau triển khai chỉ cần khi drift, giảm metric, thay đổi sản phẩm/quy trình, hạn chế latency/chi phí hoặc mục tiêu kinh doanh đổi. Đặt guardrail: mô hình mới không được giảm mạnh chất lượng ở nhóm quan trọng dù điểm trung bình tăng.

## 16. Loss, metric và quyết định theo từng bài toán

Loss là hàm mô hình tối thiểu hóa trong huấn luyện; metric là thước đo đánh giá; mục tiêu kinh doanh là kết quả vận hành. Ba thứ cần liên kết nhưng không đồng nhất. Chẳng hạn model phân loại hủy chuyến tối ưu cross-entropy, đánh giá PR-AUC/calibration, nhưng quyết định triển khai dựa trên số chuyến cứu được trừ chi phí can thiệp.

| Bài toán | Loss thường dùng | Metric offline | Chỉ số vận hành/kiểm soát |
|---|---|---|---|
| Dự báo nhu cầu | MAE, MSE, Huber, quantile | MAE, WAPE, coverage khoảng dự báo | Thiếu/dư nguồn lực, thời gian chờ |
| Churn/hủy/vắng mặt | Binary cross-entropy, weighted BCE, focal | PR-AUC, recall tại precision yêu cầu, calibration | Lợi ích can thiệp, cảnh báo/ngày |
| Xếp hạng | Pointwise BCE, pairwise BPR, listwise | NDCG@K, Recall@K, coverage | Đặt lịch, đặt phòng, mua, hài lòng |
| Ảnh lỗi | Cross-entropy, focal, box loss, Dice | Recall lỗi, mAP, IoU/Dice | Lỗi lọt kiểm tra, thời gian kiểm tra |
| Anomaly không nhãn | Reconstruction MAE/MSE, contrastive | Precision@budget, recall trên tập có nhãn kiểm tra | Cảnh báo sai, thời gian phát hiện |
| Phân loại văn bản | Cross-entropy/BCE | Macro-F1, confusion matrix | Chuyển đúng bộ phận, thời gian xử lý |
| Thời gian đến (ETA) | MAE, Huber, quantile | MAE theo vùng/giờ, coverage | Khách chờ, hủy, hiệu quả điều phối |

Khi chi phí sai khác nhau giữa hai phía, dùng loss hoặc ngưỡng phản ánh chi phí, nhưng vẫn báo metric theo tỷ lệ thực. Với xác suất dự đoán, calibration quan trọng nếu điểm số được dùng để ra quyết định theo ngưỡng hoặc tối ưu lợi ích. Với yêu cầu công bằng và an toàn, xem metric theo từng nhóm, không chỉ trung bình toàn bộ.

## 17. Triển khai, theo dõi và chu kỳ cải tiến

Trước triển khai cần chốt giao diện đầu vào/đầu ra, phiên bản model và feature, thời hạn dữ liệu, phương án khi thiếu dữ liệu, ngưỡng phản hồi, latency, quyền truy cập và log đủ để truy vết. Chạy shadow mode khi có thể: model dự đoán nhưng chưa tác động quyết định, để đo dữ liệu thực và lỗi vận hành. Sau đó thử nghiệm nhỏ có guardrail, rồi mở rộng khi có bằng chứng.

Theo dõi ba lớp: **dữ liệu** (schema, missingness, phân bố, độ trễ), **mô hình** (metric khi nhãn đến, calibration, drift, phân khúc yếu) và **kinh doanh** (chờ xe, đặt phòng, hủy, chi phí, hài lòng). Drift không tự động đồng nghĩa cần retrain; xác định xem do mùa vụ, lỗi pipeline, thay đổi chính sách hay đổi hành vi. Khi nhãn trễ, dùng proxy một cách thận trọng và đối soát lại sau.

Quy trình phản hồi gồm thu thập ca sai, xác minh nhãn, phân tích nguyên nhân, đề xuất sửa dữ liệu/feature/model, kiểm tra trên backtest hoặc validation mới, rồi triển khai có khả năng rollback. Việc theo dõi công bằng giữa khu vực, nhóm khách và cơ sở cần được thiết kế từ đầu vì trung bình toàn hệ thống có thể che tác động bất lợi cục bộ.

## 18. Checklist thực hành khi nhận một bài toán mới

1. Mô tả quyết định cần hỗ trợ trong một câu, có thời điểm và người chịu trách nhiệm.
2. Viết rõ nhãn, đơn vị quan sát, cửa sổ dự đoán, thời gian nhãn xuất hiện và chi phí sai.
3. Kiểm kê nguồn dữ liệu, định nghĩa trường, quyền truy cập, dữ liệu tới muộn và độ đầy đủ.
4. Chọn split phản ánh thực tế: thời gian, người, xe, cơ sở hoặc lô sản xuất; khóa test.
5. Kiểm tra lỗi cấu trúc rồi khám phá train bằng biểu đồ và thống kê mô tả.
6. Tạo pipeline tiền xử lý fit chỉ trên train/fold; kiểm thử leakage và feature availability.
7. Xây baseline, chọn loss và metric theo quyết định; đánh giá theo từng phân khúc.
8. Phân tích lỗi, mất cân bằng, calibration, chi phí sai và độ bất định.
9. Chỉ tuning hoặc nâng cấp thuật toán khi đã hiểu giới hạn của baseline.
10. Thử nghiệm tác động bằng A/B test hoặc thiết kế phù hợp; giám sát và thu phản hồi sau triển khai.

## 19. Công thức loss và cách đọc kết quả

Các ký hiệu: `y` là nhãn thực, `ŷ` là dự đoán, `p` là xác suất dự đoán lớp dương, `n` là số mẫu, `K` là số vị trí gợi ý. Loss được tính trên **train** để cập nhật tham số; metric trên validation để chọn mô hình/ngưỡng; kết quả trên test chỉ dùng đánh giá cuối cùng.

### 19.1 Hồi quy và dự báo

- **MSE:** `L = (1/n) Σ(yᵢ − ŷᵢ)²`. Bình phương làm lỗi lớn bị phạt mạnh; dùng khi một sai số rất lớn thực sự đắt, chẳng hạn dự báo hụt nhu cầu tại điểm có sức chứa hạn chế. RMSE là căn MSE, có cùng đơn vị với nhãn.
- **MAE:** `L = (1/n) Σ|yᵢ − ŷᵢ|`. Dễ diễn giải theo đơn vị và bền hơn trước một số điểm cực trị. Có thể dùng cho thời gian đến (ETA), nhưng cần báo lỗi theo giờ cao điểm, vùng xa và thời tiết.
- **Huber:** Với sai số tuyệt đối nhỏ hơn `δ`, phạt theo bình phương; lớn hơn `δ`, phạt gần tuyến tính. Chọn `δ` trên validation; hữu ích khi cần độ mượt để tối ưu nhưng dữ liệu có một số ngoại lệ thật.
- **Quantile/pinball loss:** Với phân vị `τ`, `Lτ(y,ŷ)=max(τ(y−ŷ),(τ−1)(y−ŷ))`. Dự báo phân vị 0,9 giúp lập kế hoạch cho kịch bản nhu cầu cao; tránh diễn giải nó như trung bình. Đánh giá thêm *coverage*: khoảng dự báo 90% có bao phủ gần 90% thực tế không.
- **Poisson/Tweedie deviance:** Cân nhắc khi nhãn là số đếm hoặc giá trị không âm có phân bố lệch, như số chuyến hay số yêu cầu hỗ trợ. Kiểm tra giả định phân bố, số lượng số 0 và overdispersion trước khi dùng.

### 19.2 Phân loại và xác suất

- **Binary cross-entropy:** `L = −(1/n)Σ[yᵢ log pᵢ + (1−yᵢ) log(1−pᵢ)]`. Phù hợp khi cần xác suất cho hủy chuyến, vắng hẹn hoặc churn. Model có log loss tốt chưa chắc đem lại quyết định tốt nếu ngưỡng và chi phí can thiệp chưa đúng.
- **Weighted BCE:** Nhân thành phần lớp dương/âm với trọng số. Dùng khi bỏ sót lớp hiếm đắt hơn hoặc dữ liệu huấn luyện đã được lấy mẫu có chủ đích. Sau huấn luyện, kiểm tra calibration trên phân bố thật.
- **Focal loss:** `−(1−pₜ)^γ log pₜ`, trong đó `pₜ` là xác suất dành cho nhãn đúng. Loss giảm vai trò mẫu dễ và tập trung vào mẫu khó; thử khi lớp hiếm và lượng mẫu dễ rất lớn. Không thay thế kiểm tra chất lượng nhãn: nhãn sai cũng trông như mẫu khó.
- **Softmax cross-entropy:** Dùng khi đúng một trong nhiều lớp; **BCE theo từng nhãn** dùng cho multilabel. Ví dụ phản hồi khách có thể cùng lúc nói về giá và chất lượng, vì vậy nhãn không loại trừ nhau.

Xác suất phải được kiểm tra bằng reliability diagram, Brier score và calibration theo nhóm. Khi chỉ có ngân sách xử lý 100 trường hợp/ngày, metric nên xem precision và số sự kiện thật trong top 100, không chỉ AUC. Ngưỡng chọn trên validation sau khi xác định chi phí false positive và false negative.

### 19.3 Xếp hạng, ảnh và bất thường

- **Pairwise BPR:** `L = −log σ(s(u,i⁺) − s(u,i⁻))`, mong item có tương tác được xếp trên item âm. Chỉ dùng khi cách lấy mẫu âm hợp lý; “không tương tác” không chứng minh người dùng đã nhìn thấy rồi từ chối.
- **Listwise ranking:** Tối ưu phân bố hoặc thứ tự của cả danh sách candidate. Cần log vị trí hiển thị và cơ chế giảm selection bias; nếu không, model dễ học lại chính sách hiển thị cũ.
- **Dice loss:** `1 − 2|P∩T|/(|P|+|T|)` với `P` là vùng dự đoán và `T` là vùng đúng. Hữu ích khi vùng lỗi trên ảnh chiếm tỷ lệ nhỏ; thường kết hợp cross-entropy và xem IoU/Dice theo từng loại lỗi.
- **Reconstruction loss:** MSE/MAE giữa đầu vào và bản tái tạo trong autoencoder. Điểm tái tạo cao có thể là bất thường, nhưng phải kiểm tra trên lỗi thật; reconstruction loss thấp không chứng minh mẫu an toàn.

Loss không nên chọn riêng theo mức dễ triển khai. Nếu mục tiêu là giảm số khách chờ quá lâu, cần xem đuôi phân bố thời gian chờ; nếu mục tiêu là tránh bỏ sót lỗi an toàn, cần đặt recall ở một mức cảnh báo sai có thể xử lý. Chọn loss, ngưỡng, metric và guardrail cùng lúc với người dùng nghiệp vụ.

## 20. Ma trận lựa chọn nhanh theo từng đơn vị

| Đơn vị | Câu hỏi nên làm rõ trước | Baseline đầu tiên | Model nên cân nhắc khi baseline thiếu | Rủi ro đánh giá chính |
|---|---|---|---|---|
| Vinhomes | Cần xếp hạng dự án, dự báo nhu cầu tư vấn hay phân tích phản hồi? | Bộ lọc ngân sách/vị trí, thống kê theo dự án | Ranking, boosting, NLP | Giao dịch hiếm, chu kỳ quyết định dài, vị trí hiển thị |
| VinFast | Cần dự báo nhu cầu, phát hiện lỗi thiết bị hay kiểm tra ảnh? | Seasonal naive, quy tắc cảnh báo, kiểm tra thủ công | Forecasting boosting, anomaly detection, CV | Thay đổi dòng xe, lô sản xuất, lỗi hiếm |
| Vinpearl | Cần dự báo công suất, gợi ý điểm đến hay tối ưu giá? | Mùa vụ theo cơ sở, quy tắc sản phẩm | Forecasting, ranking, pricing model có thử nghiệm | Mùa lễ, chương trình khuyến mại, công suất phòng |
| Green SM | Cần dự báo nhu cầu, ETA hay điều phối? | Trung bình theo giờ/vùng, khoảng cách | Boosting/forecasting rồi tối ưu ghép cặp | Độ trễ dữ liệu, tương tác giữa các vùng, tác động chính sách |
| Vinmec | Cần tối ưu lịch khám hay hỗ trợ chuyên môn? | Thống kê theo khoa, quy tắc chuyên gia | Forecasting; clinical ML chỉ sau thẩm định | Dữ liệu nhạy cảm, nhãn lâm sàng, sai âm tính |
| Vinschool | Cần dự báo tuyển sinh hay hỗ trợ học sinh? | Xu hướng theo cơ sở, đánh giá giáo viên | Forecasting, NLP, mô hình hỗ trợ có giám sát | Thiên lệch theo lớp/trường, tác động lên học sinh |

Ma trận là khung thảo luận, không phải danh sách hệ thống đã có. Với mỗi tình huống cần xác nhận dữ liệu có thể sử dụng, quyết định thực tế và năng lực vận hành trước khi chọn thuật toán.

## Tài liệu tham khảo

- Vingroup, *Corporate Presentation*, tháng 12/2026, [cơ cấu doanh nghiệp](https://ircdn.vingroup.net/storage/Uploads/0_Quan%20he%20co%20dong/0_Vingroup_2026/T12/2026.12_Vingroup%20Corporate%20Presentation.pdf#page=7) và [giới thiệu lĩnh vực](https://ircdn.vingroup.net/storage/Uploads/0_Quan%20he%20co%20dong/0_Vingroup_2026/T12/2026.12_Vingroup%20Corporate%20Presentation.pdf#page=51).
- [Vinhomes – giới thiệu](https://vinhomes.vn/vi); [VinFast – sản phẩm](https://vinfastauto.com/vn_vi/san-pham); [Vinpearl – về chúng tôi](https://vinpearl.com/vi/about-us).
- [Vinmec – hệ thống y tế](https://www.vinmec.com/vie/bai-viet/gioi-thieu-ve-he-thong-y-te-vinmec-vi); [Green SM – về GSM](https://greensm.com/vn-vi/about); [Vinschool – thông tin tuyển sinh và chương trình](https://vinschool.edu.vn/tuyen-sinh/cau-hoi-thuong-gap/).
