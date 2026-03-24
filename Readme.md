# Báo cáo Đồ án: Dự Báo Chất Lượng Không Khí Bằng Apache Spark & Random Forest

## 1. Giới thiệu Bài toán

Ô nhiễm không khí đang là một trong những vấn đề nghiêm trọng tác động trực tiếp đến sức khỏe con người, đặc biệt ở các thành phố lớn tại Việt Nam. Bài toán dự đoán chất lượng không khí (AQI Level) hỗ trợ cộng đồng chuẩn bị trước và có các biện pháp phòng ngừa kịp thời.

Mục tiêu chính của dự án này là:

- **Dự đoán nhãn chất lượng không khí (Tốt, Trung bình, Xấu)** theo hệ tiêu chuẩn QCVN 05:2023/BTNMT bằng cách sử dụng nồng độ bụi mịn PM2.5, tọa độ địa lý (Vĩ độ, Kinh độ), và thời gian (Tháng, Ngày trong tuần, Giờ).
- **Xử lý luồng dữ liệu lớn (Big Data)** với khối lượng lên tới hàng triệu bản ghi, yêu cầu hệ thống phải tính toán phân tán, tối ưu hóa quá trình đọc/ghi (I/O), và đảm bảo khả năng toàn vẹn dữ liệu trong quá trình xử lý (Checkpointing & Safe-Write mechanisms).

## 2. Nguồn Gốc Dữ Liệu (Data Sources)

Hệ thống kết hợp thu thập và mô phỏng dữ liệu chất lượng không khí phục vụ tính toán Big Data:

- **Dữ liệu thực tế từ OpenAQ API v2:** Lấy dữ liệu trạm cảm biến công cộng trên toàn thế giới, tập trung lọc theo phạm vi địa lý lãnh thổ Việt Nam (`country="VN"`).
- **Dữ liệu mô phỏng (Synthetic Data):** Do OpenAQ đôi khi bị giới hạn lượt gọi (Rate Limiting) hoặc thiếu hụt số lượng mẫu đủ lớn để kiểm thử hiệu năng Big Data, dự án xây dựng một hệ sinh thái mô phỏng tạo ra khoảng 9 triệu dòng dữ liệu ảo (phân bố ngẫu nhiên dựa trên nền tảng độ ô nhiễm PM2.5 biến thiên theo múi giờ sinh hoạt thực tế của Việt Nam).
- **Các trường dữ liệu quan trọng thu được:**
  - `location`, `latitude`, `longitude`: Vị trí đặt cảm biến.
  - `parameter`, `value`, `unit`: Loại chất gây ô nhiễm (PM2.5) và nồng độ tương ứng.
  - `date_utc`: Thời gian ghi nhận cục bộ.

## 3. Kiến Trúc Hệ Thống & Vai Trò Các File (Big Data Pipeline)

Quy trình hệ thống được cấu trúc chặt chẽ với các tệp tin độc lập đóng những vai trò riêng biệt trong vòng đời Pipeline:

### 3.1. `scripts/crawler.py` (Thu Thập & Đẩy Dữ Liệu - Data Ingestion)

- **Chức năng:** Kết nối kéo dữ liệu từ OpenAQ API / hoặc sinh dữ liệu mô phỏng ngẫu nhiên (lên tới 9 triệu dòng) để phục vụ test hiệu suất Big Data.
- **Điểm nổi bật (Sáng Kiến Kỹ Thuật):** Tích hợp cơ chế tự động theo dõi tiến độ (Checkpointing). Nếu kịch bản bị crash do cạn RAM máy tính hoặc do người dùng ấn ngắt ngang, khi khởi chạy lại, nó sẽ tính toán bù trừ và tiếp tục sinh/tải dữ liệu nối tiếp từ mốc dừng cuối cùng thay vì phải chạy lại lãng phí từ con số 0.
- **Kết quả:** Xuất ra file dung lượng lớn tại `data/raw/air_quality_raw.csv`.

### 3.2. `install_hadoop.py` (Thiết Lập Vi Sinh Môi Trường Windows)

- **Chức năng:** Tải tự động các file nhị phân (binaries) cốt lõi của thư viện Hadoop (`winutils.exe`, `hadoop.dll`) làm cầu nối tương thích cho PySpark chạy trên hệ thống Windows của cá nhân.
- **Lý do tồn tại:** PySpark vốn dĩ được thiết kế ưu việt trên nền Linux/HDFS. Khi hạ phàm xuống Windows, quá trình thao tác mở/khoá/đổi tên file đĩa sinh ra vô vàn lỗi đứt gãy đẫm máu điển hình như `java.lang.UnsatisfiedLinkError`. File này sinh ra để triệt tiêu vĩnh viễn tận gốc lỗi đó ngay từ lúc khởi động.

### 3.3. `src/processing.py` (Tiền Xử Lý Máy Nhai - Data Cleaning)

- **Chức năng:** Sử dụng PySpark đọc luồng CSV khổng lồ, lọc các thông số nhiễu, loại bỏ các dòng thiếu thông tin (`null`), đóng trần các chỉ số bụi mịn dị thường (ví dụ: PM2.5 > 1000 µg/m³), và chuyển hóa timestamp thành múi giờ xử lý.
- **Điểm nổi bật (Sáng Kiến Kỹ Thuật):** Áp dụng thuật toán ghi an toàn (Safe-write Algorithm). Hệ thống sẽ lưu data vào thư mục tạm `_temp` trước tiên. Khi có báo cáo xác nhận đúng 100% tỷ lệ khâu đóng gói thì mới thực hiện dời sang tên file chính thức. Thiết kế này ngăn chặn kịch bản thảm họa mất trắng làm hỏng cả kho dữ liệu gốc nếu xảy ra lỗi Crash dọc đường.
- **Kết quả:** Nén cấu trúc dữ liệu khổng lồ xuống chuẩn định dạng Parquet `data/processed/air_quality_clean.parquet`. (Chuẩn Parquet nén cột giúp tối ưu hóa ổ cứng và tăng tốc độ I/O lên hơn 60% so với CSV).

### 3.4. `src/features.py` (Khai Phá Đặc Trưng - Feature Engineering)

- **Chức năng:** Bóc tách thời gian (`month`, `day_of_week`, `hour`). Độc đáo nhất là phân loại siêu nhãn (Labeling) biến nồng độ bụi từ dạng số liên tục (Continuous Float) sang 3 khoảng phân cấp phân loại rõ rệt (Tốt - Good, Trung bình - Moderate, Xấu - Poor) hoàn toàn tuân thủ theo barem quy chuẩn quốc gia QCVN 05:2023/BTNMT.
- **Thao tác MLlib:** Dùng cơ chế `VectorAssembler` gom nhóm toàn bộ các tham số thành một cột ma trận `features` duy nhất theo đúng ngôn ngữ chuẩn chỉ thuật toán Học Máy Spark hiểu được.
- **Kết quả:** Kết xuất Dataframe hoàn chỉnh xuống `data/processed/air_quality_features.parquet`.

### 3.5. `src/train.py` (Trái Tim Huấn Luyện ML)

- **Chức năng:** Nạp gần chục triệu mẫu đặc trưng vào bộ nhớ RAM. Theo quy tắc Học máy, cắt dọc tập dữ liệu gộp thành hai phần Train (80% để học) và Test (20% để thi kiểm tra). Gọi hàm khởi tạo mô hình "Khu rừng ngẫu nhiên" (Random Forest Classifier).
- **Lý do áp dụng mô hình Random Forest:** Nó là giải pháp học thuật Ensemble hoàn hảo giúp chống lại khả năng ghi nhớ vẹt (Overfitting - Bệnh phổ biến khi học tập dataset đa chiều). Nhờ mô phỏng cơ chế biểu quyết nhóm (Voting) phi tuyến tính của nhiều hàng trăm "cây tri thức" ẩn, nó dễ dàng "đánh hơi" được chuẩn xác quy luật giao thoa giữa Kinh độ, Vĩ độ và sự lên xuống thất thường của PM2.5. Hơn nữa, kiến trúc sinh cây đồng thời này được core PySpark hỗ trợ chia luồng xử lý trên RAM siêu mượt.
- **Điểm nổi bật (Sáng Kiến Kỹ Thuật):**
  1. Định tuyến ép Spark lưu đệm (Checkpoint) tiến độ để giải phóng bộ nhớ, phòng chống sập Server ảo diện rộng vì tràn RAM (Out-of-Memory).
  2. Bẻ lái vá Lỗi "Race Condition - Xung Đột Khóa File trên hệ Sinh Thái Windows". Ép Spark sử dụng Thuật toán OutputCommitter V2 thay thế quy trình trung gian, sau đó bọc lót thêm Try-Catch bảo hiểm lưu dự phòng nhánh File phụ (`model_safe`) vào giây cuối cùng. Điều này giữ công sức huấn luyện 4-5 chục phút không đổ sông đổ bể.
- **Kết quả:** Cấu trúc Não bộ AI hoàn chỉnh được bảo tồn nguyên vẹn tại `models/air_quality_rf_model`.

### 3.6. `app/streamlit_app.py` (Ứng Dụng Khách Hiển Thị Cuối - User Interface)

- **Chức năng:** Cung cấp giao diện Web trực quan tương tác thân thiện cho người dùng đầu cuối bằng Web FrameWork Streamlit. Mọi chức năng và thông báo đã được Việt Hóa chuẩn xác, tinh chỉnh tối ưu UI/UX.
- **Kết nối ngầm:** Mỗi khi người dùng kéo thanh trượt tạo tình huống, backend sẽ lập tức dựng khung xương DataFrame 1 dòng và chuyển lệnh đến mô hình PySpark đã train để phán ra dự báo nhãn AQI thực tiễn (Kèm theo thông báo màu sắc Cảnh báo).
- **Điểm nổi bật (Sáng Kiến Kỹ Thuật):** Bổ sung hệ thống định tuyến ép biến môi trường `sys.executable`. Việc này giúp định tâm đúng "linh hồn" nhân xử lý Python, sửa dứt điểm lỗi đứt kết nối cáp máy ảo (`java.net.SocketException`) - một gót chân Achilles của PySpark nội bộ chạy trên Windows.

## 4. Hướng Dẫn Kích Hoạt Dự Án Từ A -> Z

Để khởi động dây chuyền toàn bộ hệ thống từ con số 0, vui lòng thực thi theo các bước được định nghĩa chặt chẽ dưới Terminal (CMD/PowerShell) như sau:

```bash
# 1. Cài đặt hệ sinh thái các thư viện thiết yếu
pip install -r requirements.txt

# 2. Xây dựng môi trường cầu nối Hadoop ảo trên Windows
python install_hadoop.py

# 3. Kích hoạt bộ thu thập/sinh hạt giống dữ liệu khổng lồ
python scripts/crawler.py

# 4. Tiền Y Tế - Xử lý thô lọc rác và đóng gói định dạng Parquet
python src/processing.py

# 5. Khai Phá Đặc Trưng - Ép kiểu và gán Nhãn tiêu chuẩn quốc gia
python src/features.py

# 6. Ép Xung CPU & RAM - Khởi động quá trình Machine Learning Train AI
python src/train.py

# 7. (Tùy chọn) Kiểm thử khách quan sức mạnh Mô Dình
python src/evaluate.py

# 8. Hưởng thụ thành quả - Khởi động Giao diện Web Client
streamlit run app/streamlit_app.py
```

## 5. Củng Cố Cho Báo Cáo Giáo Viên (Bảo vệ Đồ Án)

Xuyên suốt dự án Big Data này, những thách thức mang đúng chất kỹ sư **Data Engineering (Kỹ sư dữ liệu)** đã được bóc tách và giải quyết bài bản:

- Giải phóng nút thắt cổ chai về ổ đĩa cứng bằng cách chuyển đổi từ thuần `CSV` rườm rà sang việc truy xuất nén cột Siêu Nhẹ với `Parquet Apache`.
- Triển khai áp dụng luân phiên các cơ chế Quản Lý Trạng Thái (State Management) như **Checkpointing** dữ liệu & Checkpointing Machine Learning tránh lãng phí vòng lặp tính toán mỗi khi Crash.
- Đối mặt và xử lý khéo léo những mâu thuẫn hệ điều hành kinh điển của nền tảng Hadoop/PySpark chạy local trên hệ máy Windows bằng cơ chế bắt lỗi thay rẽ nhánh `Fallback Save` và cấu trúc ép lệnh OutputCommitter Version 2.
- Bảo mật thông lượng kết nối máy ảo (Fix `java.net.SocketException`) bằng cách dán môi trường Worker trực tiếp bằng biến Execution môi trường.