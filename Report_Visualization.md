# BÁO CÁO KẾT QUẢ TRỰC QUAN HÓA -- FASHIONMNIST

## 1. Mục tiêu

Nhiệm vụ trực quan hóa được thực hiện nhằm trình bày kết quả huấn luyện
và đánh giá mô hình phân loại ảnh FashionMNIST một cách trực quan. Bộ
kết quả gồm ba hình ảnh:

1.  Biểu đồ so sánh Test Accuracy giữa các cấu hình thử nghiệm.
2.  Lưới ảnh đối chiếu nhãn dự đoán (Predicted) với nhãn thực tế
    (Actual).
3.  Ma trận nhầm lẫn (Confusion Matrix) trên toàn bộ tập Test.

Các hình ảnh được tạo bởi ba file `visualize_results.py`,
`visualize_predictions.py` và `confusion_matrix.py`, lưu trong
thư mục `checkpoints/`.

## 2. Kết quả trực quan hóa

### 2.1. So sánh Accuracy giữa các lượt thử

![So sánh Test Accuracy](checkpoints/accuracy_comparison.png)

File: [`checkpoints/accuracy_comparison.png`](checkpoints/accuracy_comparison.png)  
Script: [`visualize_results.py`](visualize_results.py)

**Mục đích**

Biểu đồ cột so sánh độ chính xác trên tập kiểm tra (Test Accuracy) của
12 lượt thử nghiệm, bao gồm các cấu hình kiến trúc mạng (Architecture),
Learning Rate, Batch Size và Epoch. Các giá trị được lấy từ nhật ký thực
nghiệm `Hyperparameter_Tunning_Log.md`, không phải số liệu tự đặt.

**Kết quả thể hiện**
### Nhóm kiến trúc mạng (Architecture)

Trong sáu kiến trúc được thử nghiệm, Arch 5 (Baseline) đạt Test Accuracy cao nhất với **88,45%**, tiếp theo là Arch 6 với 88,33%. Arch 4 có kết quả thấp nhất, đạt 87,35%.

Điều này cho thấy kiến trúc Arch 5 với cấu trúc `784 → 512 → 256 → 10` mang lại khả năng phân loại tốt nhất trong nhóm kiến trúc được khảo sát. Tuy nhiên, việc tăng số lượng neuron và tầng ẩn không đồng nghĩa với việc độ chính xác luôn tăng, thể hiện qua kết quả của Arch 6 so với Arch 5.

### Nhóm Learning Rate

Khi thay đổi Learning Rate, cấu hình 0,0001 đạt Test Accuracy 87,93%, cao hơn đáng kể so với mức 0,01 chỉ đạt 84,70%.

Chênh lệch 3,23 điểm phần trăm cho thấy mức Learning Rate 0,01 chưa phù hợp với cấu hình mô hình trong thử nghiệm này, trong khi mức 0,0001 cho kết quả tốt hơn.

### Nhóm Batch Size

Hai cấu hình Batch Size 32 và 128 lần lượt đạt 87,98% và 88,02%. Chênh lệch chỉ 0,04 điểm phần trăm, cho thấy độ chính xác của hai cấu hình khá tương đồng.

Vì vậy, không thể khẳng định việc tăng Batch Size giúp cải thiện đáng kể khả năng phân loại. Cần xem xét thêm thời gian huấn luyện để đánh giá hiệu quả sử dụng tài nguyên.

### Nhóm Epoch

Cấu hình 15 Epoch đạt Test Accuracy 88,20%, cao hơn mức 87,23% của cấu hình 5 Epoch, tương ứng tăng 0,97 điểm phần trăm.

Kết quả cho thấy việc huấn luyện thêm các vòng lặp giúp mô hình cải thiện khả năng dự đoán trong phạm vi thử nghiệm này.

**Ý nghĩa**

Kết quả cho thấy Arch 5 (Baseline) đạt Test Accuracy cao nhất trong 12 lượt thử nghiệm với 88,45%. Đây là cơ sở để lựa chọn kiến trúc mạng phù hợp cho các bước tinh chỉnh siêu tham số tiếp theo.

Các thử nghiệm cũng cho thấy Learning Rate có sự khác biệt rõ rệt về kết quả giữa hai mức được khảo sát, trong khi Batch Size 32 và 128 cho độ chính xác gần tương đương. Việc tăng số Epoch từ 5 lên 15 giúp cải thiện Test Accuracy.

Tuy nhiên, cần lưu ý rằng các kết quả trên chỉ phản ánh những cấu hình đã được thử nghiệm, không đại diện cho toàn bộ các giá trị có thể có của từng siêu tham số. Các nhóm thử nghiệm được thực hiện riêng biệt trên cùng quy trình thực nghiệm, vì vậy cần thận trọng khi đưa ra kết luận về tác động của từng yếu tố.

Ngoài ra, Optimizer Adam được sử dụng trong các lượt thử nghiệm nhưng không có thí nghiệm đối chứng với các Optimizer khác. Do đó, biểu đồ không thể hiện sự so sánh hiệu quả giữa Adam và các thuật toán tối ưu khác.

Nhìn chung, biểu đồ giúp tổng hợp kết quả thực nghiệm, xác định cấu hình có Test Accuracy cao nhất và hỗ trợ quá trình lựa chọn mô hình cho bài toán phân loại hình ảnh FashionMNIST.

### 2.2. Hình ảnh Predicted vs Actual

![Dự đoán và nhãn thật](checkpoints/prediction_visualization.png)

File: [`checkpoints/prediction_visualization.png`](checkpoints/prediction_visualization.png)  
Script: [`visualize_predictions.py`](visualize_predictions.py)

**Mục đích**

Chương trình nạp trọng số từ `checkpoints/fashion_mnist.pth`, lấy 15 ảnh
đầu tiên của tập Test và trình bày thành lưới 3 hàng × 5 cột. Với mỗi
ảnh, hình hiển thị:

-   `Predicted`: lớp mà mô hình dự đoán.
-   `Actual`: lớp đúng được cung cấp bởi tập dữ liệu.
-   `Confidence`: xác suất của lớp được mô hình dự đoán có giá trị cao
    nhất, hiển thị theo phần trăm.

Tiêu đề được tô màu xanh khi nhãn dự đoán trùng nhãn thực tế và màu đỏ
khi dự đoán sai.

**Kết quả thể hiện**

Trong hình ảnh được tạo, cả 15 trường hợp đang hiển thị đều có Predicted
trùng với Actual và tiêu đề màu xanh. Confidence của các trường hợp nằm
trong khoảng 53,8% đến 100,0%. Một số ảnh có độ tự tin thấp hơn các ảnh
còn lại, chẳng hạn ảnh Sneaker có Confidence 53,8%; điều này cho thấy mô
hình vẫn có mức độ không chắc chắn nhất định dù dự đoán trong ví dụ đó
là đúng.

**Ý nghĩa**

Hình ảnh minh họa trực quan cách mô hình phân loại từng ảnh và mức độ tự
tin tương ứng. Tuy nhiên, 15 ảnh chỉ là một nhóm ví dụ nhỏ, không đại
diện cho toàn bộ hiệu năng của mô hình. Không thể dựa vào việc cả 15 ảnh
đều dự đoán đúng để kết luận mô hình đạt độ chính xác 100%.

### 2.3. Ma trận nhầm lẫn (Confusion Matrix)

![Ma trận nhầm lẫn](checkpoints/confusion_matrix.png)

File: [`checkpoints/confusion_matrix.png`](checkpoints/confusion_matrix.png)  
Script: [`confusion_matrix.py`](confusion_matrix.py)

**Mục đích**

Chương trình nạp checkpoint, chạy suy luận trên toàn bộ 10.000 ảnh của
tập Test và sử dụng `sklearn.metrics.confusion_matrix` để tính ma trận
nhầm lẫn. Seaborn được dùng để biểu diễn kết quả dưới dạng heatmap.

Trong ma trận:

-   Trục dọc (Actual label) biểu diễn lớp thực tế.
-   Trục ngang (Predicted label) biểu diễn lớp mô hình dự đoán.
-   Các ô trên đường chéo chính là số ảnh được phân loại đúng.
-   Các ô ngoài đường chéo là số ảnh bị phân loại nhầm.

**Kết quả tổng quan**

Tổng các giá trị trên đường chéo chính là 8.845 ảnh dự đoán đúng trên
tổng số 10.000 ảnh. Accuracy tính từ ma trận là:

**Accuracy = 8.845 / 10.000 × 100% = 88,45%.**

Kết quả này trùng với mức Test Accuracy 88,45% của Arch 5 trong biểu đồ
thử nghiệm. Đây là dấu hiệu nhất quán giữa hai kết quả được cung cấp; để
khẳng định tuyệt đối chúng được tạo từ cùng một phiên bản checkpoint,
cần xác nhận checkpoint đã dùng khi chạy từng script.

**Một số lớp được phân loại tốt**

-   Bag: 976/1.000 ảnh được phân loại đúng (97,6%).
-   Trouser: 968/1.000 ảnh được phân loại đúng (96,8%).
-   Ankle boot: 966/1.000 ảnh được phân loại đúng (96,6%).
-   Sandal: 954/1.000 ảnh được phân loại đúng (95,4%).
-   Sneaker: 942/1.000 ảnh được phân loại đúng (94,2%).

**Một số nhầm lẫn đáng chú ý**

-   Shirt bị dự đoán thành T-shirt/top: 155 ảnh.
-   Pullover bị dự đoán thành Coat: 117 ảnh.
-   Coat bị dự đoán thành Pullover: 88 ảnh.
-   Shirt bị dự đoán thành Pullover: 83 ảnh.
-   Shirt bị dự đoán thành Coat: 71 ảnh.
-   T-shirt/top bị dự đoán thành Shirt: 69 ảnh.

Các nhầm lẫn tập trung đáng kể ở những loại trang phục có hình dáng
tương đối giống nhau, đặc biệt là Shirt, T-shirt/top, Pullover và Coat.
Ngược lại, các lớp có đặc điểm hình dạng dễ phân biệt hơn như Bag và
Trouser có số lượng dự đoán đúng cao.

**Ý nghĩa**

Confusion Matrix không chỉ cho biết độ chính xác tổng thể mà còn chỉ ra
mô hình thường nhầm lẫn giữa những lớp nào. Từ đó, có thể xác định
các lớp cần cải thiện và định hướng phân tích sâu hơn về dữ liệu hoặc
đặc trưng hình ảnh.

