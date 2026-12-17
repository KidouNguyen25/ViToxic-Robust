<!--
Cách sửa file này
- Sửa chữ trực tiếp, thêm hoặc xóa đoạn tùy ý. Sửa xong báo lại, nội dung sẽ được chuyển vào LaTeX.
- Giữ dạng [@...] cho trích dẫn. Công thức nằm trong $...$ hoặc $$...$$.
- Số chương, mục, bảng, hình tự đánh lại khi biên dịch, không cần sửa tay.
- Dòng "> Hình ..." chỉ sửa được chú thích, hình vẽ giữ trong LaTeX.
-->

# Trang bìa
- Trường: Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội
- Loại báo cáo: Báo cáo bài tập lớn Xử lý ngôn ngữ tự nhiên (INT3406)
- Đề tài: ViToxic-Robust: nhận diện ngôn ngữ độc hại tiếng Việt theo sự kiện có bằng chứng và đánh giá độ bền vững trước ngôn ngữ Internet
- Giảng viên: TS. Vương Thị Hải Yến
- Sinh viên: Nguyễn Đức Toàn. MSSV: 24020327
- Sinh viên: Nguyễn Thành Trung. MSSV: 24020354
- Sinh viên: Nguyễn Xuân Tùng. MSSV: 24020336
- Sinh viên: Hoàng Bá Quyền. MSSV: 24020291
- Nơi, năm: Hà Nội – 2026

# TÓM TẮT

Trên mạng xã hội tiếng Việt, các kiểu bình luận độc hại được du nhập, sáng tạo và thay đổi rất nhanh. Vài năm trước, cách né kiểm duyệt phổ biến là teencode, bỏ dấu, chèn ký tự; đến nay các cách khác như nói lái, nói kháy, chơi chữ và các từ ngữ brainrot (thối não) từ Internet lại càng phát triển mạnh. Trong khi đó, các bộ dữ liệu trước đây như ViHSD chỉ gán một nhãn cho cả bình luận, nên không cho biết bình luận thể hiện hành vi gì, nhắm vào ai và từ ngữ nào khiến nó trở nên độc hại. Trước vấn đề này, nhóm tái lập ba công trình uy tín đã công bố, đồng thời thử nghiệm xây dựng một mô hình đề xuất mang tên ViToxic-DualSense.

Ba công trình được tái lập gồm ViHOS (tìm vùng từ thù ghét, xúc phạm), ViSoBERT và ViHateT5 (phân loại trên ViHSD). Mỗi công trình do một thành viên phụ trách nghiên cứu. Trên ViHSD, ViSoBERT cho kết quả sát với bài báo, ViHateT5 đa nhiệm đạt đúng kết quả đã công bố, còn bản đơn nhiệm do nhóm tinh chỉnh thấp hơn bản đa nhiệm đôi chút. Trên ViHOS, XLM-R large và PhoBERT base bám sát bài báo, riêng PhoBERT large thấp hơn, còn BiLSTM-CRF lại cao hơn nhiều.

ViToxic-DualSense được xây dựng theo ý tưởng dự đoán từng *sự kiện độc hại* trong bình luận, gồm hành vi, bằng chứng (trigger, context), đối tượng và cơ sở nhắm tới, rồi từ đó mới gán nhãn HATE. Trên dữ liệu thật, việc thay bộ mã hóa subword huấn luyện từ đầu bằng ViSoBERT giúp kết quả cải thiện rõ. Tuy vậy, văn bản không dấu vẫn là điểm yếu lớn, kết quả giảm mạnh khi bỏ dấu. Nhóm cũng phát hiện với cách gộp mặc định, nhánh ký tự không tác động đến các đầu phân loại mức bình luận. Khi chuyển sang cách gộp `meanmax`, bản huấn luyện từ đầu được cải thiện, còn bản ViSoBERT thì không.

# Chương 1. Giới thiệu và cơ sở lý thuyết

## 1.1 Bối cảnh và bài toán

Bình luận độc hại tiếng Việt trên mạng ít khi viết đúng chính tả. Người viết dùng teencode, bỏ dấu, chèn ký tự vào giữa từ, hoặc mượn tiếng lóng và emoji để lách bộ lọc. Một danh sách từ cấm vì thế rất nhanh lỗi thời, còn mô hình học máy thì phụ thuộc vào cách dữ liệu được gán nhãn.

Vấn đề nằm ở chỗ nhãn hiện có khá thô. ViHSD [@vihsd] gán cho cả bình luận một trong ba nhãn CLEAN, OFFENSIVE, HATE. Nhìn vào nhãn đó, người kiểm duyệt biết bình luận có vấn đề nhưng không biết từ nào gây ra, người viết chỉ chửi thề hay đang công kích ai, và nếu công kích thì có phải vì vùng miền hay giới tính của người kia hay không. ViHOS [@vihos] đi thêm được một bước khi đánh dấu vùng từ độc hại, nhưng vẫn chưa cho biết ai bị nhắm tới.

Từ đó nhóm đặt bài toán như sau: cho một bình luận tiếng Việt, mô hình phải tìm ra các sự kiện độc hại trong đó, chỉ được bằng chứng ngay trong văn bản, rồi mới kết luận bình luận có phải thù ghét hay không. Trước khi xây mô hình, nhóm tái lập ba công trình đã có để hiểu chúng làm được gì và còn vướng ở đâu. Hình 1.1 tóm tắt các bước đã làm.

> Hình 1.1: Quy trình của dự án

## 1.2 Cơ sở lý thuyết

### 1.2.1 Ba cách phát biểu bài toán

Cách quen thuộc nhất là phân loại cả câu, như ViHSD. Cách thứ hai là tìm vùng từ gây độc hại, như ViHOS và SemEval-2021 Task 5 [@semeval]. Cách thứ ba là trích xuất có cấu trúc, tức là dự đoán cùng lúc hành vi, đối tượng và bằng chứng, gần với bài toán trích xuất sự kiện [@oneie]. Ba công trình nhóm tái lập thuộc hai cách đầu, còn mô hình đề xuất đi theo cách thứ ba.

### 1.2.2 Mô hình nền

Mốc thấp nhất trong báo cáo là TF-IDF kết hợp SVM tuyến tính, chỉ dựa vào n-gram từ và ký tự. BiLSTM-CRF [@bilstmcrf] là mô hình gán nhãn chuỗi cổ điển, được ViHOS dùng cùng embedding PhoW2V [@phow2v].

Trong họ BERT, PhoBERT [@phobert] học trên văn bản tiếng Việt chuẩn đã tách từ bằng VnCoreNLP [@vncorenlp], còn XLM-R [@xlmr] là mô hình đa ngữ, ở ViHOS được dùng trên âm tiết. ViSoBERT [@visobert] giữ kiến trúc của XLM-R nhưng học trên văn bản mạng xã hội tiếng Việt nên quen với emoji và teencode hơn. T5 [@t5] thì khác hẳn, tác vụ nào cũng được viết lại thành sinh văn bản. ViHateT5 [@vihatet5] áp dụng ý tưởng này cho nhiều tác vụ phát hiện thù ghét tiếng Việt cùng lúc.

### 1.2.3 Độ đo

Với bài toán phân loại, độ đo chính là Macro-F1. Gọi $P_c$ và $R_c$ là độ chính xác và độ phủ của lớp $c$:

$$
F1_c = \frac{2P_cR_c}{P_c+R_c},\qquad
\text{Macro-F1}=\frac{1}{|C|}\sum_{c\in C}F1_c .
$$

Lớp nào cũng có trọng số như nhau, dù nhiều hay ít mẫu. Điểm này cần nhớ khi đọc Chương 3, vì OFFENSIVE chỉ chiếm chưa tới 8% mỗi phần của ViHSD nhưng quyết định một phần ba điểm số.

Với bài toán tìm vùng, ViHOS tính F1 ở mức ký tự cho từng bình luận rồi lấy trung bình. Gọi $S^p_i$ và $S^g_i$ là tập vị trí ký tự mô hình đoán và tập đúng của bình luận $i$:

$$
F1_i = \frac{2\,|S^p_i \cap S^g_i|}{|S^p_i| + |S^g_i|},\qquad
\text{Char-F1}=\frac{1}{N}\sum_{i=1}^{N}F1_i ,
$$

trong đó $F1_i = 1$ nếu cả hai tập cùng rỗng và $F1_i = 0$ nếu chỉ một tập rỗng. Kết quả được xem theo ba nhóm: Single (bình luận có đúng một vùng độc hại), Multi (từ hai vùng trở lên) và All (toàn bộ test, gồm cả câu sạch).

## 1.3 Mục tiêu nghiên cứu

Nhóm đặt ra ba mục tiêu:

1. Tái lập ViHOS, ViSoBERT và ViHateT5, xem số công bố có lặp lại được không, nếu lệch thì lệch vì đâu.
2. Dựng một bộ dữ liệu tiếng Việt có nhãn ở mức sự kiện, đủ để huấn luyện thử.
3. Xây mô hình ViToxic-DualSense và kiểm tra hướng dự đoán sự kiện có khả thi hay không.

Hai mục tiêu sau gắn với năm câu hỏi nghiên cứu trong giao thức NLP-00 của dự án:

- **RQ1.** Cần lược đồ gán nhãn nào để biểu diễn nhiều hành vi độc hại cùng bằng chứng của chúng?
- **RQ2.** Phân loại ở mức sự kiện và tìm hai vùng văn bản ảnh hưởng thế nào đến khả năng nhận diện và giải thích?
- **RQ3.** Kết hợp ký tự với subword có giúp mô hình bền hơn trước ngôn ngữ Internet luôn thay đổi?
- **RQ4.** Huấn luyện từ đầu theo giai đoạn và curriculum ảnh hưởng đến hiệu năng ra sao?
- **RQ5.** Mô hình giữ được hiệu năng đến đâu khi văn hóa và ngôn ngữ thay đổi theo thời gian?

Báo cáo chỉ ghi những gì đã chạy và đo được đến ngày 16/12/2026. Câu hỏi nào chưa trả lời được sẽ được nói rõ ở Chương 4.

# Chương 2. Dữ liệu và xử lý dữ liệu

## 2.1 Các tập dữ liệu tiếng Việt hiện có

### 2.1.1 ViHSD

ViHSD [@vihsd] là tập bình luận mạng xã hội gán ba nhãn, đã chia sẵn train, dev và test. Khi kiểm tra lại, nhóm thấy hai điều đáng lưu ý. Nhãn lệch rất mạnh, CLEAN chiếm hơn 80% ở cả ba phần (Bảng 2.1). Ngoài ra có khá nhiều câu trùng giữa các phần: sau chuẩn hóa, 787 câu xuất hiện ở cả train lẫn test, 319 câu ở cả train lẫn dev. Nhóm vẫn giữ nguyên phần chia chính thức để so được với bài báo, và xét riêng các câu trùng này khi phân tích kết quả ở Mục 3.3.

**Bảng 2.1.** Phân bố nhãn của ViHSD

| Phần | Số câu | CLEAN | OFFENSIVE | HATE |
|---|---|---|---|---|
| train | 24.048 | 19.886 (82,69%) | 1.606 (6,68%) | 2.556 (10,63%) |
| dev | 2.672 | 2.190 (81,96%) | 212 (7,93%) | 270 (10,10%) |
| test | 6.680 | 5.548 (83,05%) | 444 (6,65%) | 688 (10,30%) |

### 2.1.2 ViHOS

ViHOS [@vihos] lấy từ ViHSD 5.528 bình luận HATE hoặc OFFENSIVE rồi thêm 5.528 bình luận CLEAN, tổng cộng 11.056 bình luận với khoảng 26.000 vùng được gán tay ở mức ký tự. Hơn một nửa mỗi phần là câu sạch, không có vùng nào (Bảng 2.2). Tỷ lệ này ảnh hưởng nhiều đến cách đọc điểm All ở Chương 3.

**Bảng 2.2.** Phân bố ViHOS theo số vùng độc hại trong mỗi bình luận

| Phần | Số câu | Sạch (không vùng) | Single (1 vùng) | Multi ($\geq 2$ vùng) |
|---|---|---|---|---|
| train | 8.844 | 4.552 (51,47%) | 1.970 (22,27%) | 2.322 (26,26%) |
| dev | 1.106 | 569 (51,45%) | 229 (20,71%) | 308 (27,85%) |
| test | 1.106 | 575 (51,99%) | 235 (21,25%) | 296 (26,76%) |

## 2.2 Xử lý dữ liệu

Cả hai tập trên đều không có nhãn mức sự kiện mà ViToxic-DualSense cần, nên nhóm tự dựng một bộ 10.000 mẫu để huấn luyện thử (Hình 2.1).

> Hình 2.1: Quy trình dựng bộ dữ liệu 10.000 mẫu

### 2.2.1 Thử lược đồ trên 100 bình luận

Trước khi làm bộ lớn, nhóm thử lược đồ gán nhãn trên 100 bình luận với ba bộ gán nhãn độc lập. Các khái niệm hành vi, đối tượng và cơ sở nhắm tới được giải thích ở Mục 3.6.1. Cần nói rõ là cả ba đều là mô hình ngôn ngữ, không phải người. Hệ số đồng thuận Krippendorff $\alpha$ đạt 0,867 cho hành vi, 0,815 cho trạng thái đối tượng, 0,784 cho cơ sở nhắm tới và thấp nhất là 0,651 cho HATE. Vẫn còn 24 bình luận có ít nhất một chỗ bất đồng. Kết quả này cho thấy hướng dẫn gán nhãn đủ rõ để làm tiếp, nhưng chưa nói được người thật có đồng thuận đến mức đó hay không.

### 2.2.2 Gán nhãn bạc cho dữ liệu thật

Dữ liệu thật là phần chung của ViHSD và ViHOS. ViHSD cho nhãn mức câu, ViHOS cho vùng độc hại, và nhóm viết luật để suy ra nhãn sự kiện từ hai nguồn này. Nhãn do luật tạo ra nên chỉ gọi là nhãn bạc:

- câu CLEAN không có vùng ViHOS là NORMAL, còn lại mỗi câu có một sự kiện với trigger là các vùng ViHOS gộp lại;
- câu khớp từ điển đe dọa, nguyền rủa là HARM; câu chỉ có từ tục và không nhắc tới ai là PROFANITY; các câu khác là ATTACK;
- cơ sở danh tính chỉ được gán khi nhãn gốc là HATE *và* trong câu có từ chỉ danh tính.

Bộ luật đầu tiên bỏ sót bình luận viết không dấu, vì từ khóa có dấu không khớp với chúng: trong các câu độc hại không dấu chỉ 0,4% được gán HARM, so với 3,0% ở câu có dấu. Bản hiện tại so khớp thêm dạng không dấu khi cả bình luận không có dấu nào, và tỷ lệ này tăng lên 2,4%.

### 2.2.3 Dữ liệu tổng hợp

Nhóm có tìm bộ dữ liệu độc hại tiếng Việt mới hơn nhưng không thấy bộ nào có nguồn gốc rõ ràng. Vì vậy nhóm dùng mô hình ngôn ngữ viết thêm 2.000 bình luận, chia thành 8 lô theo chủ đề như thể thao, học đường, vùng miền, tin tội phạm hay tranh cãi trên mạng. Tên riêng trong đó đều hư cấu. Sáu lô vào train, một lô vào dev, một lô vào test, nên các câu viết cùng lô không bao giờ nằm ở hai phần khác nhau.

Một lượt gán nhãn mù đồng thuận tới 99,5% về hành vi. Con số này cao vì câu được viết khá điển hình và hai lượt dùng cùng họ mô hình, chứ không chứng minh được nhãn đúng hay câu giống thực tế. Do đó điểm trên dữ liệu thật và dữ liệu tổng hợp luôn được báo riêng.

### 2.2.4 Bộ dữ liệu cuối và những điểm còn yếu

Bảng 2.3 là thành phần của bộ dữ liệu cuối. Trong phần thật, 400 câu NORMAL của dev và 900 câu NORMAL của test được lấy thêm từ dev và test chính thức của ViHSD; lý do phải thêm sẽ được kể ở Mục 3.7.2. NORMAL vì thế chiếm khoảng 48% dev và test thật, thấp hơn nhiều so với mức hơn 80% trong ViHSD, nên điểm trên bộ này không so được với điểm benchmark của ViHSD.

**Bảng 2.3.** Số bình luận theo hành vi, nguồn và phần chia

| Nguồn, phần | NORMAL | PROFANITY | ATTACK | HARM | Tổng |
|---|---|---|---|---|---|
| Thật, train | 3.113 | 188 | 1.955 | 62 | 5.318 |
| Thật, dev | 400 | 37 | 367 | 15 | 819 |
| Thật, test | 900 | 93 | 838 | 33 | 1.864 |
| Tổng hợp, train | 527 | 240 | 593 | 140 | 1.500 |
| Tổng hợp, dev | 85 | 40 | 100 | 25 | 250 |
| Tổng hợp, test | 84 | 40 | 99 | 26 | 249 |

Nhãn vẫn còn nhiễu. Nhóm đọc tay 60 hàng và thấy trigger thường hợp lý nhưng hành vi và đối tượng hay sai. Có 650 hàng kém chắc chắn đã được đánh dấu để người rà soát sau, và những hàng không bị đánh dấu cũng chưa được coi là đã kiểm chứng. Về quyền sử dụng, ViHSD và ViHOS ghi giấy phép MIT trên trang dữ liệu nhưng điều khoản của nền tảng gốc chưa xác minh được, nên nhóm không phát hành lại bộ này.

# Chương 3. Thực nghiệm, phân tích và đánh giá

## 3.1 Tái lập: nguyên tắc và tổng quan

Chương này kể lại quá trình làm theo thứ tự: tái lập ba công trình, rút kinh nghiệm, rồi xây mô hình đề xuất.

Cả ba công trình được tái lập theo cùng một nguyên tắc. Phần chia chính thức giữ nguyên, không lọc trùng ở dev và test. Checkpoint được chọn theo dev, test chỉ chấm sau khi đã chốt mô hình. Lần chạy nào cũng ghi lại seed, phiên bản thư viện, GPU và độ chính xác số học.

Mỗi công trình được chạy hai lượt. Lượt đầu do thành viên phụ trách thực hiện, trong báo cáo gọi là *bản nhóm*. Lượt sau chạy lại bằng mã viết riêng, phần lớn với ba seed, gọi là *bản độc lập*. Có hai lượt thì mới phân biệt được đâu là lỗi cài đặt, đâu là dao động bình thường giữa các lần chạy. Bảng 3.1 ghi máy và thông số của từng lượt, Bảng 3.2 đặt kết quả cạnh số công bố.

**Bảng 3.1.** Máy, thông số và seed của các lần tái lập

|  | **ViHOS** | **ViSoBERT** | **ViHateT5** |
|---|---|---|---|
| *Bản nhóm* |  |  |  |
| Máy | Colab, Tesla T4 | Colab, Tesla T4 | Colab; RTX 3050 6 GB |
| Thông số | AdamW $2\times10^{-5}$, batch 8–16, tối đa 10 epoch | AdamW $2\times10^{-5}$, batch 40, 10 epoch | AdamW $3\times10^{-4}$, batch $16\times2$, 4 epoch |
| Số học; seed | FP16; 42 | FP16; 42 | BF16, FP32; 42 |
| Thời gian | PhoBERT 518 s, XLM-R 2.042 s | 905 s | 1.015 s |
| VRAM đỉnh | 5.428 và 7.395 MB | 3.359 MB | 4.985 MB |
| *Bản độc lập* |  |  |  |
| Máy | Kaggle, Tesla T4 | Colab, Tesla T4 | Colab; Kaggle, Tesla T4 |
| Khác bản nhóm | batch 8, đủ 10 epoch, không weight decay | Transformers 4.46.3, tokenizer bản chậm | mã huấn luyện viết riêng |
| Seed | 42, 123, 2024 | 42, 123, 2024 | 42, 123, 2024 |

**Bảng 3.2.** Kết quả tái lập so với số công bố (ViHOS: Char-F1 trên All; ViHSD: Macro-F1)

| **Công trình** | **Bài báo** | **Bản nhóm** | **Bản độc lập** |
|---|---|---|---|
| ViHOS [@vihos] | XLM-R large 0,777; PhoBERT large 0,772 | PhoBERT-v2 0,828; XLM-R base 0,812 | XLM-R large 0,826; PhoBERT base 0,813 |
| ViSoBERT [@visobert] | 68,77 | 67,66 | $68,29 \pm 0,42$ |
| ViHateT5 [@vihatet5] | 68,67 (đa nhiệm) | 68,67 (đa nhiệm); 67,98 (đơn nhiệm) | 68,96 (đa nhiệm); $66,53 \pm 0,20$ (đơn nhiệm) |

## 3.2 ViHOS

### 3.2.1 Cách làm

Bài báo [@vihos] coi việc tìm vùng độc hại là gán nhãn chuỗi. Mỗi token nhận nhãn `B-T` nếu bắt đầu một vùng, `I-T` nếu nằm bên trong và `O` nếu nằm ngoài. Nhóm thử hai mô hình chính là PhoBERT, đọc văn bản đã tách từ, và XLM-R, đọc theo âm tiết; BiLSTM-CRF chạy thêm để làm mốc. Bản nhóm dùng `phobert-base-v2` và XLM-R base. Bản độc lập dùng đúng các checkpoint của bài báo, gồm PhoBERT và XLM-R ở cả hai cỡ base và large. Hình 3.1 vẽ đường đi từ dữ liệu đến điểm số.

> Hình 3.1: Quy trình huấn luyện và chấm điểm ViHOS

### 3.2.2 Vấn đề và cách giải quyết

Vấn đề đầu tiên là ba notebook của tác giả không còn chạy được. Chúng cần TensorFlow 1.15 và Keras 2.2.4, khai báo sai kích thước lớp tuyến tính cho `phobert-large`, đọc sai tên cột CSV và tính macro-F1 trên cả phần padding. Nhóm viết lại toàn bộ bằng PyTorch và giữ các siêu tham số chính của bài báo.

Vấn đề thứ hai khó hơn. Tệp nhãn BIO không ghi vị trí ký tự, trong khi điểm lại tính theo ký tự, nên phải dò từng token trong văn bản gốc để lấy lại vị trí. Muốn biết bước dò này có làm mất điểm hay không, nhóm đưa chính nhãn đúng đi qua nó. Nếu chỉ dò đơn thuần thì F1 được 0,966, tức là một mô hình hoàn hảo cũng mất hơn 3 điểm phần trăm chỉ vì cách chấm. Nguyên nhân là vùng đúng có tính cả khoảng trắng giữa hai token liền nhau và bỏ dấu câu ở hai đầu. Thêm hai quy tắc này, mức trần ở bản độc lập lên 0,9959 với âm tiết và 0,9875 với từ.

PhoW2V cũng gây rắc rối. Lần chạy đầu của bản nhóm không tải được tệp embedding, BiLSTM-CRF phải khởi tạo ngẫu nhiên và chỉ đạt 0,563 ở Single, 0,640 ở Multi. Khi chạy lại với một bản sao PhoW2V trên Google Drive, phủ 52,17% từ vựng, hai số này lên 0,654 và 0,671. Bản độc lập không có tệp nên vẫn dùng embedding ngẫu nhiên. Ngoài ra `phobert-large` trả lỗi 403 vì chưa được cấp quyền, phải xin quyền trên Hugging Face rồi mới chạy tiếp được.

### 3.2.3 Kết quả và mức tăng giảm theo nhóm dữ liệu

**Bảng 3.3.** Char-F1 trên test ViHOS. Bản độc lập là trung bình ba seed, độ lệch chuẩn ở Single và Multi không quá 0,019

|  | Single |  |  | Multi |  |  | All |  |
|---|---|---|---|---|---|---|---|---|
| Mô hình | Bài báo | Nhóm | Độc lập | Bài báo | Nhóm | Độc lập | Nhóm | Độc lập |
| PhoBERT base (nhóm: v2) | 0,702 | 0,707 | 0,695 | 0,709 | 0,736 | 0,707 | 0,828 | 0,813 |
| PhoBERT large | 0,707 | – | 0,686 | 0,732 | – | 0,709 | – | 0,809 |
| XLM-R base | 0,720 | 0,700 | 0,697 | 0,733 | 0,714 | 0,718 | 0,812 | 0,810 |
| XLM-R large | 0,721 | – | 0,716 | 0,736 | – | 0,737 | – | 0,826 |
| BiLSTM-CRF, âm tiết | 0,433 | 0,654 | 0,555 | 0,507 | 0,671 | 0,623 | 0,776 | 0,762 |
| BiLSTM-CRF, từ | 0,359 | – | 0,608 | 0,401 | – | 0,630 | – | 0,755 |

So với bài báo, XLM-R large và PhoBERT base lặp lại tốt nhất, lệch không quá 0,007 ở cả Single lẫn Multi (Bảng 3.3). XLM-R base thấp hơn 0,015 đến 0,024 và PhoBERT large thấp hơn 0,021 đến 0,023, đều vượt quá dao động giữa ba seed. Nhóm chưa tìm được nguyên nhân chắc chắn; với XLM-R base, có thể do scheduler hoặc tokenizer khác với thư viện `simpletransformers` mà tác giả dùng. Đáng chú ý là PhoBERT large không hơn PhoBERT base như trong bài báo, dù số tham số gần gấp ba.

Nhìn theo nhóm dữ liệu, Multi luôn cao hơn Single. Mức tăng ở PhoBERT và XLM-R là 0,012 đến 0,030, và bài báo cũng có xu hướng này. Bài báo giải thích rằng bình luận có nhiều vùng độc hại thì cho mô hình nhiều bằng chứng hơn.

Câu sạch lại là nhóm dễ nhất. Các Transformer đạt 0,90 đến 0,93 trên câu sạch, trong khi trên câu có vùng độc hại chỉ 0,70 đến 0,73. Câu sạch chiếm hơn nửa test nên kéo All lên 0,81 đến 0,83, cao hơn bài báo ở mọi mô hình. Bài báo không nói câu sạch được chấm thế nào, vì vậy nhóm chỉ dùng Single và Multi để đối chiếu, còn All để so các lần chạy với nhau.

Khi xem từng token, mô hình tìm điểm bắt đầu vùng tốt hơn là kéo hết vùng. Với PhoBERT của bản nhóm, F1 của `B-T` là 71,30% còn `I-T` chỉ 57,87%, và lỗi nhiều nhất của `I-T` là bị đoán thành `O` (373 token), tức là vùng bị cắt sớm.

BiLSTM-CRF là trường hợp lạ. Điểm của nhóm cao hơn bài báo rất nhiều ở cả hai lượt, kể cả khi không có PhoW2V. Nhóm chưa giải thích được nên không coi đây là tái lập thành công.

Theo dõi huấn luyện cũng cho thấy không nên dừng theo loss. Với PhoBERT base ở bản độc lập, loss trên dev tăng từ khoảng 0,35 lên hơn 0,6 ở epoch 10, trong khi Char-F1 trên dev (seed 42) vẫn nhích từ 0,767 lên 0,786.

## 3.3 ViSoBERT trên ViHSD

### 3.3.1 Cách làm

Mục đích của phần này là kiểm tra số công bố có lặp lại được không. Bài báo [@visobert] đạt accuracy 88,51, Weighted-F1 88,31 và Macro-F1 68,77 trên test ViHSD. Nhóm lấy checkpoint `uitnlp/visobert`, gắn đầu phân loại ba lớp và tinh chỉnh theo đúng cấu hình bài báo nêu: 10 epoch, batch 40, tối đa 128 token, AdamW với tốc độ học $2\times10^{-5}$. Văn bản được giữ nguyên, không tách từ, còn cả emoji và teencode. Bản nhóm chạy seed 42 trên Tesla T4 hết khoảng 15 phút. Bản độc lập chạy ba seed để xem điểm dao động bao nhiêu, vì bài báo không công bố seed.

### 3.3.2 Vấn đề và cách giải quyết

Lỗi nguy hiểm nhất nằm ở tokenizer, vì nó không báo gì cả. Với Transformers 5.x, `AutoTokenizer` đọc tệp BPE của ViSoBERT nhưng lại giải mã theo kiểu Unigram, khiến âm tiết tiếng Việt bị cắt sai. Chương trình vẫn chạy bình thường, chỉ có điểm là thấp đi. Checkpoint còn thiếu `tokenizer_config.json` nên độ dài câu không bị giới hạn, trong khi train có bình luận dài tới 7.250 token, vượt xa mức 512 của mô hình. Bản nhóm bỏ `AutoTokenizer`, gọi thẳng SentencePiece, tự ánh xạ lại ID và chặn độ dài ở 128. Bản độc lập chọn cách khác là ghim Transformers 4.46.3 rồi dùng tokenizer bản chậm.

Vấn đề thứ hai là quá khớp. Nhóm theo mặc định của thư viện tác giả dùng nên không có weight decay, và ở bản nhóm loss trên dev thấp nhất ngay từ epoch 1 (0,328) rồi tăng lên 0,799 ở epoch 10 (Hình 3.2). Nhóm giữ nguyên cấu hình để còn so được với bài báo, nhưng chọn epoch theo Macro-F1 trên dev chứ không lấy epoch cuối.

> Hình 3.2: Loss huấn luyện và loss trên dev của ViSoBERT (bản nhóm)

### 3.3.3 Kết quả và lý do chênh lệch

**Bảng 3.4.** ViSoBERT trên test ViHSD (%)

|  |  |  |  | F1 từng lớp |  |  |
|---|---|---|---|---|---|---|
| Nguồn | Accuracy | Weighted-F1 | Macro-F1 | CLEAN | OFFENSIVE | HATE |
| Bài báo | 88,51 | 88,31 | 68,77 | – | – | – |
| Bản nhóm, seed 42 | 88,52 | 88,01 | 67,66 | 94,50 | 45,13 | 63,36 |
| Bản độc lập, seed 42 | 88,47 | 88,17 | 68,68 | 94,43 | 47,91 | 63,68 |
| Bản độc lập, seed 123 | 88,46 | 88,11 | 68,36 | 94,39 | 46,04 | 64,66 |
| Bản độc lập, seed 2024 | 87,98 | 87,85 | 67,84 | 94,28 | 46,55 | 62,69 |
| Trung bình bản độc lập | $88,30 \pm 0,28$ | $88,05 \pm 0,17$ | $68,29 \pm 0,42$ |  |  |  |

Accuracy của bản nhóm gần như trùng bài báo (88,52 so với 88,51). Macro-F1 thì thấp hơn 1,11 điểm ở bản nhóm và 0,48 điểm ở trung bình bản độc lập (Bảng 3.4). Nhóm đánh giá ViSoBERT tái lập được, và phần chênh có thể giải thích như sau.

Lý do rõ nhất là lớp OFFENSIVE. Lớp này chỉ có 444 trong 6.680 câu test nhưng chiếm một phần ba Macro-F1. Tính từ ma trận nhầm lẫn của bản nhóm, chỉ cần khoảng 17 câu OFFENSIVE đang bị đoán thành CLEAN được đoán đúng là Macro-F1 đã tăng hơn 1 điểm, trong khi accuracy chỉ nhích 0,25 điểm.

Kế đến là seed. Ba seed của bản độc lập cho Macro-F1 từ 67,84 đến 68,68, và epoch tốt nhất cũng khác hẳn nhau (3, 9 và 10). Số 68,77 của bài báo cách trung bình này khoảng 1,1 lần độ lệch chuẩn. Tác giả ViHateT5 [@vihatet5] khi chạy lại ViSoBERT cũng chỉ được 67,71, rất gần bản nhóm.

Quá khớp cũng góp một phần. Ở bản nhóm, F1 của OFFENSIVE là 57,30 trên dev nhưng chỉ còn 45,13 trên test. Dev chỉ có 212 câu thuộc lớp này, nên epoch được chọn dễ hợp với dev hơn là với test. Phiên bản thư viện và FP16 cũng có thể ảnh hưởng, nhưng nhóm chưa chạy thí nghiệm tách riêng nên không khẳng định.

Câu trùng giữa train và test thì không phải nguyên nhân. Mô hình đoán đúng cả 712 câu test trùng với train và cùng nhãn, nhưng chỉ đúng 12,94% trên 85 câu trùng mà nhãn lại khác. Hai phía bù trừ nhau, bỏ hết câu trùng thì Macro-F1 là 67,67, gần như không đổi. Chi tiết này cho thấy mô hình học thuộc câu đã gặp, và bản thân ViHSD cũng có nhiễu nhãn.

Phần phân tích lỗi còn cho hai nhận xét có ích về sau. Mô hình rất tự tin kể cả khi sai, 565 trong 767 lỗi (73,7%) có xác suất từ 0,90 trở lên, nên không thể dựa vào xác suất đầu ra để lọc câu cần người duyệt. Bình luận dài cũng khó hơn hẳn, Macro-F1 giảm từ 74,22 ở câu tối đa 5 từ xuống 60,98 ở câu 16 đến 40 từ.

## 3.4 ViHateT5 trên ViHSD

### 3.4.1 Cách làm

ViHateT5 [@vihatet5] không có đầu phân loại. Đầu vào là chuỗi `hate-speech-detection:` nối với bình luận, đầu ra là chữ CLEAN, OFFENSIVE hoặc HATE do mô hình tự sinh. Checkpoint tác giả công bố đã học đa nhiệm trên cả ViHSD, ViCTSD và ViHOS, nên đem so thẳng với ViSoBERT hay PhoBERT chỉ học ViHSD thì không công bằng. Vì vậy nhóm làm hai phần. Phần A chạy lại checkpoint đa nhiệm `ViHateT5-base-HSD` để kiểm tra số công bố. Phần B lấy `ViHateT5-base` rồi tự tinh chỉnh đơn nhiệm, chỉ dùng train của ViHSD, với seed 42 và 4 epoch.

### 3.4.2 Vấn đề và cách giải quyết

Trở ngại đầu tiên là phần cứng. Chiếc RTX 3050 6 GB của nhóm chạy suy luận được, nhưng tinh chỉnh với batch 8 thì hết VRAM và chậm hẳn. Hạ xuống batch 4 vẫn mất khoảng 26 phút mỗi epoch. Nhóm chuyển phần tinh chỉnh sang Google Colab, còn khoảng 4 phút mỗi epoch, rồi tải checkpoint về máy chấm lại để đối chiếu.

Checkpoint gốc chỉ có trọng số Flax nên phải chuyển sang PyTorch trước khi dùng. T5 cũng dễ mất ổn định ở FP16, vì vậy nhóm chạy bằng BF16 hoặc FP32. Riêng việc đổi giữa hai kiểu số này đã làm 10 trong 6.680 câu test đổi nhãn, còn cùng BF16 trên hai máy thì lệch 3 câu. Từ đó nhóm coi chênh lệch dưới 0,2 điểm là nhiễu tính toán.

### 3.4.3 Đơn nhiệm so với đa nhiệm

**Bảng 3.5.** ViHateT5 trên ViHSD (%), bản nhóm

|  | Macro-F1 |  | F1 từng lớp, test |  |  | Độ phủ |
|---|---|---|---|---|---|---|
| Thiết lập | dev | test | CLEAN | OFFENSIVE | HATE | HATE |
| Bài báo, đa nhiệm | – | 68,67 | – | – | – | – |
| A: đa nhiệm, RTX 3050, FP32 | 71,16 | 68,67 | 94,74 | 48,45 | 62,81 | 60,76 |
| A: đa nhiệm, Colab, BF16 | 70,93 | 68,84 | 94,74 | 48,65 | 63,14 | 60,76 |
| B: đơn nhiệm, Colab, BF16 | 70,70 | 67,98 | 94,17 | 49,82 | 59,95 | 54,94 |
| B: chấm lại trên RTX 3050, BF16 | 70,74 | 67,93 | 94,17 | 49,57 | 60,05 | 54,94 |

Phần A ra đúng 68,67 như bài báo (Bảng 3.5). Phần B đạt 67,98, thấp hơn đa nhiệm 0,69 điểm. Phần thua nằm chủ yếu ở lớp HATE: độ phủ giảm từ 60,76 xuống 54,94, số câu HATE bị đoán thành CLEAN tăng từ 196 lên 250. Ngược lại, ở lớp OFFENSIVE bản đơn nhiệm còn nhỉnh hơn 1,37 điểm. Có thể ViCTSD và ViHOS đã giúp bản đa nhiệm nhận ra những câu thù ghét không dùng từ chửi trực tiếp, nhưng nhóm chưa kiểm chứng riêng điều này.

Hai bản đoán giống nhau ở 93,23% số câu, nên khác biệt thật ra không lớn. Bản đơn nhiệm cũng bão hòa rất nhanh, Macro-F1 trên dev cao nhất ở epoch 2 (70,70) rồi giảm còn 69,27 ở epoch 4 dù loss huấn luyện vẫn giảm.

### 3.4.4 So với các mô hình họ BERT

**Bảng 3.6.** ViHateT5 và các mô hình họ BERT trên test ViHSD (%). Hai dòng đầu lấy từ bài báo ViHateT5, các dòng sau là bản nhóm

| Mô hình | Macro-F1 | F1 OFFENSIVE | F1 HATE | Độ phủ HATE | Giây/epoch |
|---|---|---|---|---|---|
| PhoBERT-v2 | 66,60 | – | – | – | – |
| ViSoBERT | 67,71 | – | – | – | – |
| ViSoBERT | 67,66 | 45,13 | 63,36 | 61,19 | 87 |
| ViHateT5 đơn nhiệm | 67,98 | 49,82 | 59,95 | 54,94 | 243 |
| ViHateT5 đa nhiệm | 68,67 | 48,45 | 62,81 | 60,76 | – |

Nhóm chưa tự chạy PhoBERT trên ViHSD nên số của PhoBERT lấy từ bài báo ViHateT5. Nếu chỉ xét bản đơn nhiệm cho cùng điều kiện, ViHateT5 đạt 67,98, cao hơn PhoBERT-v2 và ngang ViSoBERT của nhóm (Bảng 3.6). Khoảng cách với ViSoBERT là 0,32 điểm, nhỏ hơn dao động giữa các seed, nên chưa thể nói mô hình nào hơn.

Ưu điểm của ViHateT5 là một mô hình làm được nhiều tác vụ, chỉ cần đổi tiền tố, và học chung nhiều tập dữ liệu có vẻ có lợi cho lớp HATE. Nó bắt OFFENSIVE tốt hơn ViSoBERT, và trong mọi lần chạy chưa lần nào sinh ra chuỗi ngoài ba nhãn. ViHateT5 và ViSoBERT cũng nhận thẳng văn bản thô, còn PhoBERT vốn học trên văn bản đã tách từ.

Nhược điểm nằm ở độ phủ HATE và chi phí. Bản đơn nhiệm chỉ bắt được 54,94% câu HATE, kém ViSoBERT hơn 6 điểm, mà với kiểm duyệt thì bỏ sót câu thù ghét là lỗi nặng. Mỗi epoch mất khoảng 243 giây so với 87 giây của ViSoBERT, dù thiết lập hai bên không hoàn toàn giống nhau. Vì sinh ra chữ, mô hình không có sẵn xác suất cho từng lớp, muốn đặt ngưỡng phải làm thêm một bước. ViSoBERT gọn hơn và quen với ngôn ngữ mạng xã hội; đây cũng là bộ mã hóa nhóm dùng lại trong mô hình đề xuất.

## 3.5 Đúc kết kinh nghiệm

Làm xong ba công trình, nhóm rút ra mấy điều và dùng lại khi xây mô hình riêng.

Điều đầu tiên là phải cẩn thận với những lỗi không báo. Tokenizer cắt sai hay bước dò vị trí làm mất điểm đều không khiến chương trình dừng. Cách phòng là ghim phiên bản thư viện và kiểm tra từng bước bằng dữ liệu đã biết đáp án, như khi đo mức trần của ViHOS.

Một seed thì chưa đủ để kết luận. Các mô hình tốt trên ViHSD đều quanh 67 đến 69 điểm, trong khi chỉ đổi seed đã làm ViSoBERT dao động 0,84 điểm. Cách tính điểm cũng phải đọc kỹ trước khi so, vì câu sạch ở ViHOS và lớp OFFENSIVE ở ViHSD đều có thể làm con số tổng thay đổi mà chất lượng mô hình gần như không đổi.

Cuối cùng, hai điểm yếu lặp lại ở mọi mô hình phân loại là OFFENSIVE quá ít mẫu (F1 chỉ 45 đến 50%) và HATE hay bị đoán thành CLEAN. Với một nhãn chung cho cả câu, rất khó biết mô hình sai vì không thấy từ độc hại hay vì hiểu nhầm đối tượng. Do đó mô hình đề xuất tách riêng chửi thề, công kích, đe dọa, và phải chỉ ra được bằng chứng.

## 3.6 Mô hình đề xuất ViToxic-DualSense

### 3.6.1 Ý tưởng

ViToxic-DualSense không gán nhãn HATE ngay mà đi qua từng bước. Mô hình tìm sự kiện độc hại, xác định hành vi, chỉ ra bằng chứng và đối tượng, rồi HATE được suy ra từ những thông tin đó.

Hành vi có ba loại. PROFANITY là chửi thề không kèm công kích, ATTACK là công kích, xúc phạm hoặc hạ thấp, HARM là đe dọa, kích động hoặc nguyền rủa. Bình luận không có sự kiện nào là NORMAL. Nếu có nhiều sự kiện, hành vi chung lấy theo sự kiện nặng nhất, xếp từ HARM, ATTACK đến PROFANITY.

Bằng chứng gồm hai vùng. Trigger là đoạn ngắn nhất trực tiếp gây độc hại, còn context là đoạn vừa đủ để hiểu hành vi và đối tượng. Đối tượng có thể được nêu rõ (EXPLICIT), không nêu nhưng suy ra được (IMPLICIT), không có ai (NO_TARGET), hoặc không đủ bằng chứng để kết luận (UNKNOWN). Cơ sở nhắm tới cho biết người đó có bị công kích vì danh tính hay không. Chỉ nhắc tên một nhóm xã hội thì chưa bị coi là công kích theo danh tính.

Một liên kết $\ell$ giữa đối tượng và cơ sở được coi là thù ghét khi:

$$
\begin{split}
\text{HATE}(\ell) \iff{} & b \in \{\text{ATTACK}, \text{HARM}\}\\
& {}\wedge \text{basis}(\ell) = \text{IDENTITY\_BASED} \wedge E_{\text{id}}(\ell),
\end{split}
$$

với $b$ là hành vi và $E_{\text{id}}$ là bằng chứng cho thấy đối tượng bị tấn công vì danh tính. Như vậy một câu chửi tục không tự động thành thù ghét. Nó chỉ thành thù ghét khi công kích hoặc đe dọa ai đó vì họ là ai, và văn bản có bằng chứng cho điều này.

### 3.6.2 Kiến trúc

Mô hình đọc bình luận qua hai nhánh (Hình 3.3). Nhánh ký tự dùng hai lớp tích chập để bắt các kiểu viết biến dạng, nhánh subword nắm nghĩa của câu. Hai vectơ của mỗi token được nối lại rồi đưa vào các đầu dự đoán: hành vi, trạng thái đối tượng, cơ sở nhắm tới và bốn đầu tìm vùng bằng chứng.

Nhóm làm hai biến thể. Bản FS học từ đầu với Transformer 4 lớp, khoảng 6,16 triệu tham số. Bản PT thay nhánh subword bằng ViSoBERT, tổng cộng khoảng 98,1 triệu tham số. Đặt hai bản cạnh nhau thì biết được tiền huấn luyện đóng góp bao nhiêu.

> Hình 3.3: Kiến trúc ViToxic-DualSense

### 3.6.3 Giữ vị trí trên văn bản gốc

Bằng chứng chỉ có ích khi trỏ đúng vào chữ người dùng đã viết. Vì vậy văn bản gốc được giữ nguyên, còn mô hình đọc một bản chuẩn hóa song song (RDN), trong đó khoảng trắng thừa được gộp lại, dấu đưa về dạng NFC và ký tự ẩn bị bỏ. Teencode, emoji và lỗi chính tả vẫn để nguyên. Mỗi token nhớ vị trí ký tự gốc của nó (Hình 3.4), nên vùng nào mô hình đoán ra cũng quy về được văn bản ban đầu.

> Hình 3.4: Căn chỉnh từ subword về văn bản gốc qua RDN (_ đánh dấu đầu từ)

Bài học về tokenizer được dùng lại ngay ở đây. Nhóm nạp ViSoBERT qua `AutoTokenizer` rồi thử trên 600 câu thì 587 câu bị cắt khác với mô hình SentencePiece gốc. Vì thế pipeline gọi thẳng SentencePiece, giống cách làm ở Mục 3.3.

### 3.6.4 Cách huấn luyện

Mỗi bình luận được học theo sự kiện nặng nhất của nó. Phần nào chưa biết chắc, ví dụ đối tượng UNKNOWN, thì bị che đi để mô hình không phải học một nhãn đoán mò. Hàm mất mát là tổng có trọng số của các phần còn lại:

$$
\mathcal{L} = \sum_{k} \lambda_k \mathcal{L}_k ,
$$

với $\lambda$ bằng 1 cho hành vi và trigger, 0,5 cho các tác vụ khác. Hành vi dùng cross-entropy có trọng số lớp để PROFANITY và HARM không bị các lớp lớn lấn át.

Nhóm thử thêm một bộ chấm điểm toàn cục theo ý tưởng của OneIE [@oneie]. Các đầu dự đoán làm việc độc lập nên có thể cho ra tổ hợp mâu thuẫn. Bộ chấm này chỉ xét 16 tổ hợp hợp lệ của hành vi, trạng thái đối tượng và cơ sở. Điểm của tổ hợp $y$ là

$$
s(y) = \log p(y_b) + \log p(y_s) + \log \sigma(z_{y_a}) + \mathbf{u}^{\top}\mathbf{f}(y),
$$

trong đó ba số hạng đầu là điểm của từng đầu dự đoán (bỏ số hạng không áp dụng), $\mathbf{f}(y)$ là vectơ 23 đặc trưng đồng xuất hiện và $\mathbf{u}$ là trọng số học được. Tổ hợp có điểm cao nhất được chọn.

## 3.7 Thiết lập huấn luyện và baseline của mô hình đề xuất

### 3.7.1 Baseline TF-IDF + SVM

Để có một mốc thấp trên ViHSD, nhóm chạy SVM tuyến tính với đặc trưng TF-IDF của n-gram từ (1–2) và n-gram ký tự (2–5). Cả huấn luyện lẫn chấm điểm chỉ mất 26 giây trên CPU. Macro-F1 đạt 62,00, thấp hơn các mô hình của bản nhóm ở Mục 3.3 và 3.4 khoảng 6 đến 7 điểm. Accuracy 86,71 nhìn qua khá cao, nhưng mô hình chỉ tìm được 29,50% câu OFFENSIVE. Baseline này giải bài toán ba lớp của ViHSD nên không so trực tiếp được với DualSense, vốn dự đoán bốn loại hành vi trên một bộ dữ liệu khác.

### 3.7.2 Thiết lập và những lần chạy đầu

**Bảng 3.7.** Thông số huấn luyện ViToxic-DualSense

| Hạng mục | FS | PT (ViSoBERT) |
|---|---|---|
| Nhánh subword | Transformer 4 lớp, $d=256$ | ViSoBERT, chiếu $768\rightarrow256$ |
| Tokenizer | BPE 8.000, học trên train | BPE của ViSoBERT |
| Tốc độ học | $5\times10^{-4}$ | $3\times10^{-5}$ (ViSoBERT), $5\times10^{-4}$ (phần mới) |
| Epoch; batch | 15; 64 | 8; 32 |
| Số tham số | 6.164.241 | 98.096.657 |
| Thời gian trên Tesla T4 | khoảng 95 s | khoảng 350 s |
| Chung | AdamW [@adamw], weight decay 0,01, warmup 6%, FP16, tối đa 128 token |  |
| Seed | 42 cho lượt chính; 42, 123, 2024 cho lượt lặp lại |  |

Lần chạy đầu trên Kaggle cho thấy pipeline đã thông, nhưng cũng lộ ra một lỗi của dữ liệu. Toàn bộ câu NORMAL thật đều rơi vào train, vì các bình luận CLEAN nằm trong ViHOS đều thuộc train của ViHSD. Dev và test thật chỉ còn câu độc hại, nên mô hình có đoán nhầm câu sạch thành độc hại thì cũng không ai biết. Nhóm thêm 400 câu sạch vào dev, 900 câu vào test rồi chạy lại, và lúc đó mới thấy 209 trong 900 câu sạch bị đoán thành ATTACK.

Loss huấn luyện của FS về gần 0 trong khi điểm trên dev đứng yên, dấu hiệu rõ của quá khớp, nên bước tiếp theo là thử ViSoBERT làm bộ mã hóa. Hàng đợi GPU của Kaggle lần đó hơn bốn tiếng vẫn chưa tới lượt, nhóm phải chuyển nguyên gói mã và dữ liệu sang Colab. Cấu hình FS chạy lại trên Colab cho đúng các số đã có trên Kaggle, nên việc đổi máy không ảnh hưởng đến kết quả.

Sau đó bộ luật gán nhãn được sửa cho bình luận không dấu, và mọi cấu hình phải chạy lại từ đầu. Các số dưới đây đều lấy từ bản dữ liệu cuối, với epoch được chọn theo Macro-F1 trên dev.

### 3.7.3 Kết quả

**Bảng 3.8.** Kết quả DualSense (seed 42). Từ cột Accuracy trở đi tính trên test thật, trong ngoặc là số mẫu

|  | Macro-F1 |  |  |  | F1 từng lớp |  |  |  |  |
|---|---|---|---|---|---|---|---|---|---|
|  | thật | tổng | Accu- | F1 | NORM. | PROF. | ATTACK | HARM | HATE |
| Cấu hình |  | hợp | racy | trigger | (900) | (93) | (838) | (33) | (42) |
| FS | 0,536 | 0,673 | 0,692 | 0,519 | 0,741 | 0,400 | 0,677 | 0,328 | 0,38 |
| FS + toàn cục | 0,544 | 0,738 | 0,705 | 0,538 | 0,754 | 0,407 | 0,694 | 0,321 | 0,34 |
| PT | 0,699 | 0,942 | 0,826 | 0,677 | 0,856 | 0,604 | 0,828 | 0,509 | 0,61 |
| PT + toàn cục | 0,644 | 0,942 | 0,808 | 0,666 | 0,840 | 0,520 | 0,815 | 0,400 | 0,58 |

Thay bộ mã hóa học từ đầu bằng ViSoBERT là thay đổi có tác dụng rõ nhất. Macro-F1 trên test thật tăng từ 0,536 lên 0,699 và lớp nào cũng tăng (Bảng 3.8). FS để lọt 31% câu ATTACK thành NORMAL, với ViSoBERT còn 10% (Hình 3.5). HARM và PROFANITY vẫn khó nhất, một phần vì test thật chỉ có 33 và 93 câu. HATE chỉ có 42 câu dương nên cột này dao động mạnh, chỉ nên xem để tham khảo.

Điểm trên dữ liệu tổng hợp cao hơn hẳn, tới 0,942 với ViSoBERT. Con số này không có nghĩa là mô hình đã tốt, vì câu tổng hợp được viết điển hình nên dễ đoán hơn câu thật.

> Hình 3.5: Ma trận nhầm lẫn hành vi trên test thật: FS và ViSoBERT

### 3.7.4 Kiểm tra lại nhánh ký tự

Khi đọc lại mã, nhóm phát hiện nhánh ký tự thật ra không ảnh hưởng gì đến hành vi. Các đầu mức bình luận chỉ nhìn token [CLS], mà token này không ứng với ký tự nào nên phần ký tự của nó bằng 0. Nhóm thử thay chuỗi ký tự đầu vào và điểm hành vi vẫn giữ nguyên. Nghĩa là ở các lần chạy trước, nhánh này chỉ có tác dụng với phần tìm vùng.

Nhóm sửa bằng cách gộp `meanmax`: ngoài [CLS], đầu phân loại nhận thêm trung bình và cực đại của các token. Các cấu hình được huấn luyện lại với ba seed. Để biết phần nào là công của ký tự, nhóm chạy thêm một bản `meanmax` nhưng tắt ký tự (Bảng 3.9).

**Bảng 3.9.** Cách gộp và nhánh ký tự, trung bình $\pm$ độ lệch chuẩn qua ba seed

| Cấu hình | Test thật |  | Test tổng hợp | Test thật, bỏ dấu |
|---|---|---|---|---|
|  | Macro-F1 | F1 HATE | Macro-F1 | Macro-F1 |
| FS, `cls` | $0,532 \pm 0,010$ | $0,322 \pm 0,060$ | $0,734 \pm 0,053$ | $0,379 \pm 0,018$ |
| FS, `meanmax` | $0,593 \pm 0,025$ | $0,499 \pm 0,068$ | $0,830 \pm 0,017$ | $0,418 \pm 0,016$ |
| FS, `meanmax`, tắt ký tự | $0,566 \pm 0,014$ | $0,370 \pm 0,053$ | $0,772 \pm 0,021$ | $0,394 \pm 0,006$ |
| PT, `cls` | $0,703 \pm 0,003$ | $0,600 \pm 0,016$ | $0,938 \pm 0,003$ | $0,551 \pm 0,011$ |
| PT, `meanmax` | $0,680 \pm 0,011$ | $0,605 \pm 0,014$ | $0,939 \pm 0,004$ | $0,550 \pm 0,008$ |
| PT, `meanmax`, tắt ký tự | $0,672 \pm 0,019$ | $0,645 \pm 0,020$ | $0,931 \pm 0,007$ | $0,553 \pm 0,021$ |

Với FS, `meanmax` nâng Macro-F1 từ 0,532 lên 0,593 và cả ba seed đều tăng. Tuy vậy bản tắt ký tự cũng đã đạt 0,566, tức là hơn nửa mức tăng đến từ cách gộp, còn ký tự góp thêm 0,027. Ký tự có ích rõ hơn ở F1 của HATE (thêm 0,129) và trên dữ liệu tổng hợp (thêm khoảng 0,06), nơi có nhiều teencode và algospeak (cách viết để né kiểm duyệt).

Với ViSoBERT thì ngược lại. `meanmax` làm Macro-F1 giảm từ 0,703 xuống 0,680, seed nào cũng giảm, và nhóm chưa rõ vì sao.

Chấm điểm toàn cục không giúp được gì đáng kể. Tính trung bình ba seed, nó chỉ làm Macro-F1 thay đổi từ $-0,008$ đến $+0,011$ tùy cấu hình. Ở lượt đầu, ViSoBERT từng tụt 0,055 khi thêm bộ chấm này (Bảng 3.8), nhưng chạy lại đúng seed đó thì mức giảm không lặp lại. Nếu chỉ dừng ở một lần chạy, nhóm đã kết luận sai.

### 3.7.5 Văn bản không dấu

Viết không dấu rất hay gặp trên mạng, nên nhóm lấy các câu test có dấu, bỏ hết dấu rồi chấm lại (Hình 3.6).

> Hình 3.6: Macro-F1 trước và sau khi bỏ dấu tiếng Việt

Mọi mô hình đều giảm mạnh, 0,10 đến 0,17 trên dữ liệu thật và 0,18 đến 0,28 trên dữ liệu tổng hợp. ViSoBERT đọc câu không dấu chỉ được 0,541, ngang với FS đọc câu có dấu (0,533). Nhóm đã viết sẵn cấu hình huấn luyện có 30% mẫu bị bỏ dấu ngẫu nhiên, nhưng chưa kịp chạy trên GPU nên chưa biết có khắc phục được hay không.

# Chương 4. Kết luận

## 4.1 Tổng kết

Đối chiếu với ba mục tiêu ở Mục 1.3, nhóm đã làm được phần lớn nhưng chưa trọn. Với mục tiêu tái lập, ViSoBERT và ViHateT5 đa nhiệm cho kết quả khớp hoặc rất sát số công bố, XLM-R large và PhoBERT base trên ViHOS cũng vậy. PhoBERT large thấp hơn bài báo và BiLSTM-CRF cao hơn hẳn, cả hai chưa giải thích được. Với mục tiêu dữ liệu, nhóm có một bộ 10.000 mẫu kèm nhãn sự kiện, đủ để huấn luyện thử nhưng chưa đủ tin cậy để làm benchmark.

Với mục tiêu thứ ba, ViToxic-DualSense đã chạy trọn từ văn bản thô đến nhãn HATE kèm vùng bằng chứng. ViSoBERT làm bộ mã hóa cho kết quả tốt hơn hẳn học từ đầu, còn văn bản không dấu vẫn là điểm yếu lớn. Nhánh ký tự có ích cho bản học từ đầu sau khi sửa cách gộp, nhưng không giúp bản dùng ViSoBERT. Bảng 4.1 ghi mức độ trả lời từng câu hỏi nghiên cứu.

**Bảng 4.1.** Mức độ trả lời các câu hỏi nghiên cứu

|  | Hiện trạng |
|---|---|
| RQ1 | Đã có lược đồ sự kiện, ba bộ gán nhãn bằng mô hình đồng thuận 0,867 về hành vi; chưa kiểm chứng với người |
| RQ2 | Đã huấn luyện được phần tìm trigger (F1 0,52–0,68); chưa so sánh có và không có vùng bằng chứng |
| RQ3 | Trả lời một phần: ký tự giúp bản FS ($+0,027$ trên test thật), không giúp bản ViSoBERT |
| RQ4 | Mới so được học từ đầu với tiền huấn luyện; chưa thử huấn luyện theo giai đoạn và curriculum |
| RQ5 | Chưa làm vì chưa có dữ liệu theo thời gian |

## 4.2 Hạn chế và hướng phát triển

Hạn chế lớn nhất là nhãn. Dữ liệu thật dùng nhãn bạc do luật sinh ra, dữ liệu tổng hợp chưa có người rà soát, nên mọi số của DualSense mới cho biết pipeline chạy được đến đâu, chưa phải kết quả benchmark. Số mẫu HARM và HATE cũng còn nhỏ, và mô hình mới học sự kiện nặng nhất trong câu chứ chưa xử lý được bình luận có nhiều sự kiện.

Phần tái lập cũng còn chỗ hở. Bản nhóm chỉ chạy một seed, và ViHateT5 đơn nhiệm chênh 1,45 điểm giữa hai lượt chạy mà chưa rõ nguyên nhân. Ngoài ra, tác giả ViSoBERT từng đánh giá mô hình trên ViHSD, nên không loại trừ khả năng ViSoBERT đã gặp gián tiếp một số câu test khi tiền huấn luyện.

Nếu làm tiếp, việc đầu tiên là cho người rà soát 650 hàng đã đánh dấu, rồi gán nhãn một tập nhỏ với hai người độc lập và một người phân xử. Sau đó nhóm sẽ chạy cấu hình bỏ dấu ngẫu nhiên với ít nhất ba seed, tìm xem vì sao `meanmax` làm ViSoBERT giảm điểm, và so DualSense với PhoBERT, ViSoBERT, ViHateT5 trên cùng dữ liệu, cùng cách chấm. Muốn trả lời trọn RQ3 và RQ5 thì cần thêm tập kiểm tra riêng cho các kiểu viết biến dạng và tập theo thời gian.

# Tài liệu tham khảo

- [@vihsd] S. T. Luu, K. V. Nguyen, N. L.-T. Nguyen. *A Large-Scale Dataset for Hate Speech Detection on Vietnamese Social Media Texts*. Proceedings of IEA/AIE 2021, LNAI 12798, Springer, pp. 415–426, 2021.
- [@vihos] P. G. Hoang, C. D. Luu, K. Q. Tran, K. V. Nguyen, N. L.-T. Nguyen. *ViHOS: Hate Speech Spans Detection for Vietnamese*. Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics (EACL 2023), pp. 652–669, 2023.
- [@semeval] J. Pavlopoulos, J. Sorensen, L. Laugier, I. Androutsopoulos. *SemEval-2021 Task 5: Toxic Spans Detection*. Proceedings of the 15th International Workshop on Semantic Evaluation (SemEval-2021), 2021.
- [@oneie] Y. Lin, H. Ji, F. Huang, L. Wu. *A Joint Neural Model for Information Extraction with Global Features*. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020), pp. 7999–8009, 2020.
- [@bilstmcrf] Z. Huang, W. Xu, K. Yu. *Bidirectional LSTM-CRF Models for Sequence Tagging*. arXiv:1508.01991, 2015.
- [@phow2v] A. T. Nguyen, M. H. Dao, D. Q. Nguyen. *A Pilot Study of Text-to-SQL Semantic Parsing for Vietnamese*. Findings of the Association for Computational Linguistics: EMNLP 2020, 2020.
- [@phobert] D. Q. Nguyen, A. T. Nguyen. *PhoBERT: Pre-trained language models for Vietnamese*. Findings of the Association for Computational Linguistics: EMNLP 2020, pp. 1037–1042, 2020.
- [@vncorenlp] T. Vu, D. Q. Nguyen, D. Q. Nguyen, M. Dras, M. Johnson. *VnCoreNLP: A Vietnamese Natural Language Processing Toolkit*. Proceedings of NAACL 2018: Demonstrations, 2018.
- [@xlmr] A. Conneau, K. Khandelwal, N. Goyal, V. Chaudhary, G. Wenzek, F. Guzmán, E. Grave, M. Ott, L. Zettlemoyer, V. Stoyanov. *Unsupervised Cross-lingual Representation Learning at Scale*. Proceedings of ACL 2020, pp. 8440–8451, 2020.
- [@visobert] Q.-N. Nguyen, T. C. Phan, D.-V. Nguyen, K. V. Nguyen. *ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing*. Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023), pp. 5191–5207, 2023.
- [@t5] C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, P. J. Liu. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*. Journal of Machine Learning Research, 21(140):1–67, 2020.
- [@vihatet5] L. T. Nguyen. *ViHateT5: Enhancing Hate Speech Detection in Vietnamese with a Unified Text-to-Text Transformer Model*. Findings of the Association for Computational Linguistics: ACL 2024, 2024.
- [@adamw] I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization*. International Conference on Learning Representations (ICLR), 2019.
