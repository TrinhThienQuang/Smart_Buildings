# Từ học bắt chước đến tối ưu trực tiếp bộ điều khiển HVAC

Báo cáo thực nghiệm của Trịnh Thiện Quang — Smart Buildings Competition — cập nhật 04/12/2026.

## 1. Kết quả chính và phạm vi đóng góp

Nhánh thực nghiệm của Quang đi từ MLP học bắt chước PID, sang MLP hiệu chỉnh Ridge, rồi chuyển sang bộ điều khiển adaptive tối ưu trực tiếp theo reward. Bản adaptive được nhóm nộp đạt Public Score 0,02128 theo ảnh lưu trang Submissions. Mục tiêu ban đầu dưới 0,05 đã đạt. Điểm này thuộc AdaptivePlantPolicy; không phải kết quả của MLP.

Kiểm chứng sau tối ưu cho thấy cấu hình cố định đạt mean loss 0,009731 trên 12 cặp building–weather chưa dùng trong vòng optimizer được lưu, so với 0,015497 của adaptive mặc định: giảm 37,21%, thắng 12/12 cặp. Ablation trên 10 cặp development của buildings 7/8 cho thấy bỏ làm mượt điều khiển làm mean loss tăng 338,23%; bỏ lookahead tăng 6,58%; ghép áp suất sưởi theo effort tăng 34,48%. Đây là bằng chứng thực nghiệm trong phạm vi các panel đã đo, không bảo đảm thứ hạng cuối trên hidden test.

MLP và adaptive do nhánh Quang triển khai; Ridge là đối chứng kế thừa từ công việc của thành viên Nguyên. Báo cáo giữ cả kết quả bất lợi của MLP để giải thích quyết định chuyển hướng.

## 2. Bài toán, dữ liệu và tiêu chí đánh giá

Cuộc thi yêu cầu policy điều khiển HVAC theo observation của mô phỏng. Controller đọc thông tin nhiệt độ vùng, thời tiết, lịch comfort và metadata của building; trả về các hành động hợp lệ cho plant, AHU và zone. Action phụ thuộc cấu trúc building, vì vậy ánh xạ thiết bị được xây từ metadata thay vì gắn cứng một số zone. Thông tin cuộc thi: [Smart Buildings Competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings).

Dataset `smart-buildings-source-56de23f` cung cấp mã nguồn, cấu hình và thời tiết, không phải tập các hàng observation–action để train MLP. Dữ liệu học bắt chước được thu bằng rollout: cho PID chạy trong simulator rồi lưu observation, action và reward. Tập rollout dùng ở nhánh này gồm 20 episode từ buildings 1, 2, 4, 5; mỗi episode 8640 bước. Một bước tương ứng 5 phút, một episode đầy đủ tương ứng 30 ngày.

Metric local được tính cho từng scenario: L_s = |Σ_t r_t / T_s|, sau đó lấy trung bình đều theo scenario. Các reward quan sát được không dương. Trong cấu hình đánh giá đang dùng, loss được phân rã thành 0,6 × regret tiện nghi + 0,2 × chi phí năng lượng + 0,2 × phát thải carbon, với các term đã chuẩn hóa. Không diễn giải các term này thành kWh hoặc kg CO₂. Public Score là kết quả trên tập chấm khác và được báo cáo riêng.

## 3. Thiết kế thí nghiệm và quá trình chuyển hướng

### 3.1. MLP học bắt chước PID

MLP zone-v2 dùng 26 đặc trưng nhân quả, hidden size 96, hai residual block, train 10 epoch bằng AdamW và SmoothL1. Chia train/validation theo thời gian 80/20, purge 288 bước tại ranh giới, stride 2; scaler chỉ fit trên train. Action MAE khoảng 0,001057 cho thấy mô hình bắt chước action tốt, nhưng không đo chất lượng closed-loop.

Phép so sánh factorial giữ nguyên model và thay plant trên 10 cặp buildings 7/8, đủ 8640 bước mỗi episode. Với plant gốc, MLP đạt 0,058385 so với PID 0,059071, chỉ giảm 1,16% và thắng 6/10 cặp. Với plant nâng cấp, MLP đạt 0,066916 so với PID cùng plant 0,071835. Tuy nhiên, đổi plant gốc sang plant nâng cấp khi giữ MLP làm loss tăng 14,61%. Vì vậy không thể quy mọi thay đổi Public Score cho chất lượng train MLP.

Kết quả MLP trên plant gốc nhạy với một scenario: bỏ Singapore_7 trong phân tích độ nhạy làm mean delta của 9 cặp còn lại đổi dấu. Báo cáo chính vẫn giữ đủ 10 cặp. Thí nghiệm này so sánh plant trên cùng model, không cô lập tác động bộ đặc trưng v1 và v2. Cả 40 episode đều không dùng MLP fallback.

### 3.2. MLP hiệu chỉnh quanh Ridge

Thử nghiệm tiếp theo neo đầu ra vào Ridge, dùng MLP residual với hidden size 64, một block, 12 epoch, output khởi tạo bằng 0, penalty 0,1 và correction limit 0,15 trên action chuẩn hóa. So sánh các hệ số trộn α = 0; 0,25; 0,5; 1 trên cùng panel 10 cặp và horizon đầy đủ. Ridge tham chiếu đạt 0,047448. Thêm pump patch đạt 0,047544; α = 0,25 đạt 0,047981; α = 0,5 đạt 0,048641; α = 1 đạt 0,050485. Không biến thể nào vượt gate, vì vậy không nộp các bản này.

Kết luận trong phạm vi thí nghiệm: giảm sai số action so với PID không đủ để cải thiện reward so với Ridge. Teacher PID có giới hạn chất lượng; sai số điều khiển còn tích lũy khi policy tự tạo ra trạng thái tiếp theo. Các kết quả này gợi ý chuyển mục tiêu tối ưu từ bắt chước action sang reward closed-loop; chúng không chứng minh mọi kiến trúc MLP đều kém.

### 3.3. Adaptive tối ưu trực tiếp theo reward

AdaptivePlantPolicy là controller cấu trúc dựa trên cơ chế HVAC, triển khai bằng NumPy. Nó kết hợp sai số vùng trung bình và vùng bất lợi, điều khiển phản hồi, làm mượt command bằng EMA và giới hạn bước nhảy, xử lý riêng áp suất quạt khi sưởi trong khí hậu lạnh, cùng pre-conditioning từ tín hiệu comfort_mode_soon được simulator cung cấp. Lookahead sử dụng tín hiệu trong observation hợp lệ, không đọc trước reward hay thời tiết hidden test.

Evolution Strategies điều chỉnh 26 tham số trong 28 trường cấu hình. Vòng tìm kiếm dùng 8 cặp của buildings 1/2/4/5, seed 42, 8 iteration, population 4, 4 worker; đánh giá nhanh 864 bước và xác nhận ứng viên 2880 bước. Objective tìm kiếm là mean loss + 0,15 × max loss để phạt scenario xấu nhất. Đánh giá báo cáo sau chọn cấu hình luôn dùng 8640 bước. Không dùng horizon tìm kiếm ngắn như kết quả chính.

Panel tối ưu gồm 1/fairbanks_1, 1/phoenix_5, 2/phoenix_6, 2/singapore_1, 4/fairbanks_4, 4/denver_2, 5/atlanta_6 và 5/singapore_4. Notebook 11 thực hiện tối ưu và validation; notebook 12 đóng gói policy để submit. Cấu hình được giữ nguyên cho notebook 13. Mã và thiết kế được lưu ở [commit a6020dc](https://github.com/TrinhThienQuang/Smart_Buildings/tree/a6020dc).

## 4. Kết quả và kiểm chứng sau tối ưu

### 4.1. Public Score và validation development

| Bản nộp | Public Score ↓ |
| --- | ---: |
| PID baseline | 0,07414 |
| MLP v1 | 0,07456 |
| MLP v2 + plant nâng cấp | 0,06927 |
| MLP v2 + plant gốc | 0,07517 |
| Ridge của Nguyên, V5 | 0,05387 |
| Adaptive tối ưu | 0,02128 |

Nguồn: lịch sử thí nghiệm trong repo và ảnh lưu trang Submissions. Hai bản MLP v2 có cùng model; khác phần plant. Bảng này mô tả diễn tiến nộp bài, không phải ablation kiểm soát mọi yếu tố. Điểm Public chỉ hiển thị đến 5 chữ số thập phân.

Trên cùng 10 cặp development buildings 7/8, PID đạt 0,059071; Ridge đạt 0,047448; adaptive mặc định đạt 0,027047; adaptive tối ưu đạt 0,019837. Cấu hình tối ưu giảm 58,19% so với Ridge và thắng 10/10 cặp. Panel này đã được dùng để phân tích và lựa chọn thiết kế qua các vòng trước, nên không gọi là independent final test.

### 4.2. Generalization trên 12 cặp bổ sung

[Audit V1, run 377495477](https://www.kaggle.com/code/soraking2k6/exp-quang-adaptive-audit?scriptVersionId=377495477) chạy 24 episode, tổng 207360 bước, khoảng 7 giờ 9 phút. Panel là 20 cặp buildings 1/2/4/5 trừ 8 cặp optimizer đã dùng. Đây là cặp chưa dùng trong optimizer đã lưu, nhưng vẫn thuộc buildings quen thuộc và không phải hidden test độc lập của toàn bộ quá trình nghiên cứu.

Frozen optimized đạt 0,009730924686; adaptive default đạt 0,015497126251; mức giảm 37,21%. Cấu hình tối ưu thắng cả 12 cặp, với cải thiện theo cặp ít nhất khoảng 25,54%. Mean theo khí hậu đều giảm: Atlanta 0,015992 → 0,008748; Denver 0,011898 → 0,007184; Fairbanks 0,019635 → 0,013963; Phoenix 0,007846 → 0,004335; Singapore 0,023667 → 0,016189.

Lợi ích tổng không đồng nghĩa mọi thành phần đều giảm. Tổng regret tiện nghi chuẩn hóa giảm 66,45%, nhưng energy cost tăng 13,01% và carbon term tăng 16,93% so với adaptive mặc định. Controller ưu tiên cải thiện tiện nghi và nhận đánh đổi tài nguyên dưới trọng số reward hiện tại. Do đó không kết luận đây là phương pháp tiết kiệm năng lượng trên mọi kịch bản.

### 4.3. Ablation cơ chế

[Audit V2, run 377692353](https://www.kaggle.com/code/soraking2k6/exp-quang-adaptive-audit?scriptVersionId=377692353) chạy 40 episode trên panel 10 cặp development, tổng 345600 bước, khoảng 7 giờ 14 phút. Frozen policy tái lập đúng mean validation cũ 0,019837183258. Mỗi biến thể chỉ loại bỏ cơ chế được nêu, giữ các tham số còn lại; không tối ưu lại sau loại bỏ.

| Cấu hình | Mean loss ↓ | Thay đổi so với frozen |
| --- | ---: | ---: |
| Frozen optimized | 0,019837 | — |
| Bỏ lookahead | 0,021143 | +6,58% |
| Bỏ damping | 0,086932 | +338,23% |
| Ghép áp suất sưởi theo effort | 0,026676 | +34,48% |

Frozen thắng 10/10 cặp so với từng biến thể. Bỏ damping gây suy giảm đặc biệt lớn tại building 8/Phoenix_4 và building 8/Singapore_7. Điều này phù hợp với giả thuyết dao động closed-loop, nhưng bảng score riêng chưa phải bằng chứng định lượng về phổ tần dao động. Biến thể no_damping đồng thời bỏ EMA command, giới hạn bước nhảy và EMA áp suất: không thể gán toàn bộ mức tăng cho riêng một thành phần. Các delta có tương tác và không cộng lại thành đóng góp tổng.

## 5. Độ tin cậy, giới hạn và kết luận

Audit sử dụng cùng config SHA-256 và source SHA-256 ở cả hai lần chạy. Policy nguồn trong repo trùng hash bản frozen; config đã được khôi phục từ JSON hiển thị trên Kaggle và khớp hash từng byte. Điều này xác nhận cấu hình kiểm chứng được đóng băng đúng. Public 0,02128 được hỗ trợ bởi ảnh submission; chưa tái kiểm tra độc lập nội dung gói chạy chấm hidden, vì vậy không tuyên bố hash audit chứng minh toàn bộ pipeline nộp bài.

Simulator là xác định đối với policy và scenario cố định trong môi trường đang dùng; chạy lặp cùng seed không tạo thêm mẫu độc lập. Chưa đánh giá độ nhạy với seed của optimizer hoặc các miền building mới. Mười hai cặp generalization giúp giảm lo ngại chỉ cải thiện trên panel tối ưu, nhưng chưa đủ chứng minh tổng quát hóa sang hidden buildings. Không tuning tiếp trên panel này nếu muốn giữ vai trò xác nhận của nó.

Đóng góp thực nghiệm chính là xác định giới hạn của MLP imitation và residual quanh Ridge, sau đó xây controller adaptive với mục tiêu reward phù hợp bài toán. Bằng chứng hiện có ủng hộ giữ nguyên bản Public 0,02128 làm đối chứng. Bước phát triển tiếp theo, nếu còn thời gian, nên tách panel phát triển mới và kiểm tra thay đổi nhỏ trên nhiều khí hậu; chỉ cân nhắc submit khi cải thiện đủ horizon và không làm xấu rõ kịch bản bất lợi. Bộ dữ liệu và hướng dẫn tái lập đi kèm báo cáo giúp đối chiếu mọi con số chính mà không chạy lại optimizer.
