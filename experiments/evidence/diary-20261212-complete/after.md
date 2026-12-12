# **NHẬT KÝ THỰC HIỆN ĐỒ ÁN — TRỊNH THIỆN QUANG**

**Cuộc thi:** NeurIPS 2026 Smart Buildings Competition \| **Nhóm:** INT3405E2\_PNQ \| **Cập nhật: 10/12/2026**

Nhánh công việc: MLP học bắt chước → MLP hiệu chỉnh quanh Ridge → controller adaptive tối ưu trực tiếp theo reward. Nhật ký ghi lại vì sao chọn mỗi hướng, kết quả nào làm thay đổi suy nghĩ và việc cần kiểm chứng tiếp. Điểm càng thấp càng tốt. Ridge là nhánh của Phong; Boosting là nhánh của Nguyên; các kết quả đó chỉ được dùng làm đối chứng ở đây.

**Quy ước về kỳ vọng:** Mục tiêu Public dưới 0.05 và cổng validation giảm ít nhất 5% là các mốc có trong trao đổi/kế hoạch trước. Những khoảng điểm ghi “ước lượng hồi cứu từ thiết kế” chỉ giúp giải thích mức kỳ vọng hợp lý từ thuật toán, không phải dự báo đã ghi trước khi chạy. Không lấy số đo trên một tập làm điểm dự báo chắc chắn cho tập khác.

# **1\. QUÁ TRÌNH THỰC HIỆN VÀ ĐIỀU CHỈNH GIẢ THUYẾT**

## **Mốc 1 (25–27/11): Hiểu bài toán và thiết lập baseline**

**Mục tiêu và suy nghĩ ban đầu:** Trước khi thay controller bằng mô hình học máy, mình cần một bản chạy đúng và một mốc điểm thực tế. HVAC có quán tính nhiệt: hành động hiện tại ảnh hưởng trạng thái và reward nhiều bước sau. Vì vậy đây không đơn thuần là dự đoán độ mở van từ một hàng dữ liệu.

**Thực hiện và kết quả:** Tách nhánh exp/mlp-zone-policy, chạy bộ điều khiển pid\_water qua notebook INT3405E2\_PNQ \- v1. Bản nộp đầu tiên đạt Public 0.07414, làm baseline phải vượt. Trong local, điểm được tính bằng trung bình theo scenario của \|total\_reward / số bước thực tế\|. Một episode đầy đủ có 8640 bước, tương ứng 30 ngày.

**Bài học làm nền:** Smoke vài bước chỉ xác nhận code chạy, không đo hiệu quả đủ chu kỳ ngày/đêm. Không dùng điểm một scenario hoặc số tham chiếu của repo để thay cho mean 10 scenario tự chạy.

## **Mốc 2 (27–28/11): Thu rollout và thiết kế MLP v1**

**Vì sao cần rollout:** Dataset smart-buildings-source-56de23f chứa source simulator, cấu hình và thời tiết. Dữ liệu học của MLP lại là trạng thái → hành động PID. Mình chạy exp-quang-collect-rollouts V1 trên 20 cặp building–weather thuộc buildings 1/2/4/5, mỗi cặp 8640 bước. Một timestep có nhiều zone, nên số hàng học theo zone lớn hơn số bước mô phỏng; con số khoảng 8.51 triệu trong ghi chép nhóm là hàng fit theo zone, không phải 8.51 triệu bước độc lập.

**Giả thuyết và thiết kế:** Dùng Residual MLP với LayerNorm, SiLU và skip connection để học quan hệ phi tuyến giữa cảm biến và hai lệnh damper/reheat ở từng zone. Plant/AHU vẫn do PID điều khiển. Zone-v1 có 18 đặc trưng. Chia train/validation theo thời gian 80/20, có purge gap thay vì chia ngẫu nhiên, vì hai bước liền nhau tương quan mạnh. Xuất trọng số NumPy để inference không phụ thuộc PyTorch.

**Kỳ vọng hợp lý từ thiết kế:** Trước hết cần bắt chước được teacher và chạy ổn định. Vì nhãn vẫn là PID, chưa có cơ sở kỳ vọng chỉ tăng năng lực mạng sẽ tự đưa Public từ 0.07414 xuống dưới 0.05. Ước lượng hồi cứu hợp lý là điểm còn quanh mức teacher; muốn giảm mạnh phải có thay đổi chiến lược, dữ liệu hoặc mục tiêu học.

## **Mốc 3 (29/11): MLP v1 có MAE thấp nhưng không vượt PID**

**Sự cố và cách sửa:** Notebook sinh tự động từng gặp NameError do thiếu khai báo tương thích kiểu ở đầu source; sửa builder để giữ khai báo. Khi GPU chờ lâu, dùng CPU với stride=2, hidden\_dim=64 và 8 epoch để kiểm chứng trước. Đây là điều chỉnh chi phí chạy, không phải bằng chứng kiến trúc nhỏ hơn tốt hơn.

**Kết quả thực tế:** exp-quang-mlp V3 đạt imitation Val MAE khoảng 0.00146; bản submit MLP V1 đạt Public 0.07456, hơi xấu hơn PID 0.07414. Mean 0.09816 ghi trong lần đánh giá sớm chỉ là subset hai scenario, không phải validation đầy đủ 10 cặp.

**Chênh lệch kỳ vọng và cách hiểu:** Mô hình học hành động tốt nhưng chưa đạt mục tiêu cải thiện điểm điều khiển. MAE đo khoảng cách đến hành động PID trên trạng thái đã thu, còn reward đánh giá hệ thống khi chính policy tạo ra trạng thái tiếp theo. Sao chép giới hạn của teacher và sai lệch phân phối khi chạy vòng kín là hai giải thích phù hợp; chưa có thí nghiệm tách riêng để chứng minh mức đóng góp từng nguyên nhân. Không thể lấy MAE nhỏ hơn Ridge rồi kết luận MLP điều khiển tốt hơn Ridge.

**Quyết định:** Không tăng epoch ngay. Kiểm tra xem thông tin đầu vào và tầng Plant có làm mất lợi ích của mô hình hay không.

## **Mốc 4 (30/11): MLP v2 và Plant nâng cấp — cải thiện ban đầu nhưng đánh giá còn hẹp**

**Giả thuyết sửa:** Bổ sung tín hiệu nhân quả về chênh lệch nhiệt độ, diễn biến nhiệt và ngữ cảnh AHU để model hiểu trạng thái rõ hơn. Đồng thời thử sensor band, worst-zone và heating-only pump fix ở Plant, với ý tưởng bám đúng comfort band, tránh bỏ sót phòng lệch nhiều và hạn chế bơm khi không cần sưởi. Đây là giả thuyết cần kiểm chứng, không mặc định các thay đổi đều có lợi.

**Thực hiện:** Zone-v2 dùng 26 đặc trưng, hidden size 96, hai residual block, 10 epoch; train bằng AdamW/SmoothL1. Model exp-quang-mlp V4 đạt Val MAE 0.001057. Trên hai cặp Fairbanks\_7/Phoenix\_4: PID gốc 0.10295 → PID nâng cấp 0.09835 → MLP v2 \+ Plant nâng cấp 0.09477. Submit V2 đạt Public 0.06927, tốt hơn PID khoảng 6.57% nhưng vẫn chưa đạt mục tiêu dưới 0.05.

**Sai trong cách suy luận ban đầu:** Hai scenario thuận lợi chưa đại diện toàn bộ khí hậu; thay đồng thời feature và Plant cũng không cô lập được đóng góp feature. Câu kết luận cũ rằng “cả hai hướng đều chứng minh hiệu quả” là quá sớm. Ước lượng hồi cứu từ một bản vẫn học PID là chỉ kỳ vọng cải thiện vừa phải quanh baseline, không có căn cứ hứa giảm hàng chục phần trăm nhờ MAE giảm.

**Hướng sửa tiếp:** Giữ nguyên trọng số v2, chỉ đổi phần Plant và đánh giá đủ 10 cặp để biết lợi ích nằm ở đâu.

## **Mốc 5 (01/12): Đối chứng đầy đủ làm đảo ngược kết luận về Plant**

**Câu hỏi cần trả lời:** MLP có lợi khi giữ cùng Plant không? Gói Plant nâng cấp có lợi khi giữ cùng model không? Notebook 07 đánh giá bốn tổ hợp PID/MLP × Plant gốc/nâng cấp, 10 cặp buildings 7/8, mỗi episode đủ 8640 bước. Khóa model V4 bằng hash; đủ 40 episode, không MLP fallback.

| Controller | Mean validation 10 cặp |
| ----- | ----- |
| PID gốc | 0.059071292 |
| MLP v2 \+ Plant gốc | 0.058385253 |
| PID \+ Plant nâng cấp | 0.071835012 |
| MLP v2 \+ Plant nâng cấp | 0.066916332 |

**Điều bất ngờ:** Với cùng MLP, Plant nâng cấp xấu hơn Plant gốc 14.61%, ngược chiều tín hiệu từ hai cặp ban đầu. Phân rã reward cho thấy comfort penalty giảm khoảng 16.88%, nhưng energy-cost term tăng 59.75%, carbon term tăng 67.81%; đánh đổi tổng thể không có lợi dưới trọng số cuộc thi. Các term đã chuẩn hóa, không phải kWh hay kg CO₂. Vì gói Plant đổi ba cơ chế cùng lúc, chưa thể quy lỗi cho riêng worst-zone hay pump fix.

**MLP thực sự giúp bao nhiêu:** Với Plant gốc, MLP chỉ giảm mean 1.16%, thắng 6/10. Lợi ích tập trung ở building 8/Singapore\_7; bỏ riêng cặp này thì delta mean chín cặp còn lại thành \+0.000148419, hơi xấu hơn PID. Đây là kiểm tra độ nhạy, không phải lý do loại Singapore khỏi bảng chính.

**Quyết định khi đó:** Vì validation nghiêng về Plant gốc, giữ nguyên trọng số và đóng gói notebook 08 để submit V3. Kỳ vọng theo hướng chọn mô hình là Public phải tốt hơn V2=0.06927; không có phép quy đổi hợp lệ từ validation 0.058385 thành điểm Public dự báo. Tín hiệu thắng 6/10 và nhạy với một cặp vốn đã là cảnh báo lợi thế còn yếu.

## **Mốc 6 (01/12): Public V3 đi ngược validation — sửa cách chọn ứng viên**

**Kết quả:** V3 dùng MLP v2 \+ Plant gốc đạt Public 0.07517; V2 Plant nâng cấp là 0.06927. Điểm tăng khoảng 8.51%, ngược kỳ vọng cải thiện dù mean validation giảm từ 0.066916 xuống 0.058385. Đây không phải do train càng lâu càng kém: lần V3 không train lại, chỉ thay Plant.

**Điều đã giải thích được:** Validation và Public là hai tập scenario khác nhau. Lựa chọn dựa trên mean của 10 cặp, trong khi lợi ích MLP gốc nhỏ và phụ thuộc một cặp; do đó thứ hạng hai Plant không chuyển nguyên vẹn sang tập chấm. Có thể khẳng định lợi thế validation chưa tổng quát sang Public ở lần này.

**Điều chưa biết:** Không có bảng từng scenario của hidden evaluation nên chưa xác định được khí hậu hoặc thành phần reward nào gây đảo chiều Public. Khác phân phối building/weather và tương tác Plant–Zone là giả thuyết cần kiểm chứng; không được trình bày như nguyên nhân đã được chứng minh. Hiệu quả làm mượt của Ridge cũng là giả thuyết, không suy ra chắc chắn chỉ từ điểm leaderboard.

**Thay đổi cách làm:** Giữ bản V2 tốt hơn làm đối chứng, không chọn ứng viên chỉ bằng MAE hoặc mean thắng nhờ một scenario. Đặt trước cổng phát triển: mean giảm ít nhất 5%, thắng ít nhất 7/10, không scenario nào xấu hơn quá 10%, và bỏ bất kỳ một scenario vẫn cải thiện mean. Cổng này là tiêu chí chọn thử nghiệm, không phải bảo đảm Public dưới 0.05.

## **Mốc 7 (01–02/12): Neo MLP vào Ridge — sửa thận trọng vẫn không hiệu quả**

**Lý do thử:** Ridge V5 của Phong đạt Public 0.05387, tốt hơn MLP. Thay vì thay hoàn toàn Ridge, cho MLP nhỏ chỉ dự đoán correction có giới hạn: action \= clip(Ridge(x18) \+ α × 0.15 × MLP(x26), \-1, 1). Output khởi tạo bằng 0 để bắt đầu từ Ridge. Target correction vẫn lấy từ PID, nên đây vẫn là imitation, chưa phải học reward.

**Kỳ vọng và ngưỡng kiểm chứng:** Mong giữ lợi thế Ridge và dùng phi tuyến sửa các trạng thái Ridge xử lý chưa tốt. Với reference validation 0.047448, ngưỡng giảm 5% tương ứng không quá khoảng 0.045076, đồng thời phải vượt các điều kiện theo scenario. Mục tiêu Public vẫn dưới 0.05: từ Ridge 0.05387 cần cải thiện hơn khoảng 7.18%; cải thiện local 5% chưa đủ đảm bảo đạt Public đó.

**Thiết kế:** Notebook 09 train hidden64, một block, 12 epoch, correction limit 0.15 và penalty 0.1. Notebook 10 giữ cùng Plant sensor band \+ worst-zone, không pump fix; so α=0.25/0.5/1.0 và một Ridge+pump-fix riêng. Như vậy không lẫn tác động pump với thay model.

**Kết quả trái kỳ vọng:** Ridge 0.047448; thêm pump fix 0.047544; α=0.25 đạt 0.047981; α=0.5 đạt 0.048641; α=1 đạt 0.050485. Correction càng mạnh thì mean càng xấu. MLP không vượt gate; cả 50 episode đủ horizon và không fallback, nên không có dấu hiệu kết quả này chỉ là model không được gọi.

**Rút kinh nghiệm và quyết định:** Correction đang kéo hành động về PID thay vì trực tiếp về hành động có reward tốt. Xu hướng theo α phù hợp với khả năng làm mất lợi thế của anchor, nhưng chưa chứng minh riêng cơ chế dao động là nguyên nhân. Không submit các bản này, không tiếp tục tăng độ lớn mạng khi target chưa phù hợp. Chuyển sang tối ưu trực tiếp reward để xử lý đúng mục tiêu cuộc thi.

## **Mốc 8 (02/12, ghi nhận Public đến 03/12): Adaptive và tối ưu trực tiếp reward**

**Chuyển hướng tư duy:** Từ các lỗi ở Phoenix/Fairbanks, mình xây controller có cấu trúc vật lý thay vì chỉ hồi quy lại lệnh PID: trộn sai số vùng trung bình với vùng tệ nhất; làm mượt command/áp suất bằng EMA và giới hạn thay đổi; tách áp suất quạt khi sưởi lạnh khỏi độ lớn effort; dùng comfort\_mode\_soon trong observation để tiền điều hòa. Những cơ chế này nhắm vào ổn định vòng kín và điều phối Plant–Zone. Chúng là các giả thuyết thiết kế, cần ablation sau khi có bản tốt.

**Kỳ vọng trước nghiệm thu:** Mục tiêu thực dụng là vượt Ridge ổn định theo gate và đưa Public dưới 0.05, không có dự báo trước đáng tin cậy rằng sẽ đạt 0.02. Ước lượng hồi cứu từ code: đổi trực tiếp mục tiêu tối ưu có cơ sở tạo cải thiện lớn hơn tinh chỉnh imitation, nhưng tối ưu horizon ngắn vẫn có thể thất bại ở chu kỳ dài; không thể suy một khoảng Public hẹp chỉ bằng đọc code.

**Thực hiện:** Notebook 11 dùng Evolution Strategies điều chỉnh 26 tham số trong 28 trường config, seed 42, 8 iteration, population 4, 4 worker. Chỉ tối ưu trên tám cặp buildings 1/2/4/5; fast horizon 864 và confirm2880 bước. Objective \= mean loss \+ 0.15 × max loss, nhằm không chỉ chạy theo mean mà bỏ scenario xấu nhất. Sau chọn ứng viên mới đánh giá đủ 8640 bước trên 10 cặp buildings 7/8. Đây là tìm kiếm tham số controller theo reward, không phải train MLP và không phải policy gradient.

**Kết quả và đối chiếu:** Trên panel 10 cặp: PID 0.059071; Ridge 0.047448; adaptive mặc định 0.027047; adaptive tối ưu 0.019837. Bản tối ưu thắng Ridge 10/10, giảm mean 58.19%. Notebook 12 đóng gói cấu hình đó đạt Public 0.02128, vượt mục tiêu dưới 0.05. Public cao hơn local khoảng0.001443, nhưng đây là hai tập khác nhau nên không gọi là sai số dự báo; chưa có căn cứ gán chênh lệch cho một khí hậu cụ thể.

**Điểm cần hiểu trước khi nhận công:** Cấu trúc adaptive mặc định đã tốt hơn Ridge đáng kể; tìm kiếm tham số cải thiện thêm từ 0.027047 xuống 0.019837. Không gộp toàn bộ lợi ích thành “MLP train tốt hơn” hoặc chỉ công của optimizer. Kết quả lớn hơn mức mục tiêu đặt ra khiến bước tiếp theo là kiểm tra có overfit panel hoặc sai cấu hình hay không, thay vì lập tức tiếp tục dò điểm Public.

## **Mốc 9 (03–04/12): Kiểm chứng bản thắng và tìm cơ chế thực sự có ích**

**Hai nghi ngờ cần kiểm tra:** (1) Cấu hình có chỉ tốt trên các cặp optimizer đã thấy không? (2) Các cơ chế thêm vào thực sự giúp hay chỉ tình cờ đi cùng bộ tham số tốt? Notebook 13 giữ nguyên config/source từ artifact11, không tối ưu lại. Hash khớp giữa các lần, mean frozen trên 10 cặp tái lập đúng0.019837183258.

**Kỳ vọng kiểm chứng:** Nếu bản tối ưu tổng quát trong phạm vi buildings đã biết, nó cần tốt hơn adaptive mặc định trên các cặp chưa dùng trong optimizer, không chỉ nhờ một outlier. Nếu damping/pre-conditioning/tách áp suất hữu ích, loại bỏ cơ chế trong khi giữ các tham số còn lại sẽ làm loss tăng. Đây là dự đoán về chiều thay đổi; trước chạy không có con số đáng tin cho mức tăng338%.

**Generalization, audit V1:** Lấy20 cặp buildings 1/2/4/5 trừ8 cặp optimizer, còn12 cặp. Frozen đạt 0.009730925 so với default0.015497126, tốt hơn12/12 và giảm mean 37.21%. Điều này phù hợp kỳ vọng về chiều cải thiện. Không so0.00973 với0.01984 để nói model tiếp tục “train tốt hơn”: model không đổi, panel khác nhau. Đây cũng chưa phải kiểm chứng trên buildings mới hoặc independent test của toàn bộ nghiên cứu.

**Đánh đổi tìm thấy:** Trên12 cặp, regret tiện nghi chuẩn hóa giảm66.45%, nhưng energy-cost tăng13.01% và carbon tăng16.93%. Controller đạt reward tốt nhờ ưu tiên comfort dưới trọng số hiện tại, không phải đồng thời tiết kiệm mọi loại tài nguyên. Suy luận “điểm giảm nên điện và carbon đều giảm” sẽ sai.

| Ablation V2 — cùng10 cặp | Mean loss | So với frozen |
| ----- | ----- | ----- |
| Frozen optimized | 0.019837183 | Đối chứng |
| Bỏ lookahead | 0.021143365 | \+6.58% |
| Bỏ damping | 0.086932166 | \+338.23% |
| Ghép áp suất sưởi theo effort | 0.026676392 | \+34.48% |

**Diễn giải, không chỉ liệt kê điểm:** Frozen thắng10/10 so với từng biến thể. Bỏ damping gây suy giảm mạnh tại building 8/Phoenix\_4 và Singapore\_7, ủng hộ việc điều khiển quá gắt có hại khi phản hồi qua quán tính nhiệt. Nhưng no\_damping bỏ đồng thời EMA command, slew limit và EMA áp suất, nên chưa biết thành phần nào chiếm bao nhiêu; cần time series/tách ablation mới kết luận được dao động. Tách áp suất sưởi có ích phù hợp giả thuyết tránh quạt kéo thêm không khí lạnh; bảng score riêng chưa chứng minh dòng nhiệt cụ thể. Lookahead có ích nhỏ hơn trong thiết lập này. Không cộng các delta, không kết luận biến thể không thể tốt nếu được tối ưu lại.

**Quyết định sau kiểm chứng:** Giữ bản Public 0.02128 làm champion. Đã có bằng chứng về tính tái lập và lợi ích trên nhiều cặp, nhưng buildings 7/8 đã dùng lựa chọn thiết kế nên gọi là validation development, không phải test cuối độc lập.

# **2\. CÁC SAI LẦM ĐÃ THAY ĐỔI CÁCH LÀM**

**MAE thấp ≠ reward tốt:** Đã thấy ở MLPv1 và residual quanh Ridge. Sửa bằng đánh giá vòng kín đủ horizon; kiểm tra mục tiêu/teacher trước khi tăng dung lượng model.

**Hai scenario ≠ kết luận tổng quát:** Plant nâng cấp có vẻ tốt ở lần đánh giá hẹp nhưng xấu trên mean 10\. Sửa bằng đối chứng cùng model, cùng cặp và xem từng thành phần reward.

**Mean validation tốt ≠ Public chắc chắn tốt:** V3 là ví dụ thất bại trực tiếp. Sửa bằng kiểm tra số cặp thắng, độ nhạy bỏ một cặp và giữ bản Public cũ; không giải thích hidden outcome bằng nguyên nhân chưa đo.

**Nhầm mục tiêu học:** MLP correction vẫn học PID nên không tự sinh được teacher tốt hơn. Chuyển sang reward optimization tạo bước nhảy; nếu quay lại MLP, phải thay đổi dữ liệu/mục tiêu chứ không lặp lại cùng target và mong điểm khác.

# **3\. HƯỚNG TIẾP THEO SAU 04/12 — CHƯA CHẠY**

**Ưu tiên liên quan phần MLP:** Đề xuất dùng adaptive đã kiểm chứng làm teacher mới để thu rollout, thay teacher PID cũ. Giả thuyết là MLP có thể học hành vi có reward tốt hơn thay vì học lại hạn chế cũ. Cần thống nhất với nhóm trước khi thu dữ liệu chung; chưa có rollout adaptive hoặc điểm MLP distillation mới trong nhật ký này.

**Thí nghiệm cần phân biệt rõ:** Nếu MLP chỉ thay damper/reheat, đối chứng phải giữ Plant adaptive và so adaptive-zone gốc với MLP-zone trên cùng Plant. Đây không phải bản sao toàn bộ policy teacher. Nếu học cả controller, phải thiết kế thêm target và đầu vào cho trạng thái nhớ/làm mượt; MLP không có lịch sử có thể không bắt chước được controller có state.

**Kỳ vọng mới, đặt trước lần chạy tương lai:** Mục tiêu đầu tiên là giữ mean 10 không quá5% xấu hơn teacher frozen, tức không quá khoảng0.020829, chứ chưa hứa vượt teacher. Đây là ngưỡng nghiệm thu đề xuất mới, chưa phải kết quả. Public hướng tới giữ quanh0.02128 nếu transfer tốt; chưa đủ cơ sở hứa dưới 0.02. Chỉ cân nhắc thử Public khi validation đạt yêu cầu và không hồi quy lớn theo scenario; không nộp vì imitation MAE đẹp.

**Nếu lệch mạnh phải kiểm tra:** MAE thấp nhưng reward xấu → xem thiếu state, covariate shift khi model tự chạy, độ mượt action và tương tác Plant–Zone. MAE cao ngay trên dữ liệu teacher → kiểm tra feature/target/split/export trước khi tăng model. Validation tốt nhưng Public xấu → giữ champion, xem độ phủ scenario và mức độ chọn mô hình trên validation; không gán lỗi hidden khí hậu khi chưa có bằng chứng. Nếu không còn đủ thời gian, ưu tiên hoàn thiện diễn giải các thí nghiệm đã chạy thay vì mở thêm nhiều hướng.

# **4\. NGUỒN ĐỐI CHIẾU CHÍNH**

MLP factorial10: [run 376331915](https://www.kaggle.com/code/soraking2k6/exp-quang-mlp-validation-10?scriptVersionId=376331915). MLP V3 Public: [run 376448180](https://www.kaggle.com/code/soraking2k6/exp-quang-submit-mlp?scriptVersionId=376448180). Adaptive tối ưu/validation: [run 376954461](https://www.kaggle.com/code/soraking2k6/exp-quang-adaptive-plant-opt?scriptVersionId=376954461). Audit generalization: [run 377495477](https://www.kaggle.com/code/soraking2k6/exp-quang-adaptive-audit?scriptVersionId=377495477); ablation: [run 377692353](https://www.kaggle.com/code/soraking2k6/exp-quang-adaptive-audit?scriptVersionId=377692353).

Mã thí nghiệm 09–10 và cổng chọn ứng viên: commit 18fe57d; adaptive 11–12: dcf63fe; audit13: [a6020dc](https://github.com/TrinhThienQuang/Smart_Buildings/tree/a6020dc). Model MLPv2 SHA-256: d0bad8cba9b48b8b3bda305975d375e1927abeaee8852a4a1196a633371678c6. Config adaptive frozen: a4b5ef33f5b47b46d17a6f600cb80337f65184960e97aeab285d361957607038; policy: 1b243673f716b37349b70fc7e34cb866c4e21f31284236d689ef7eca28644cb7.

# **5\. CẬP NHẬT 04/12/2026 — BẮT ĐẦU MLP HỌC TỪ ADAPTIVE**

## **Mốc 10: Kiểm tra pipeline trước khi thu rollout đầy đủ trên Kaggle**

**Giả thuyết và kỳ vọng:** Các MLP trước học nhãn PID, trong khi adaptive tối ưu reward đã đạt Public 0.02128. Thử đổi teacher sang adaptive để kiểm tra liệu chất lượng hành vi trong dữ liệu có giải quyết được giới hạn của imitation không. Vòng đầu chỉ thay hai lệnh damper/reheat bằng MLP; giữ nguyên Plant adaptive và config đã kiểm chứng. Mục tiêu đủ 30 ngày vẫn là mean student không quá 1.05 lần teacher (khoảng 0.020829 nếu teacher tái lập 0.019837), thêm điều kiện từng scenario không quá 1.10 lần teacher. Đây là gate giữ chất lượng đặt trước lần full, chưa phải mục tiêu thắng teacher hay dự báo Public.

**Code đã chuẩn bị:** Notebook14 thu rollout từ đúng artifact notebook11/run376954461; notebook15 train MLP zone-v2, hidden96, hai residual block, 12 epoch; notebook16 đối chứng adaptive gốc và adaptive Plant \+ MLP Zone trên cùng panel. Train full chỉ nhận đủ 20 cặp buildings1/2/4/5, mỗi cặp8640 bước; từ chối PID cũ, smoke, thiếu cặp hoặc sai hash teacher. Load từng episode để hạn chế RAM; chia thời gian80/20, purge288, stride2, tối đa16 zone/timestep. Không train trên buildings7/8. Panel12 cặp audit cũ sẽ trở thành dữ liệu train của student, không còn dùng làm xác nhận độc lập.

**Test thực tế đã làm ở local:** Thu hai episode train Atlanta\_2 và Fairbanks\_1, mỗi episode288 bước bằng champion cố định. Nối tiếp train hai epoch trên 3296 hàng fit và928 hàng temporal validation rồi chạy hai controller trên Fairbanks\_8/Phoenix\_4, mỗi cặp288 bước. Dữ liệu nhỏ này chỉ kiểm tra luồng thu → train → export → inference, không thay thế lần full20 và validation30 ngày.

**Lỗi phát hiện và cách sửa:** Scaler fit trên đoạn ngắn có feature gần hằng với độ lệch chuẩn nhỏ nhất khoảng2.26×10⁻⁶; khi sang đoạn khác, phép chuẩn hóa khuếch đại đầu vào. SiLU NumPy cũ dùng np.where nhưng vẫn tính exp ở cả hai nhánh, gây cảnh báo overflow dù nhánh kết quả có thể hữu hạn. Đã thêm sàn scale0.1 chỉ cho cấu hình distillation mới và viết sigmoid qua exp(-abs(x)) để tránh overflow. Test kiểm tra giá trị cực trị, parity PyTorch–NumPy và save/load đã qua. Sàn scale là biện pháp ổn định số, chưa chứng minh nó tối ưu cho dataset đầy đủ.

**Kết quả so với kỳ vọng:** Sau sửa không còn cảnh báo overflow; sai số export tối đa2.98×10⁻⁷. Action MAE temporal của smoke giảm từ khoảng1.857253 xuống1.304919 nhưng vẫn rất cao trên miền action\[-1,1\]. Trong mô phỏng288 bước, mean teacher0.007367208, student0.014921777, student thua cả hai cặp; trước sửa student0.016568752. Kỳ vọng pipeline chạy đúng đã đạt; chưa đạt bằng chứng giữ chất lượng teacher. Không gọi các số này là điểm full hoặc Public, không dùng chúng để dự báo model12 epoch từ20 episode sẽ đạt bao nhiêu.

**Diễn giải và quyết định:** Dữ liệu một ngày ở hai cặp và hai epoch chưa bao phủ trạng thái/khí hậu; teacher có trạng thái phản hồi, còn feature MLP chỉ mô tả một phần lịch sử. Đây là các khả năng giải thích cần kiểm tra tiếp, không khẳng định đã tìm được toàn bộ nguyên nhân MAE/reward xấu. Bước tiếp theo là thu đủ20 rollout rồi train theo cấu hình đặt trước; không tiếp tục chọn hyperparameter dựa vào hai smoke này. Giữ champion0.02128, chưa có model distillation đủ chuẩn submit. Nếu full vẫn xấu, kiểm tra thiếu state, phân phối trạng thái khi student tự chạy và tương tác Plant–Zone trước khi tăng mạng.

**Nghiệm thu triển khai và bằng chứng:** 30 test liên quan đã qua (8 test distillation,5 export,17 MLP/anchored/ablation); ba runtime notebook đã khởi tạo được trong tiến trình độc lập mô phỏng cấu trúc Input Kaggle. Test zone-only xác nhận Plant/discrete action giữ nguyên trên cùng observation; test temporal không đọc tương lai; smoke không thể đạt full gate. Chưa chạy notebook mới trên Kaggle. Code: [commit224521d](https://github.com/TrinhThienQuang/Smart_Buildings/commit/224521d), nhánh codex/adaptive-mlp-distillation. Bằng chứng local: experiments/runs/2026-12-04-adaptive-distillation-smoke/local\_smoke\_evidence.json (không phải báo cáo riêng).

## **Mốc 11 (04/12/2026): Thu đủ rollout adaptive trên Kaggle — chuyển sang train MLP**

**Mục đích và kỳ vọng trước chạy:** Smoke ngắn mới xác nhận luồng chạy được, còn student có MAE và reward bất lợi. Cần thu đủ dữ liệu teacher qua nhiều ngày và khí hậu trước khi đánh giá giả thuyết “đổi teacher PID sang adaptive giúp MLP giữ chất lượng điều khiển tốt hơn”. Mục tiêu nghiệm thu của bước này là dữ liệu đủ 20 cặp train, mỗi cặp 8640 bước, đúng champion đã cố định; không kỳ vọng thu rollout tự làm điểm Public giảm.

**Kết quả full đã kiểm tra:** Notebook exp-quang-adaptive-rollouts Version 1, run377884629, hoàn thành thành công trong 6 giờ 4 phút 41 giây (21880.7 giây). Report ghi complete\_train\_20, đủ 20 cặp duy nhất của buildings1/2/4/5, tất cả 8640 bước, tổng172800 bước mô phỏng. Không lẫn buildings7/8 hoặc bản smoke288 bước. Config SHA-256 a4b5ef33…607038 và policy1b243673…644cb7 khớp champion đã kiểm chứng. Bảng report có hash cho rollout.npz, metadata, summary và timeseries của từng episode; Output có adaptive-distill-rollouts-full, manifest, collection report và hai file teacher/best\_config.json, teacher/adaptive\_plant\_policy.py. Đây là kiểm tra report và cấu trúc Output qua giao diện; notebook15 còn kiểm tra lại hash nội dung khi nạp dữ liệu.

**Đối chiếu với kỳ vọng:** Đạt yêu cầu thu dữ liệu đầy đủ, không phát hiện episode thiếu trong report và không có lỗi kết thúc lượt full. Chưa có model mới, imitation MAE full hoặc điểm simulator của student, nên chưa kết luận đổi teacher đã hiệu quả. Runtime khoảng6 giờ là thời gian máy thu dữ liệu, không phải thời gian train hay giờ công cá nhân. Không dùng nó làm bằng chứng tăng chất lượng model.

**Quyết định bước tiếp:** Dùng đúng Output Version1 vừa hoàn tất làm Input duy nhất của notebook15\_train\_adaptive\_zone\_mlp.ipynb. Giữ cấu hình đã đặt trước: zone-v2 26 feature, hidden96,2 residual block,12 epoch,seed42; scaler fit phần train với sàn scale0.1, split80/20 theo thời gian,purge288,stride2,tối đa16 zone/timestep. Không lấy rollout PID cũ hoặc thêm Input model MLP cũ. Trước hết kiểm tra loss/MAE qua epoch và parity PyTorch–NumPy; không sửa kiến trúc theo kết quả hidden/Public.

**Kỳ vọng cho train và cách xử lý nếu lệch:** Chưa có căn cứ đặt một MAE tuyệt đối đủ để bảo đảm reward; kỳ vọng đường học giảm và export đúng là kiểm tra kỹ thuật. Nếu MAE vẫn lớn như smoke, ưu tiên xem dữ liệu/feature/scaler và trạng thái nhớ teacher trước khi tăng epoch. Dù MAE thấp, vẫn phải qua notebook16 trên đủ10 cặp ×8640 bước, giữ nguyên Plant để cô lập ảnh hưởng MLP Zone. Gate giữ chất lượng vẫn là mean student≤1.05×teacher và từng cặp≤1.10×teacher; chưa cam kết Public dưới0.02. Khi20 cặp này dùng train, panel12 cặp audit cũ đã trở thành dữ liệu huấn luyện của student, không còn được gọi là test độc lập.

**Bằng chứng:** [Kaggle rollout full V1 — run377884629](https://www.kaggle.com/code/soraking2k6/exp-quang-adaptive-rollouts?scriptVersionId=377884629); collection manifest SHA-256 fcd96cdaf2b629fbce447673c3b83a3ed342a0d8deda79280a0f789e562ea7f5. Code thí nghiệm hiện được giữ thống nhất trên [feat/mlp](https://github.com/TrinhThienQuang/Smart_Buildings/tree/feat/mlp); commit224521d vẫn là mốc source tương ứng. Giữ submission champion0.02128, chưa submit distillation.

## **Mốc 12 (04/12/2026): MLP học từ adaptive đã train xong — cần kiểm chứng vòng kín**

**Kỳ vọng trước chạy:** Sau smoke còn MAE lớn, giữ cấu hình đã đặt và dùng đủ rollout20 cặp thay vì tăng mạng theo hai scenario ngắn. Kỳ vọng kỹ thuật là loss giảm qua epoch, mô hình xuất NumPy đúng và nạp đủ dữ liệu train. Chưa đặt một MAE tuyệt đối làm bảo đảm reward; mục tiêu điều khiển vẫn là giữ mean không quá5% và từng scenario không quá10% xấu hơn adaptive gốc.

**Thực hiện và kết quả:** Dùng lại notebook exp-quang-mlp, lưu Version5/run378024315, Input rollout adaptive full V1. Train thành công trên GPU trong71.0 giây:1059840 hàng fit,276480 hàng temporal validation từ20 cặp buildings1/2/4/5. Giữ zone-v2,hidden96,2 residual block,12 epoch,seed42,split80/20,purge288,stride2 và sàn scale0.1. Output có adaptive-zone-mlp-v1/zone\_mlp.npz,distillation\_training.json và folder teacher đi kèm; status=trained\_not\_closed\_loop\_validated.

**Đường học và quyết định checkpoint:** Train loss giảm0.047195→0.001897. Val MAE từ0.019643 ở epoch1 xuống thấp nhất0.004275841 ở epoch9; epoch10/11/12 lần lượt0.004585/0.004527/0.004306. Code giữ checkpoint MAE tốt nhất, tức epoch9, không lấy mặc định epoch cuối. Dao động nhẹ các epoch sau chưa chứng minh overfit nghiêm trọng; chưa có lý do tăng epoch chỉ để ép training loss thấp hơn.

**Kiểm tra kỹ thuật:** Sai số PyTorch–NumPy tối đa6.5565×10⁻⁷; kiểm tra save/load đã đi qua trước khi notebook kết thúc. Hash config và source adaptive giữ đúng champion. Model mới SHA-256:14b98c7e6ba03379553bd64e2728070009730ec8f3ee09ef897f2d53a6c13953. So với smoke, dữ liệu/độ dài/epoch đều khác, nên không gán toàn bộ mức giảm MAE cho riêng sàn scaler hoặc chỉ cho việc đổi teacher.

**Diễn giải so với kỳ vọng:** Đạt kỳ vọng học hành động theo dữ liệu đủ hơn và export chính xác. MAE thấp là tín hiệu đủ để chuyển sang kiểm chứng điều khiển, chưa chứng minh student giữ reward0.019837 hoặc Public0.02128. Temporal validation vẫn nằm trên building đã dùng train; khi student tự tạo trạng thái mới, sai số tích lũy và thiếu state của teacher vẫn có thể làm reward xấu, như các lần imitation trước.

**Bước tiếp và cách xử lý nếu lệch:** Dùng lại exp-quang-mlp-validation-10, thay nội dung bằng notebook16. Giữ đúng model V5 này, đối chứng adaptive gốc với cùng adaptive Plant \+ MLP Zone; không đổi thêm alpha/smoothing. Smoke chỉ xác nhận inference, sau đó full10 cặp buildings7/8 ×2 controller ×8640 bước. Kiểm tra teacher tái lập quanh0.019837183258 trước khi diễn giải delta student. Nếu MAE đẹp nhưng reward xấu, xem từng scenario, term comfort/energy/carbon và độ lệch khi chạy vòng kín; không tự tăng epoch hoặc submit để dò Public. Gate giữ chất lượng vẫn mean student≤1.05×teacher và từng cặp≤1.10×teacher. Chưa có kết quả full/student Public mới.

**Bằng chứng:** [exp-quang-mlp V5 — run378024315](https://www.kaggle.com/code/soraking2k6/exp-quang-mlp?scriptVersionId=378024315). Code vẫn trên feat/mlp,commit224521d; không tạo notebook Kaggle mới cho mỗi thử nghiệm và không thay bản submission champion.

## **Mốc 13 (04/12/2026): Smoke validation MLP V5 trên Kaggle — chuyển sang đánh giá đủ30 ngày**

**Mục tiêu và kỳ vọng:** Kiểm tra model V5 xuất NumPy có chạy được cùng Plant adaptive trong simulator hay không trước khi tốn thời gian full. Smoke chỉ gồm hai cặp Fairbanks\_8/Phoenix\_4 của building8, mỗi cặp288 bước và hai controller; không dùng để chốt chất lượng hoặc chọn model.

**Kết quả theo Output draft người thực hiện cung cấp:** status=smoke\_only; adaptive gốc mean0.007367208236, MLP Zone mean0.007229229648, thấp hơn khoảng1.87%, thắng2/2. Fairbanks\_8:0.008416870878→0.008185514699; Phoenix\_4:0.006317545593→0.006272944597. Pipeline hoàn thành không hiện lỗi. retention\_gate=false vì code chỉ cho phép gate đạt khi đủ10 cặp và8640 bước, không phải do hai delta smoke bất lợi.

**Diễn giải và quyết định:** Đạt kỳ vọng kiểm tra inference; tín hiệu hai cặp ngắn thuận lợi hơn smoke local ban đầu nhưng chưa chứng minh cải thiện trên30 ngày hay Public. Không đổi model/hyperparameter theo mức thắng nhỏ này. Giữ model V5, chuyển MODE=full để đối chứng đủ10 cặp ×2 controller ×8640 bước. Nếu kết quả dài đảo chiều, cần kiểm tra giai đoạn chuyển lịch, tích lũy sai số và thành phần reward theo scenario; chưa được gán trước nguyên nhân. Tiếp tục giữ gate mean student≤1.05×teacher và mọi scenario≤1.10×teacher; chưa submit hoặc thay champion0.02128.

## **Mốc 14 (04/12/2026): Validation đủ30 ngày của MLP V5 — giữ được adaptive nhưng lợi thế còn hẹp**

**Kỳ vọng trước chạy:** Sau khi đổi dữ liệu từ PID sang adaptive, mục tiêu đầu tiên là student không làm mất quá5% chất lượng mean của controller gốc và không scenario nào xấu hơn quá10%. Smoke hai cặp thắng2/2 chưa đủ kết luận. Giữ nguyên model V5, toàn bộ config Plant và quy trình đánh giá; không chọn thêm alpha/smoothing trên panel này.

**Kết quả và tính toàn vẹn:** exp-quang-mlp-validation-10 Version3/run378030003 hoàn tất thành công trong10472.0 giây (2 giờ54 phút32 giây). Đã đọc đủ20 dòng per\_scenario.csv:10 cặp buildings7/8 ×2 controller, mỗi episode8640 bước và8640 action calls, tổng172800 bước. Manifest khóa đúng model14b98c7e…13953, configa4b5ef33…607038 và source1b243673…644cb7. Teacher tái lập đúng mean cũ0.019837183258; student đạt0.019582425336, thấp hơn1.2842%, thắng5/10; retention\_gate=true. Đạt mục tiêu giữ chất lượng đặt trước, chưa phải bằng chứng ưu thế đồng đều hoặc điểm Public mới.

**Kết quả khác hình dung ban đầu ở đâu:** Tín hiệu smoke thuận lợi vẫn còn ở Fairbanks\_8 và Phoenix\_4, nhưng mở ra10 cặp chỉ thắng một nửa, không phải tất cả khí hậu. Fairbanks\_8 giảm0.056389522→0.053928198 (4.36%) và chiếm khoảng96.61% tổng mức cải thiện. Bỏ riêng cặp này để kiểm tra độ nhạy thì mean delta9 cặp còn lại chỉ−0.000009584; lợi thế còn rất nhỏ. Đây là phân tích độ nhạy, không loại Fairbanks khỏi metric chính. Trường hợp xấu nhất là Singapore\_7 tăng1.318%, vẫn trong giới hạn10% đã đặt.

**Giải thích dựa trên dữ liệu:** Tổng regret tiện nghi chuẩn hóa giảm2.51%, carbon term giảm1.09%, nhưng energy-cost term tăng0.162%; reward tốt hơn không đồng nghĩa mọi tài nguyên đều giảm. Ở riêng Fairbanks\_8, cả ba term đều giảm so với teacher, phù hợp với việc phần lớn lợi ích đến từ cặp lạnh này. Chưa đo phổ dao động hoặc tách riêng độ mượt, vì vậy không khẳng định MLP đã sửa dao động theo một cơ chế cụ thể. MAE0.004276 và reward gần teacher cho thấy hướng học từ controller tốt hơn đã giữ được chất lượng trong thiết lập này, nhưng không tách riêng được tác động đổi teacher khỏi mọi thay đổi huấn luyện so với MLP PID cũ.

**Quyết định:** Không tăng epoch hoặc dò thêm hyperparameter trên10 cặp để đẩy mean xuống. Chuẩn bị đúng một bản nộp đối chứng MLP V5 \+ Plant adaptive cố định, dùng lại notebook exp-quang-submit-mlp; giữ nguyên submission adaptive0.02128. Mục tiêu kiểm chứng Public là xem bản hybrid có giữ chất lượng gần champion không, chưa có cơ sở hứa dưới0.02 hoặc chuyển mức giảm1.28% local thành mức giảm Public tương ứng. Nếu Public xấu hơn, giữ champion và ghi nhận không chuyển được lợi thế; không tự gán nguyên nhân cho khí hậu hidden khi chưa có dữ liệu.

**Đóng gói và test:** Đã tạo notebook17\_submit\_adaptive\_zone\_mlp.ipynb, khóa hash model/config/source, từ chối artifact sai/thiếu/nhiều phiên bản và không fallback âm thầm. Năm test local đã qua, gồm parity action giữa wrapper standalone với wrapper validation và adapter gateway trên fixture, reset lịch sử, kiểm tra hash và từ chối dữ liệu bị sửa. Test fixture xác nhận logic đóng gói, không thay thế việc chạy gateway thật với model V5 trên Kaggle. Chưa chạy hoặc submit notebook17 trong lần kiểm tra này.

**Bằng chứng:** [Validation V3/run378030003](https://www.kaggle.com/code/soraking2k6/exp-quang-mlp-validation-10?scriptVersionId=378030003); model từ exp-quang-mlp V5/run378024315. CSV/report đọc từ bảng hiển thị và tính lại mean; bằng chứng local ở experiments/runs/2026-12-04-adaptive-mlp-validation-v5/evidence.json. Code đóng gói: [commit9a7cab2 trên feat/mlp](https://github.com/TrinhThienQuang/Smart_Buildings/commit/9a7cab2).

## **Mốc 15 (ghi nhận 05/12/2026): Public của MLP V5 — giữ được adaptive nhưng mức cải thiện rất nhỏ**

**Kỳ vọng và kết quả:** Sau validation10 đạt mean 0.019582425 so với teacher 0.019837183, bản nộp MLP V5 \+ Plant adaptive cố định được ghi nhận Public **0.02122** trong ảnh exp-quang-submit-mlp Version4 do người thực hiện cung cấp. So với adaptive 0.02128, điểm giảm 0.00006, tương đương khoảng **0.282%**. Lợi thế 1.284% ở validation không chuyển nguyên vẹn sang Public; hai tập scenario khác nhau nên không xem đây là sai số dự báo hoặc quy lỗi cho khí hậu hidden.

**Quyết định và mục tiêu mới:** Giữ bản Public 0.02122 làm mốc hiện tại. Không tăng epoch chỉ vì score còn cao: model đã học sát teacher, còn mục tiêu train vẫn là bắt chước hành động. Người thực hiện đã xác nhận muốn đạt khoảng **0.01**, cần giảm gần **52.9%** từ 0.02122; đây là mục tiêu nghiên cứu, chưa có bằng chứng bảo đảm đạt được.

## **Mốc 16 (05/12/2026): Tối ưu quạt và dự báo nhiệt độ — hoàn tất vòng sàng lọc đủ30 ngày nhưng chưa có ứng viên nộp**

**Giả thuyết và thực hiện:** Notebook18 thử giảm áp suất quạt đồng thời mở damper tương ứng để giữ lưu lượng từng zone; thêm hai biến thể ngoại suy ngắn từ xu hướng nhiệt độ, lead1 và lead2 \+ comfort margin0.3K. Giữ champion và config a4b5ef33…607038 làm đối chứng. exp\_quang\_optimize Version1/run378309374 chạy MODE=full,4 worker,seed42; hoàn tất **20 episode \= 5 train pairs ×4 controller ×8640 bước**, runtime **2 giờ09 phút28 giây** (7768 giây). Năm cặp thuộc buildings1/2/4/5; các số dưới đây là mean train5, không phải validation10 hoặc Public.

| Controller | Mean5 train | Thay đổi score vs champion | Kết quả |
| ----- | ----- | ----- | ----- |
| Champion | 0.030440097 | Đối chứng | — |
| Pressure reset | 0.029934130 | Giảm1.66% | Thắng4/5,1 hòa; chưa đạt gate5% |
| Lead1 | 0.044767912 | Tăng47.07% | Thua5/5 |
| Lead2 \+ margin0.3K | 0.042045537 | Tăng38.13% | Thua5/5 |

**Điều khác kỳ vọng và phân rã loss:** Pressure reset gần như giữ nguyên comfort mean (0.011290290 → 0.011289094), energy giảm0.009752451 → 0.009344234, carbon giảm0.009397356 → 0.009300802: tiết kiệm có thật trên panel này nhưng nhỏ. Fairbanks1 giữ nguyên0.082338513 và chiếm khoảng54.1% mean loss của panel, nên giảm riêng quạt chưa giải quyết nút thắt lớn nhất. Hai biến thể lead đều làm comfort,energy,carbon xấu hơn; comfort mean lần lượt0.020716122 và0.019380548 so với champion0.011290290. Chưa có trajectory nhiệt độ/action đủ để khẳng định nguyên nhân cụ thể là dao động hoặc quá điều chỉnh.

**Tính toàn vẹn và quyết định:** Đã tải toàn bộ Output, kiểm tra đủ20 receipt/SHA, đối chiếu source3 module và tái tính report từ từng episode; tổng comfort/energy/carbon khớp score. Không candidate nào đạt gate mean giảm≥5%, nên **validation10 không chạy, không xuất efficiency\_submission.json và chưa dùng notebook19**. Đây là thí nghiệm hoàn tất với kết quả âm cho lead, không phải lỗi runtime. Không hạ gate để hợp thức hóa mức cải thiện1.66%. Giữ Public0.02122; mục tiêu0.01 chưa đạt.

**Hướng sửa tiếp — đang chuẩn bị, chưa có kết quả:** Loại hai biến thể lead. Chuyển sang tìm kiếm trực tiếp tham số Plant theo reward trên episode đủ30 ngày, có ngân sách và lưu cache để hạn chế chạy lại; chọn trên train trước, rồi mới xác nhận candidate cố định trên panel10 cặp. Giữ pressure reset không lead làm một đối chứng; không dùng MAE imitation để suy điểm và không hứa Public0.01 trước khi chấm.

**Bằng chứng:** [Kaggle exp\_quang\_optimize V1/run378309374](https://www.kaggle.com/code/soraking2k6/exp-quang-optimize?scriptVersionId=378309374). Output gốc lưu local tại artifacts/kaggle/exp-quang-optimize-378309374/; bản gọn report.json,per\_scenario.csv,provenance.json tại experiments/evidence/efficiency-378309374/. Archive SHA-256: afa0f801a2549255b00750ae7cd2bbb1fe57c7734cc2c34a712044d00d1a8544. Thời gian2h09m28s là thời gian máy chạy, không phải giờ công cá nhân.

## **Mốc 17 (05/12/2026): Chuẩn bị vòng tìm tham số trực tiếp reward đủ30 ngày — chưa có kết quả full mới**

**Giả thuyết sửa sau Mốc16:** Không tiếp tục ngoại suy nhiệt độ vì cả hai biến thể lead đã thua5/5. Pressure reset có lợi nhỏ và giữ comfort gần như nguyên vẹn, nên dùng làm đối chứng và cố định lead=0 trong ứng viên mới. Bộ tham số adaptive cũ từng được chọn ở horizon864/2880 bước, có thể chưa tối ưu cho toàn bộ30 ngày; vòng này kiểm tra trực tiếp trên horizon8640, không tăng epoch MLP và không giả định thêm độ phức tạp sẽ tự đưa Public về0.01.

**Thiết kế đã hiện thực:** Notebook20\_search\_full\_reward.ipynb thử8 cấu hình mới bằng Latin hypercube, seed tìm kiếm20261205; seed simulator vẫn42. Sáu biến được tìm là comfort\_margin\_k\[0.15,1.0\],preheat\_blend\[0.4,1.0\],kp\_cool\[0.1,0.45\],ki\[0.002,0.04\],reheat\_full\_k\[1.3,3.0\],water\_effort\_weight\[0.5,1.2\]. Các tham số còn lại giữ champion. Mọi trial đều có pressure reset và lead\_steps=0.

**Cách chọn và giới hạn ngân sách:** Đầu tiên đo8 trial mới trên hai train pairs building1/Fairbanks1 và building1/Phoenix5, mỗi episode8640 bước. Xếp hạng theo mean+0.15×max để đưa3 ứng viên tốt nhất sang đủ5 train pairs; champion và pressure reset vẫn có trong bảng cuối. Chỉ chọn candidate theo mean5 và gate mean giảm≥5%,thắng≥70%,mọi pair không thua\>10%,mọi leave-one-out mean đều cải thiện. Sau đó cố định config mới đánh giá10 pairs buildings7/8; đây vẫn là development validation đã từng được xem, không phải test độc lập. Không chọn lại tham số theo kết quả panel10.

**Tái dùng bằng chứng, không trộn kết quả:** Notebook20 nhận Competition \+ toàn bộ Output notebook18 Version1/run378309374. Kiểm tra20 receipt và source trước khi nạp; chỉ tái dùng10 episode champion/pressure khi126 file simulator/scenario,source policy/evaluator,Python,packages,seed và horizon khớp. Cache có khóa theo config,scenario,seed,horizon và môi trường. Khác điều kiện thì tính lại baseline; không dùng smoke làm kết quả full. Nếu cache khớp, tối đa25 episode train mới và thêm20 validation nếu có ứng viên đạt gate; nếu không khớp có thể thêm10 baseline. Dự trù vài giờ, không cam kết runtime.

**Nghiệm thu triển khai:** Đã qua **62 kiểm thử** của repo, gồm kiểm tra lấy mẫu, lựa chọn chỉ dùng train, từ chối receipt bị sửa, tách cache theo tham số/seed/horizon/môi trường, tái dùng đúng baseline và resume không chạy lại episode đã có. Đã chạy entry script đóng gói theo multiprocessing spawn bằng simulator thật ở local:4 episode ×288 bước; smoke không chọn candidate và không tạo bundle. Đây là kiểm chứng pipeline, chưa đo chất lượng30 ngày của trial mới. Chưa chạy notebook20 full trên Kaggle và chưa có Public mới.

**Bàn giao và quyết định tiếp:** Import notebook20, gắn hai Input Competition \+ Output18 nêu trên; CPU/None,Internet Off,4 worker. Chạy MODE=smoke; sau khi thành công mở session mới,đổi MODE=full,N\_TRIALS=8,Save Version → Save & Run All. Đọc reward-search-full/search\_report.json và validation/report.json nếu có. Chỉ khi xuất efficiency\_submission.json mới dùng lại notebook19 với Output20 để nộp. Nếu không đạt gate thì giữ Public0.02122, ghi nhận kết quả và không hạ ngưỡng để tạo bản thắng. Mục tiêu khoảng0.01 vẫn chưa được chứng minh.

**Mốc source để đối chiếu:** Notebook20 SHA-256:09910f698b7f14c9641f86af536193f7624c68e5e805e9bf3b0082edabd9a838. Module full\_reward\_search.py SHA-256:95dd3b42604a9394f14464458ca923b00224039176e8e7d13a57079b3616e315. Code đang ở workspace, chưa gán commit mới. Builder:scripts/build\_full\_reward\_notebook.py; test:tests/test\_full\_reward\_search.py.

## **Mốc 18 (05/12/2026): Tìm tham số theo reward đủ30 ngày đã hoàn tất — chưa vượt được pressure reset**

**Kỳ vọng trước chạy:** Sau khi loại temperature lead, thử thay sáu tham số Plant theo reward thật thay vì tăng epoch MLP. Giữ pressure reset và lead=0 trong các trial; mỗi episode full8640 bước. Kỳ vọng là tìm được cấu hình cải thiện đủ rộng để vượt gate5% trước khi dùng development10, chưa có cơ sở bảo đảm Public0.01.

**Thực hiện và phạm vi kết quả:** [exp-quang-reward-search Version1/run378359282](https://www.kaggle.com/code/soraking2k6/exp-quang-reward-search/output?scriptVersionId=378359282) hoàn tất với status=complete\_full\_episodes. Runtime theo ảnh giao diện người thực hiện cung cấp là **1 giờ48 phút55 giây** (6535 giây). Report ghi8 trial mới,22 episode mô phỏng mới,18 lần truy cập cache và evidence\_reused=true. Theo thiết kế,10 episode champion/pressure từ notebook18 được tái dùng;18 cache\_hits là số lần đọc, không phải18 episode cũ khác nhau. Tám trial được sàng lọc trên hai train pairs đủ30 ngày; ba ứng viên được promote là pressure\_reset,trial\_03,trial\_05. Bảng cuối gồm hai đối chứng và hai trial mới trên đủ5 train pairs. Không gọi cả8 trial là đã đo đủ5 cặp.

| Controller | Mean5 train | Thay đổi score vs champion | Thắng/gate |
| ----- | ----- | ----- | ----- |
| Champion | 0.030440097 | Đối chứng | — |
| Pressure reset | 0.029934130 | Giảm1.66% | 4/5,1 hòa; gate=false |
| Trial03 | 0.030220214 | Giảm0.72% | 3/5; gate=false |
| Trial05 | 0.034087056 | Tăng11.98% | 2/5; gate=false |

**Chênh lệch so với kỳ vọng:** Cả hai trial mới được đo đủ5 cặp đều không vượt pressure reset. Trial03 còn xấu hơn pressure reset khoảng0.956%; so với champion chỉ giảm0.722%, chưa đạt5% và chỉ thắng3/5. Worst relative regression của trial03 là3.25%, nhưng worst leave-one-out mean delta=+0.000111482: bỏ một cặp thuận lợi thì mean các cặp còn lại xấu hơn đối chứng. Do đó lợi thế mean chưa bền. Trial05 tăng mean11.98%, worst regression43.57%, nên không đạt điều kiện theo từng scenario.

**Quyết định thực tế:** search\_report.json ghi selected=null, mọi passes\_gate=false. Output không có candidate được chọn,validation10 hay efficiency\_submission.json; **chưa chạy notebook19 và chưa có submission/Public mới**. Giữ bản MLP+adaptive Public0.02122 hiện tại. Vòng tìm kiếm đã chạy đúng nhưng chưa tạo thêm cải thiện so với cấu hình pressure reset1.66% của vòng trước; mục tiêu khoảng0.01 vẫn chưa đạt.

**Giới hạn và bài học:** Đây là tìm kiếm8 điểm trong sáu chiều với sàng lọc theo scenario, không phải chứng minh đã tìm tối ưu toàn cục hoặc bài toán không thể xuống0.01. Hai trial được xác nhận chưa đạt gate cũng không cho phép suy score Public của chúng. Các mean trong bảng thuộc train5, không so trực tiếp với Public0.02122. Cần phân tích trajectory nhiệt độ,hành động và các term reward theo thời gian trước khi tăng ngân sách tìm kiếm hoặc đổi cấu trúc controller; chưa khẳng định một cơ chế vật lý cụ thể gây thất bại từ báo cáo tổng hợp.

**Bằng chứng đã kiểm tra:** Đã đọc trực tiếp và mở đủ các nhánh comparisons của search\_report.json trên Kaggle; tính lại mức giảm/tăng từ mean\_score và đối chiếu selected,gate,promoted,new\_episodes,cache\_hits. Lần kiểm tra này chưa tải được Output qua giao diện, nên chưa đối chiếu độc lập từng receipt/SHA của run378359282. Bản số liệu chép từ JSON preview và provenance được lưu local tại experiments/evidence/reward-search-378359282/; không gán chúng thành kết quả audit receipt đầy đủ. Thời gian1h48m55s là thời gian máy chạy, không phải giờ công cá nhân.

## **Mốc 19 (05/12/2026): Nhận dạng tải nhiệt và tính ngược lưu lượng — đã cải thiện trên sàng lọc7 ngày, đang đo đủ30 ngày**

**Đổi hướng sau Mốc18:** Hai vòng dò tham số chưa tạo được bước tiến cần thiết. Đã ghi trajectory nhiệt độ,action,lưu lượng và reward từng bước trên train để tìm nguyên nhân điều khiển. Đối chứng local đủ8640 bước tái lập đúng Fairbanks1=0.08233851297645406 và Phoenix5=0.03758988649998684. Public hiện tại vẫn0.02122; mục tiêu khoảng0.01 chưa được xác nhận.

**Phát hiện có đo đạc:** Sensor VAV báo nhiệt độ đầu interval trước, trễ một bước5 phút; obs\[n+2\] khớp trường nhiệt sau action\[n\] trong sai số float32 khoảng1.53e-5K. AHU chỉ làm lạnh; sưởi đến từ coil reheat và bị giới hạn bởi nước nóng. Khi vượt lưu lượng tại đỉnh công suất coil, tăng thêm khí ngoài trời lạnh có thể làm giảm nhiệt sưởi ròng. Đây là lý do cần tính tác động của action và giới hạn thiết bị, thay vì tiếp tục ngoại suy T+lead×dT.

**Controller mới đã hiện thực:** ThermalLoadPolicy cập nhật mô hình sai phân theo từng zone bằng RLS online: delta\_T\[t\]=a×delta\_T\[t-1\]+b×(Q\[t\]-Q\[t-1\])/1000+c. Q là nhiệt HVAC ròng, gồm coil và đối lưu khí cấp. Ghép đúng action hai lần gọi trước với sensor, ước lượng nhiệt độ hiện tại rồi tính ngược lưu lượng,áp suất,nhiệt độ cấp và van reheat. Inference chỉ dùng metadata,observation và lịch sử đã xảy ra; không đọc trạng thái simulator,building/weather ID hay thời tiết tương lai. Mô hình fit trên trajectory train có RMSE một bước khoảng0.03–0.07K; đây chưa phải bằng chứng khái quát hoặc score Public.

**Sàng lọc7 ngày,seed42,2016 bước mỗi episode — không phải kết quả30 ngày:**

| Train pair | Champion | Load v2 | Thay đổi |
| ----- | ----- | ----- | ----- |
| building1/Phoenix5 | 0.034749353 | 0.015294952 | Giảm khoảng56.0% |
| building1/Fairbanks1 | 0.088458243 | 0.060267116 | Giảm khoảng31.9% |

**Các giả thuyết đã loại:** Load v1 chưa chặn lưu lượng tại giới hạn coil, đạt Fairbanks1=0.493356928 trên7 ngày, nên bị loại. Load v2 thêm giới hạn đó. Load v3 thử tích nhiệt trong deadband rồi tắt AHU,kèm nước nóng hơn khi nạp; đạt0.067206929,thua v2 khoảng11.5%,nên không đưa vào candidate đang xác nhận. Không chọn lại tham số theo development10.

**Đối chứng tiếp đang chạy:** Đóng băng v2,đo đủ8640 bước trên5 train pairs trước; chỉ khi qua train gate mới chạy20 episode cặp champion/candidate trên10 pairs buildings7/8. Panel này đã được xem trước đây, vẫn là development validation. Môi trường Kaggle18 là Python3.13.18,NumPy2.1.3,Numba0.61.2; local là3.12.14,2.0.2,0.60.0. Do đó không nhập baseline Kaggle vào kết quả local; đo lại các baseline còn thiếu. Các trajectory khởi chạy trước khi dọn source được replay kiểm tra từng action bằng source cuối trước khi nhận kết quả.

**Kiểm chứng triển khai và trạng thái:** Đã kiểm tra căn chỉnh delay trên hệ ARX tổng hợp độc lập,reset trạng thái,action hữu hạn và giới hạn lưu lượng/discharge. Test chỉ xác nhận logic,không chứng minh score. Mã ở smart\_buildings/learning/thermal\_load\_policy.py;scripts/profile\_controller.py và scripts/validate\_thermal\_controller.py. Chưa có Public mới,chưa thay submission và chưa yêu cầu chạy thêm một grid trên Kaggle. Sẽ ghi kết quả30 ngày riêng khi đủ dữ liệu.

**Nguồn tham khảo:** [Mostafavi et al.,2022](https://arxiv.org/abs/2211.10097) và [Zeng & Barooah,2021](https://arxiv.org/abs/2102.03856) về nhận dạng động lực/tải online và điều khiển dự báo. Phương trình,delay và giới hạn coil trong lần sửa này được suy ra và đo riêng trên simulator cuộc thi; không tuyên bố triển khai nguyên thuật toán của hai bài báo.

## **Mốc 20 (05/12/2026): Controller nhận dạng tải nhiệt vượt đối chứng train5 đủ30 ngày — bắt đầu xác nhận trên10 kịch bản**

**Kết quả chính:** Sau khi sửa căn chỉnh sensor và giới hạn công suất coil ở Mốc19, đã hoàn tất10 episode local:5 train pairs ×2 controller ×8640 bước,seed42. Load v2 đạt mean **0.017762564**,so với champion **0.030440097**,giảm **41.6475%** và thắng **5/5**. Đây là mean train5; không đổi tên thành điểm Public hoặc kết quả development10.

| Train pair | Champion local | Load v2 |
| ----- | ----- | ----- |
| building1/Fairbanks1 | 0.082338513 | 0.054367981 |
| building1/Phoenix5 | 0.037589886 | 0.016593710 |
| building2/Singapore1 | 0.010138710 | 0.005901529 |
| building4/Denver2 | 0.011089459 | 0.007092607 |
| building5/Atlanta6 | 0.011043917 | 0.004856993 |
| **Mean5** | **0.030440097** | **0.017762564** |

**Phân rã cải thiện:** Comfort loss mean giảm0.011290 →0.001106,khoảng90.2%; energy0.009752 →0.007655,khoảng21.5%; carbon0.009397 →0.009002,khoảng4.2%. Đây là các đóng góp loss đã nhân trọng số,không phải kWh hay kgCO2. Ở Fairbanks1,comfort giảm mạnh trong khi energy/carbon tổng gần như giữ nguyên; ở Phoenix5,cả comfort và energy đều tốt hơn. Không cộng các tỷ lệ phần trăm này thành một mức cải thiện tổng.

**Gate và tính lặp lại:** Cả5 cặp đều cải thiện;cặp ít cải thiện nhất vẫn giảm33.9702%. Worst leave-one-out mean delta=-0.008854283. Train gate đạt mà không hạ ngưỡng. Năm baseline local tái lập đúng các score Kaggle18,nhưng kết quả Kaggle không được nhập thay cho episode local. Score và các term được tái tính từ response thực đã dùng trong env.step. Source/config của candidate đã được đóng băng; các profile khởi chạy trước khi dọn source được kiểm tra lại từng action bằng source cuối. Hai profile baseline đầu có một số trường snapshot môi trường chưa đầy đủ và được đánh dấu legacy trong receipt; không coi chúng là snapshot đầy đủ như các episode mới.

**Kiểm chứng bản nộp:** 66 unittest đã qua. Kiểm tra adapter bằng các lớp Policy/PolicyAgent chính thức của Kaggle với transport stub xác nhận shape/dtype/bounds,khớp action standalone/reference,giữ trạng thái qua turn và reset khi đổi scenario. Đây chưa phải test RPC/container end-to-end. Đã replay một tháng Phoenix bằng NumPy2.1.3 trong target cách ly:8640 action khớp bitwise với bản2.0.2,không có action rời rạc hoặc liên tục thay đổi. Replay quan sát ghi sẵn không thay cho rollout Kaggle mới.

**Xác nhận development đang chạy:** Đã ghi selected.json chỉ từ train5 rồi bắt đầu đối chứng20 episode trên10 pairs buildings7/8. Để tránh CPU trống lúc chờ train cuối,các episode *chỉ champion* của development được tính trước; chương trình không đọc score của chúng trước lựa chọn. Candidate development chỉ chạy sau train gate. Giữ tối đa4 worker mô phỏng. Panel10 đã được dùng trong nghiên cứu trước,nên tiếp tục gọi là development,không phải test độc lập mới. Không đổi tham số theo các kết quả này.

**Bằng chứng và trạng thái bàn giao:** Report train và provenance ở experiments/evidence/thermal-controller/train\_report.json,train\_provenance.json; dữ liệu gốc và receipt ở artifacts/thermal-paired-v1/. Biểu đồ train30.png thể hiện từng cặp và các term mean. scripts/build\_thermal\_submission.py chỉ xuất notebook21\_submit\_thermal\_load.ipynb sau khi đủ20 episode development và gate cuối đạt. Bản nộp dự kiến tự chứa controller NumPy,chỉ cần Input Competition,không phải train lại MLP hoặc gắn Output20. **Chưa có Public mới; mục tiêu Public khoảng0.01 vẫn chờ xác nhận.**

### **Kết quả xác nhận development10 và bản nộp21**

**Đã hoàn tất:** 20 episode local trên10 cặp buildings7/8, mỗi episode8640 bước (30 ngày), seed42. Mean **0.019837183 →0.009628108**, giảm **51.4643%**, thắng **10/10**. Cặp ít cải thiện nhất vẫn giảm35.0877%; worst leave-one-out mean delta=-0.008338551. Gate cuối đạt theo ngưỡng đã đặt trước, không chọn lại tham số bằng development.

| Development pair | Champion local | Load v2 |
| ----- | ----- | ----- |
| building7/Atlanta8 | 0.013931363 | 0.008896052 |
| building7/Denver5 | 0.012256133 | 0.004817902 |
| building7/Fairbanks7 | 0.017586627 | 0.010632408 |
| building7/Phoenix3 | 0.016573822 | 0.006604688 |
| building7/Singapore6 | 0.016392409 | 0.007113458 |
| building8/Atlanta1 | 0.009364975 | 0.006079019 |
| building8/Denver6 | 0.006905807 | 0.003611470 |
| building8/Fairbanks8 | 0.056389522 | 0.029345727 |
| building8/Phoenix4 | 0.033157295 | 0.012392810 |
| building8/Singapore7 | 0.015813880 | 0.006787542 |
| **Mean10** | **0.019837183** | **0.009628108** |

**Cải thiện đến từ đâu:** Comfort loss mean đã nhân trọng số giảm0.008355861 →0.000409474 (95.10%); energy0.006409469 →0.004772447 (25.54%); carbon0.005071854 →0.004446186 (12.34%). Cả ba term mean đều giảm. Không suy rằng mọi term riêng lẻ đều giảm ở từng scenario: carbon có tăng nhẹ ở một số cặp. Fairbanks8 vẫn có score cao nhất0.029345727.

**Khôi phục lượt chạy:** Máy khởi động lại khi còn4 episode dở và1 episode chưa bắt đầu. Đã lưu riêng các trajectory dở, không tính vào bảng; chạy lại đúng5 episode thiếu với cùng seed/source/config, giữ kết quả hoàn tất. Đã kiểm tra20 receipt, raw reward/action, hash và cùng môi trường development. Candidate và source vẫn cố định như lúc chọn theo train.

**Đóng gói bản nộp:** Đã tạo `notebooks/21_submit_thermal_load.ipynb`, tự chứa controller và cấu hình. FastThermalLoadPolicy vector hóa khâu phân bổ, khớp chính xác mọi action trên15 trajectory candidate đủ8640 bước (5 train \+10 development); không thay chính sách hoặc điều chỉnh tham số sau khi xem development. Benchmark288 calls trước đó nhanh hơn khoảng1.55x, không bảo đảm toàn bộ lượt chấm nhanh hơn1.55x. 66 unittest qua; adapter trên chính mã notebook qua kiểm tra bằng PolicyAgent chính thức với transport stub, gồm shape/dtype/bounds, giữ trạng thái và reset scenario. Chưa gọi đây là kiểm tra RPC/container end-to-end.

**Thao tác tiếp theo trên Kaggle:** Tạo New Notebook → File → Import Notebook21; chỉ gắn Smart Buildings Competition, Accelerator None (CPU), Internet Off. Không cần Output18/20, rollout hoặc model MLP, không train offline lại. Chọn Save Version → Save & Run All; khi phiên bản thành công chọn Submit to Competition. Run All kiểm tra scenario mẫu, điểm Public chỉ có sau khi submit và chấm.

**Bằng chứng:** `experiments/evidence/thermal-controller/development_report.json`, `development_paired.csv`, `development_provenance.json`, `development30.png` và `submission_evidence.json`; dữ liệu gốc/receipt trong `artifacts/thermal-paired-v1/`.

**Giới hạn kết luận:** Đã đạt mean development local khoảng0.01. Panel10 đã được dùng trước đây nên không phải test độc lập mới. **Public mới chưa được chấm; điểm đã xác nhận từ người dùng vẫn0.02122.** Mục tiêu Public khoảng0.01 tiếp tục chờ kết quả Kaggle, không dùng mean local để tuyên bố đã đạt leaderboard.

# **6\. CẬP NHẬT 08–10/12/2026 — TỪ PUBLIC 0.01269 ĐẾN 0.01028 VÀ CÁC HƯỚNG CHƯA ĐẠT**

**Phạm vi cập nhật:** Viết tiếp Mốc20 từ báo cáo, trajectory và ảnh điểm đã lưu; giữ nguyên các kết luận lịch sử ở trên. Ngày cập nhật bổ sung: **10/12/2026**. Điểm Public tốt nhất được người thực hiện cung cấp hiện là **0.01028 của v22**. Chưa đạt dưới0.01 và chưa đạt mục tiêu tiếp theo dưới0.0095. Theo yêu cầu mới nhất, tạm dừng tối ưu để hoàn thiện nhật ký; không viết thêm controller hoặc khởi chạy mô phỏng trong lần cập nhật này.

## **Mốc 21 (ghi nhận 08/12): Public của notebook21 — bước tiến lớn nhưng chưa xuống0.01**

**Kết quả đã xác nhận:** Notebook exp-quang-submit-thermal, version378508988, Public **0.01269**, runtime **13 phút16 giây**. So với Public MLP+adaptive0.02122 ở Mốc20, giảm khoảng40.20%. Điểm scenario mẫu Atlanta2 khoảng0.0034 trong log không đại diện cho Public. Để từ0.01269 xuống dưới0.01 cần giảm thêm hơn21.20%; vì vậy chưa coi mean development0.009628108 là đã hoàn thành mục tiêu leaderboard.

**Đổi cách nghiên cứu:** Giữ bản21 làm mốc, chuyển sang phân tích tải nhiệt, năng lượng bơm và điều hòa ngoài giờ. Không tiếp tục tăng epoch MLP khi vấn đề chính đã chuyển sang phân bổ nhiệt và hồi nhiệt. Nghiên cứu dùng controller tự phát triển và simulator chính thức; không sửa physics, reward, weather hay hệ số chuẩn hóa để làm đẹp score.

**Thước đo và giới hạn:** Đã đối chiếu mục Evaluation: lấy trị tuyệt đối của mean reward mỗi bước, episode30 ngày/8640 bước;30 scenario chấm cuối có trọng số bằng nhau, gồm6 building chưa thấy và5 weather. Simulator deterministic nên không nhân bản bằng chứng bằng cách lặp seed tương đương. Local dùng seed42; log mẫu từng có8641 bước không được dùng thay quy ước8640. Train5 và development10 là hai panel khác nhau; development7/8 đã được dùng nhiều lần, không phải test độc lập mới.

**Bằng chứng:** experiments/evidence/economic-thermal-20261208/public\_observation.json; notebook [v21 trên Kaggle](https://www.kaggle.com/code/soraking2k6/exp-quang-submit-thermal?scriptVersionId=378508988); experiments/2026-12-08-economic-thermal.md.

## **Mốc 22 (08/12): Reset bơm, giảm tải ngoài giờ và nước nóng320K — screen tốt nhưng kiểm tra dài không đạt**

**Giả thuyết:** Áp suất bơm20bar cố định có thể dư khi các van reheat mở nhỏ. Với header resistance=0 trong scenario phát hành, đổi áp suất theo20×max(valve)², sàn0.001bar, đồng thời đổi độ mở van có thể giữ lưu lượng và giảm điện bơm. Không khẳng định phép đổi này giữ nguyên lưu lượng khi header resistance khác0. Ngoài giờ thử setback2/5/15K; tăng nhiệt nước để coil đủ công suất hồi nhiệt, nhưng phải tính cả phần trả lại buổi sáng.

**Kết quả sàng lọc, chỉ7 ngày/2016 bước:** Fairbanks1 từ0.060267116 của v21 xuống0.059937441 khi reset bơm,0.058632343 với setback2K,0.056795194 với setback5K. Setback5K giảm5.76% ở lạnh và15.60% ở Phoenix, nhưng comfort Fairbanks xấu đi. Setback15K/nước320K/margin0.1 đạt0.043297771, giảm28.16% trên screen lạnh. Đã cố định cấu hình này để kiểm tra dài; chưa dùng screen làm score tháng.

| Train pair, đủ8640 bước | v21 | Candidate320K |
| :---- | :---- | :---- |
| Fairbanks1 | 0.054367981 | 0.050265312 |
| Phoenix5 | 0.016593710 | 0.014704590 |
| Singapore1 | 0.005901529 | 0.005030785 |
| Denver2 | 0.007092607 | 0.005236493 |

**Chênh lệch với kỳ vọng:** Kéo dài qua tuần thứ hai làm lợi thế giảm mạnh. Từ loss đã tích lũy, ngay cả giả định mọi bước còn lại có loss0, cải thiện mean5 tối đa chỉ17.15%, thấp hơn gate train20% đã đặt trước. Dừng Atlanta còn dở, giữ bốn trajectory đủ tháng; không gọi đây là đủ5 kết quả và không chạy development/export cho cấu hình320K. Fairbanks giảm energy+carbon0.050748276→0.042609982 nhưng comfort tăng0.003619706→0.007655330: tiết kiệm ngoài giờ bị bù bởi hồi nhiệt kém.

**Kiểm tra12 ngày để tách nguyên nhân:** Cùng3456 bước Fairbanks, v21=0.068348708;320K=0.063874407;350K=0.056813939;320K với chuẩn bị3 giờ=0.061386263. Nước350K cố định khác thử nghiệm pulse nóng/lạnh đã thất bại ở Mốc19. Kết quả này dẫn tới kiểm tra350K và thời gian hồi nhiệt riêng, không chứng minh chúng đã đạt Public.

**Bằng chứng:** experiments/evidence/economic-thermal-20261208/, đặc biệt train\_optimistic\_bound.json; experiments/evidence/economic-water350-20261208/.

## **Mốc 23 (08/12): Hồi nhiệt3 giờ, StoredCooling và các nhánh bị loại**

**Cách làm:** Học pha giờ mở cửa từ comfort flags đã quan sát, hồi nhiệt theo ramp3 giờ; thử nước350K cố định và tích lạnh2.5K theo biên độ nhiệt ngoài trời24 giờ đã xảy ra. Không đọc thời tiết hoặc lịch người tương lai. Đủ tháng:350K đạt Fairbanks0.045620215/Phoenix0.014768048; ramp3 giờ đạt Phoenix0.014508036; thêm StoredCooling đạt Phoenix0.014408632 và Fairbanks0.045573190.

| Xác nhận StoredCooling đủ30 ngày mỗi episode | Mean v21 | Mean candidate | Kết luận |
| :---- | :---- | :---- | :---- |
| Train5 | 0.017762564 | 0.014900039 | Giảm16.12%, thắng5/5; đạt gate train mới khai báo trước |
| Development10 | 0.009628108 | 0.007780422 | Giảm19.19%, thắng10/10; trượt gate export25% |

**Giữ nguyên ý nghĩa gate:** Sau khi loại320K, protocol StoredCooling đặt prospective train gate5%, thắng4/5, không cặp thua quá10%, leave-one-out delta âm; lý do là train5 mất cân bằng, hai climate khắc nghiệt cùng building1. Thay đổi được ghi trước khi đọc development mới; không hồi tố gọi320K đạt gate20%. Export development vẫn25%. Supervisor cũ từng áp rule train cho development và báo passes\_gate không đúng phạm vi; builder kiểm tra riêng25% đã chặn export, sau đó supervisor được sửa theo từng stage. Kết luận cuối vẫn **không đạt export**, không lấy cờ report cũ làm chứng nhận.

**Những thử nghiệm không được chọn:**

| Nhánh | Quan sát thực tế | Quyết định |
| :---- | :---- | :---- |
| Precool bằng khí trời | Không kích hoạt ở Phoenix nóng; đủ8640 action giống đối chứng320K | Không có cải thiện mới; prototype hủy trước đó không có score cuối |
| Cooling setback2K | Phoenix đủ tháng0.015845204, kém deep setback | Loại; nhánh5K chưa có xác nhận đủ tháng |
| Heat-charge1K | Bound tại1728/2016 cho score tốt nhất có thể0.044425494, vẫn kém baseline0.041723300 | Loại sớm; không gọi bound là score đủ7 ngày |
| TwoStep heat pulse | Screen0.04104950 so với0.04106490; giảm0.0375%,28 lần chọn/860 lần thử | Dưới gate2%; loại |
| Rút recovery3→1.5 giờ | Phoenix7 ngày0.012384044 so với0.012349300, xấu hơn0.28% | Giữ3 giờ |
| CapacityAware | Dùng max-flow VAV quan sát thay hằng số2; ba kiểm tra đơn vị qua | Chưa tích hợp, chưa có lợi ích score; dữ liệu hiện có chưa cho lợi thế |
| Tăng trần cooling setback | Own train không chạm trần313K | Chưa triển khai, không ghi thành thử nghiệm có cải thiện |

**Bài học:** Không thể chỉ nhìn điện ban đêm hoặc một screen lạnh. Tích nhiệt/lạnh phải tính cả lúc nạp, hồi nhiệt, comfort và carbon trên toàn episode. Bằng chứng ở các thư mục economic/stored-cooling và báo cáo nghiên cứu08/12; module thử nghiệm chưa chọn không nằm trong bản nộp.

## **Mốc 24 (08–09/12): VacancyAware, notebook22 và Public0.01028**

**Phát hiện và thay đổi:** Trên train Fairbanks, một phần đáng kể loss nằm trong comfort window nhưng occupancy bằng0; có ngày toàn bộ giờ làm không có người. Đã thêm VacancyAwareThermalPolicy: chỉ giảm tải sau12 bước liên tục/1 giờ count0 trong scheduled comfort, khôi phục ngay khi count dương; thiếu sensor thì giữ StoredCooling. Grace được chọn từ train, không chọn lại theo development. Giữ setback15K, reset bơm, nước350K, margin0.1K, recovery3 giờ, storage2.5K. Không đọc simulator state, scenario ID, ngày tuyệt đối hoặc người tương lai.

| Panel, đủ8640 bước/cặp | v21 | VacancyAware v22 | Kết quả |
| :---- | :---- | :---- | :---- |
| Train5 | 0.017762564 | 0.014736968 | Giảm17.03%, thắng5/5 |
| Development10 | 0.009628108 | 0.007600565 | Giảm21.06%, thắng10/10 |
| Gộp15 cặp | 0.012339593 | 0.009979366 | Có cả train; không phải Public hoặc test ẩn |

**Gate chưa đạt và cách bàn giao:** Development21.06% vẫn dưới25%, vì vậy export mặc định tiếp tục từ chối. Đã bổ sung chế độ candidate-only để bàn giao artifact nghiên cứu có nhãn chưa chứng nhận, giữ passes\_gate=false. Chế độ này vẫn kiểm tra đủ15 raw trajectory, source/hash/môi trường/reward/bounds và10/10 development tốt hơn đối chứng. Kiểm tra bản sao bị sửa score bị từ chối; không hạ ngưỡng hoặc sửa kết quả để gọi là đạt.

**Kiểm chứng đóng gói:** Notebook22 tự chứa mã, chỉ cần Input Competition; không cần train hay Output notebook khác. Standalone dưới Python3.13.15/NumPy2.1.3 khớp chính xác25,920 action của ba tháng Fairbanks39 zone, Phoenix39 zone và Atlanta79 zone. Adapter PolicyAgent chính thức với transport stub kiểm tra shape/dtype/bounds, giữ state và reset; chưa phải RPC/container Kaggle end-to-end. Các ca development được tính trước bằng CPU trống chỉ sau khi source/tham số cố định, đối chiếu sau train gate; các protocol compute-only được lưu riêng.

**Kết quả Public do người thực hiện cung cấp:** [exp-quang-thermal-v22-vacancy, version379771490](https://www.kaggle.com/code/soraking2k6/exp-quang-thermal-v22-vacancy?scriptVersionId=379771490) được chấm **0.01028**, runtime **14 phút22 giây**, ảnh ghi nhận09/12. So với v21=0.01269, giảm **18.99%**. Đây là kết quả thực tế tốt nhất hiện có; chưa xuống0.01. Mục tiêu sau đó là Public dưới0.0095, cần giảm thêm hơn7.5875% từ0.01028; local không bảo đảm điều này.

**Bàn giao và bằng chứng:** Người thực hiện tự import, đặt tên, Save & Run All và Submit trên Kaggle; trợ lý hướng dẫn từng bước, không nộp thay. Artifact notebooks/22\_candidate\_vacancy\_thermal.ipynb, SHA25645d181772a4d184321adbaf8dcffd13fbe6a57a202f0ad15614dffc728e052f9. Báo cáo train/development, export\_gate, handoff\_report và public\_observation trong experiments/evidence/vacancy-thermal-20261208/. Không có notebook nộp mới hơn22 được xuất trong các thử nghiệm tiếp theo.

## **Mốc 25 (08–09/12): Phân bổ tinh hơn và observer chính xác hơn chưa tạo đủ cải thiện reward**

**Kỳ vọng:** Khi v22 đã xử lý nhiều comfort loss, thử giảm năng lượng bằng cách tính phân bổ lưu lượng kỹ hơn và dự báo nhiệt độ tốt hơn. Mọi nhánh so với v22 cố định; các nhãn v23/v24/v25 là tên nghiên cứu local, không phải phiên bản Kaggle đã nộp.

**RefinedAllocation:** Bổ sung lưới nhiệt độ cấp1K, các điểm gãy lưu lượng giải tích và sửa COP từ3 về3.5 theo simulator. Sáu episode7 ngày trên Phoenix5/Denver2: chỉ sửa COP giảm mean khoảng0.0011%; chỉ tinh lưới làm tăng0.00727%; kết hợp tăng0.00532%. Cả ba trượt gate3%, không xuất candidate. Đây là sai khác rất nhỏ, không phải con đường tạo thêm8–10%.

**Observer và hiệu chỉnh bias:** Mô hình trao đổi nhiệt đứng riêng có sai số lớn ở lạnh. Chỉ chọn theo zone khi EWMA sai số trễ đã quan sát tốt hơn mô hình cũ10% giúp mean one-step RMSE giảm8.0675%, worst pair tăng0.3373%, qua gate dự báo. Nhưng ba screen vòng kín Fairbanks/Denver/Phoenix chỉ giảm mean loss0.2631%, dưới gate reward3%. Hiệu chỉnh bias thử tốc độ0.02/0.1/0.25; bản0.25 giảm mean RMSE6.7085%, không cặp RMSE xấu hơn, nhưng reward chỉ giảm0.1282%, cũng loại. Sai số chỉ được cập nhật khi sensor đến sau hai lần gọi; không dùng nhiệt độ tương lai.

**Bài học:** Dự báo tốt hơn không đồng nghĩa score tốt hơn khi quyết định điều khiển thay đổi ít hoặc chi phí nhiệt chiếm ưu thế. Không ghép các tỷ lệ RMSE vào tỷ lệ cải thiện Public. Bằng chứng: experiments/evidence/v23-refined-20261208/screen\_report.json và các báo cáo observer/bias của09/12.

## **Mốc 26 (08–09/12): DeepHeatingRecovery — thắng lạnh nhưng trượt gate trên cả panel**

**Giả thuyết và hiện thực:** Hạ floor sưởi ngoài giờ từ274 xuống259K sau khi học được lịch, dùng quỹ đạo hồi nhiệt3 giờ cho phòng lạnh; đêm chưa biết lịch giữ cấu hình cũ. Screen7 ngày Fairbanks0.041064898→0.039506314, giảm3.7954%, comfort cũng tốt hơn, qua gate3%. Nhiệt độ thấp nhất264.64K chưa chạm floor259K nên hạ floor nữa sẽ không làm thay đổi chính screen này.

| Train đủ30 ngày | v22 | DeepHeatingRecovery | Thay đổi |
| :---- | :---- | :---- | :---- |
| Fairbanks1 | 0.044894119 | 0.043385968 | Giảm3.3594% |
| Denver2 | 0.005288841 | 0.005336838 | Tăng0.9075% |
| Phoenix5, Singapore1, Atlanta6 | Tái dùng đối chứng đã xác minh | Action giống v22 toàn bộ8640 bước | Không cải thiện |
| Mean5 | 0.014736968 | 0.014444937 | Giảm1.9816%, dưới gate3% |

**Quyết định:** Loại ứng viên độc lập, không dùng development để đảo ngược train gate. Bốn episode development đã được tính trước khi kết luận train đầy đủ; giữ lại dữ liệu nhưng không chọn cấu hình hay xuất notebook từ chúng. Ba cặp không đổi được chứng minh tương đương mọi action liên tục/rời rạc cùng source/env/hash trước khi tái dùng reference; không gọi thành ba rollout mới. Các lượt dở dư thừa được dừng và loại khỏi số episode hoàn tất.

**Nhánh bổ sung không đạt:** Chỉ hồi nhiệt khi chênh8K giảm Fairbanks7 ngày2.8715% nhưng làm Denver tăng0.1694%; mean giảm2.6316% vẫn dưới gate3%. Kéo ramp làm lạnh6 giờ trên Phoenix0.012403789 so với0.012349300, xấu hơn0.4412%. Cả hai không được chọn. Báo cáo: experiments/evidence/v23-deep-heating-20261208/{train\_assessment,gap8\_screen\_assessment}.json và các screen cooling-ramp09/12.

## **Mốc 27 (09/12): Audit năng lượng và mở rộng dữ liệu chẩn đoán**

**Đã đo trực tiếp:** Replay đủ8640 bước Fairbanks1 và Phoenix5 của v22, kiểm tra mọi observation/action/reward khớp dữ liệu đối chứng. Trạng thái tank, occupancy thật và nhiệt coil chỉ được ghi trong nhánh chẩn đoán offline, không truyền vào actor. Fairbanks: coil heat92.81% loss, comfort3.12%, quạt2.94%, bơm0.72%, standing loss0.38%, storage khoảng0.015%. Phoenix: compressor cooling93.13%, quạt5.83%, comfort1.04%; standing/storage bù nhau, net boiler bằng0. Các term là đóng góp loss, không phải phần trăm kWh.

**Đối chiếu mô hình công suất:** Quạt gần như khớp chính xác; sai số tuyệt đối mean coil67W trên mức thực150.9kW, cooling92W trên23.1kW. Chưa thấy lỗi công suất lớn có thể sửa để lấy ngay phần cải thiện còn thiếu. Hướng chính phải giảm nhu cầu nhiệt/lạnh thực tế; sửa COP riêng đã gần như không thay score ở Mốc25.

**Phân rã thời gian và cơ hội vacancy:** Trên15 trajectory v22, phần loss lúc có người73.55%, scheduled comfort nhưng trống3.31%, comfortSoon một giờ18.02%, ngoài giờ khác5.13%. Đây là mô tả dữ liệu, không phải mức tiết kiệm có thể đạt. Giảm grace12 xuống3 bước tác động tối đa21 bước mỗi episode đang có; loss ngay các bước đó bằng0.7272% tổng loss. Chưa có rollout chứng minh gain, và con số này không chặn ảnh hưởng dây chuyền vòng kín.

**Bổ sung đối chứng:** Đã tạo năm reference v22 đủ8640 bước trên các weather mới của building đã biết: building2/Atlanta3, building1/Denver7, building2/Fairbanks2, building4/Phoenix8, building5/Singapore4. Chúng mở rộng chẩn đoán weather, không biến thành building ẩn mới. Bốn môi trường tổng hợp giữ geometry building1, Fairbanks1/Phoenix5, nhân nhiệt dung vật liệu0.5 hoặc1.5; baseline10 ngày/2880 bước của cả bốn đã hoàn tất. Scenario gốc, physics và reward không bị sửa; tài sản synthetic được tách riêng trong experiments/synthetic/v23-20261209/.

**Giới hạn:** Development10 đã dùng nhiều lần; hiện chỉ có geometry1,2,4,5,7,8, không có bằng chứng generalization trên building3/6 hoặc building private. Không gọi các synthetic hay weather bổ sung là holdout độc lập. Các log audit bị KeyboardInterrupt trước khi có summary đã bị loại, không lấy score dở vào kết luận.

## **Mốc 28 (09/12): Hai cách tích lạnh chủ động đều tăng loss**

**NightStorage:** Thử nạp lạnh dưới comfort khoảng292K trong6 giờ rồi hồi nhiệt2 giờ, có thể dùng khí ngoài trời nóng để ấm lại; latch hoàn tất recovery khi weather đổi. Phoenix7 ngày đạt0.013248731 so với v22=0.012349300, **tăng7.2833%**, comfort cũng xấu hơn. Loại. Nạp lạnh sâu làm tăng năng lượng/carbon thực tế, không thể chỉ trông vào việc chuyển tải sớm.

**ComfortStorage:** Sau thất bại trên, thử nạp sớm4 giờ nhưng giữ gần floor comfort294.3K, cap áp suất quạt200Pa trước giờ cuối; từ chối phương án dự báo có phòng dưới294.1K hoặc tỷ lệ coil/net cooling trên1.35. Giờ cuối dùng allocator thường. Screen Phoenix7 ngày0.012684864, **tăng2.7173%** dù comfort giảm nhẹ; trượt gate giảm score5%, không chọn.

| Chẩn đoán synthetic10 ngày trên Phoenix | Baseline v22 | ComfortStorage | Kết quả |
| :---- | :---- | :---- | :---- |
| Nhiệt dung×0.5 | 0.013224847 | 0.013709334 | Tăng3.6635% |
| Nhiệt dung×1.5 | 0.013204965 | 0.013524677 | Tăng2.4211% |

**Kết luận thực tế:** Cả hai mức nhiệt dung đã thử không ủng hộ chiến lược nạp cố định này. Synthetic chỉ giải thích độ nhạy, không được dùng để bỏ qua screen đã trượt. Chưa chứng minh mọi cách tích lạnh đều không hiệu quả; chỉ loại đúng hai cấu hình đã đo. Bằng chứng: experiments/evidence/v24-comfort-storage-20261209/{screen\_assessment,stress\_assessment}.json và báo cáo NightStorage09/12.

## **Mốc 29 (09/12): Phát hiện setpoint trễ ở biên lịch — bản sửa nhỏ qua screen, chưa đủ tháng**

**Lỗi có bằng chứng:** Ngoài delay nhiệt độ đã biết, setpoint heating/cooling trong sensor cũng phản ánh mode bước trước, trong khi comfort flag đã chuyển sang thời điểm mới. Trên Phoenix, có21 bước mở cửa mà flag cho biết comfort nhưng heating setpoint vẫn289K;22 bước/reset ngoài giờ còn giữ setpoint comfort294K. Đầu giờ có người, v22 từng yêu cầu band\[289.1,297.9\] thay vì\[294.1,296.9\]. Cách cập nhật VAV và thời điểm observation giải thích sai lệch này.

**Sửa trong AlignedBandPolicy:** Học cửa sổ setpoint ổn định từ quá khứ; chỉ tại chuyển mode, nếu sensor còn khớp mode cũ mới đổi band dùng nội bộ. Giữ offset từng zone, raw observation/history không sửa. Kiểm tra cache, reset và tắt tính năng trả action đúng bản gốc đã qua. Không đọc lịch tương lai hoặc trạng thái thật.

| Screen7 ngày | v22 | AlignedBand | Thay đổi |
| :---- | :---- | :---- | :---- |
| Fairbanks1 | 0.041064898 | 0.040542524 | Giảm1.2721% |
| Phoenix5 | 0.012349300 | 0.012321655 | Giảm0.2239% |
| Mean hai cặp | — | — | Giảm1.0297%, qua screen1% đặt trước |

**Comfort và giới hạn:** Fairbanks comfort0.000496619→0.000003179, giảm khoảng99.36%; Phoenix0.000120855→0.000089660. Qua screen sửa lỗi nhỏ, không phải qua gate nộp. Protocol xác nhận full train yêu cầu năm episode8640 bước, mean giảm tối thiểu0.5%, cặp xấu nhất không tăng quá1%, comfort không tăng quá1e-5. Gate này dành cho một thành phần sửa telemetry; không thay các gate3% đã trượt hoặc mục tiêu combined/development giảm10% so với v22.

**Trạng thái10/12:** Các lượt full đã bị gián đoạn nhiều lần; lần chạy lại cuối chỉ có progress Fairbanks5760, Phoenix6048, Denver4320, Singapore576 bước; Atlanta chưa chạy. Chưa có năm summary đủ8640 hoặc kết luận train hợp lệ. Kiểm tra khi cập nhật nhật ký không còn worker liên quan sống; status.json cũ còn chữ running là lịch sử, không chứng minh đang chạy. Không trộn progress giữa các lần hoặc suy score đủ tháng từ đây. Bằng chứng: experiments/evidence/v24-aligned-band-20261209/ và v25-detached-20261210/.

## **Mốc 30 (09–10/12): Mô hình nhiệt nhiều giờ — có tiến bộ dự báo nhưng chưa chứng minh tiết kiệm**

**Thử nghiệm chưa đạt:** Mô hình latent fabric mass sáu tham số với smoother4 giờ có sai số lớn ở lạnh và trượt gate ở nhiều horizon. Bounded EWLS giữ phương trình/prior/bounds, forgetting0.998, chặn innovation2K, scale đặc trưng và sáu vòng coordinate descent thay clipped RLS. Nó cải thiện RMSE3 giờ khoảng36–70% tùy cặp nhưng one-step còn xấu, nên không triển khai đứng riêng. Nguyên nhân đầy đủ chưa được cô lập; không gọi đây là mô hình đã giải quyết xong mọi climate.

**Hybrid đạt gate dự báo:** Hai bước đầu giữ mô hình v22; horizon dài chuyển dần sang bounded bằng trọng số1−exp(−max(h−2,0)/12). Trạng thái ban đầu và latent mass chỉ từ sensor/lịch sử. Trên năm trajectory train, mean RMSE giảm43.3530% ở1 giờ và57.8809% ở3 giờ; one-step giống bản cũ, không cặp hồi quy trong phép đo đã xét. Đây là dự báo có forcing tương lai cố định để kiểm tra mô hình offline; không cho actor dùng forcing thật tương lai.

**Dự báo ngoại sinh có thể dùng thực tế:** HistoricalForcingForecast dùng hình dạng nhiệt ngoài trời ngày trước cộng offset mức hiện tại; occupancy dùng median các ngày làm việc đã qua cùng khung giờ; lịch học từ flags quá khứ; nước giữ mức hiện tại. Chỉ cho planner thử ở regime ấm, nhiệt ngoài trời nhỏ nhất24 giờ trước lớn hơn floor comfort+1K; chưa đủ cơ sở dự báo nước ở lạnh.

| Audit causal, với chuỗi action ghi sẵn làm can thiệp offline | RMSE1 giờ/K | RMSE3 giờ/K | p95 lỗi tuyệt đối3 giờ/K |
| :---- | :---- | :---- | :---- |
| Phoenix5 | 0.13584 | 0.33403 | 0.72379 |
| Singapore1 | 0.13013 | 0.26057 | 0.59647 |
| Atlanta6 | 0.09278 | 0.21446 | 0.46029 |

**Phạm vi kết luận:** Tổng664 mẫu regime ấm, qua ngưỡng mô hình đã khai báo; action tương lai ghi sẵn chỉ là phép thử offline, planner thật phải tự sinh action. Ở18 giờ, RMSE Phoenix còn0.87098K, p95 khoảng2.0368K; Singapore0.48184K và Atlanta0.60158K. Bất định dài hạn đáng kể. Qua gate mô hình chỉ cho phép nghiên cứu planning, chưa phải gain reward hay Public. Bằng chứng trong experiments/evidence/v24-bounded-mass-20261209/, v24-hybrid-horizon-20261209/, v24-causal-planning-20261209/.

## **Mốc 31 (10/12): PredictiveStorage — hoàn tất14 ngày nhưng không chọn phương án khác baseline**

**Mục tiêu và thiết kế prototype:** Ghép mô hình hybrid với AlignedBand để lựa chọn cách chuẩn bị trước giờ làm tối đa hai lần/ngày: baseline,coast,hold\_low,hold\_mid,hold\_late,ramp\_long. Chỉ regime ấm, warmup7 ngày/2016 bước; yêu cầu lợi ích dự báo ít nhất10% và không tăng comfort dự báo mới chuyển phương án. Fast inverse allocator vẫn thực thi action; bản sao controller mô phỏng nội bộ từ telemetry đã qua, không gọi simulator state hoặc lấy future weather/người thật.

**Kiểm chứng đã làm trước lần cập nhật này:** Tắt planning phải trả action đúng AlignedBand; rollout ảo không làm đổi theta/cov/history của controller thật; action đầu tiên dự báo khớp lệnh thực ở baseline và hold\_low. Mỗi lần planning có kiểm tra action đầu. Hàm cost planning dùng bảng giá/carbon công khai, giá gas trung bình và normalizer theo AHU; vẫn là xấp xỉ, cần reward simulator thực xác nhận. Budget CPU12 giây giữa các profile có thể làm lựa chọn phụ thuộc máy nếu chạm giới hạn; chưa coi prototype là bản nộp deterministic đã chứng nhận.

**Kết quả đã có trong dữ liệu lưu:** Phoenix5 đủ **4032 bước/14 ngày**, seed42, score **0.013537601238076893**, comfort0.000082456249, energy0.010947327755, carbon0.002507817221; elapsed565.32 giây. Có **10 lần planning, cả10 chọn baseline,0 lần chọn phương án khác**;10 kiểm tra action đầu, planner dùng43.04 giây CPU, toàn policy62.07 giây CPU. Đã có summary và trajectory, khác với các bản progress dở2016/2304 bước trước đó. Không so số14 ngày này với baseline7 ngày hoặc score30 ngày để tạo phần trăm gain.

**Kết luận theo protocol:** Screen yêu cầu giảm ít nhất5% so với v22 và3% so với AlignedBand cùng4032 bước, comfort tăng không quá2e-5, có ít nhất một lần chọn nonbaseline và mọi action đầu khớp. Điều kiện nonbaseline chắc chắn **không đạt**. Chưa có đối chứng AlignedBand đủ4032 bước đã được xác nhận trong báo cáo assessment cuối; không bịa tỷ lệ cải thiện còn thiếu. Nhánh này chưa tạo bằng chứng lợi ích planning; không promote/export. Các cost dự báo của profile chỉ là dự báo, không dùng thay score thật. Bằng chứng: results/v25-predictive-storage-detached-20261210/screen-phoenix5/{summary,planning}.json và experiments/evidence/v25-predictive-storage-20261210/screen\_protocol.json.

## **Mốc 32 (08–10/12): Sự cố, nguồn mã và những điều phải ghi rõ**

**Nguồn mã bên ngoài:** Đã có một lần trợ lý tải public notebook solution của người khác; người thực hiện phản đối. File được chuyển vào Thùng rác, chưa thực thi hoặc tích hợp vào controller. Đây là thao tác không đúng mong muốn của người thực hiện và phải ghi nhận, không bỏ khỏi lịch sử. Sau đó tiếp tục từ code tự phát triển và phương trình simulator chính thức; không tải/copy/fork solution bên ngoài. Tài liệu vật lý/điều khiển dùng để định hướng không phải bằng chứng score hoặc nguồn để nhận code người khác là của mình.

**Ổ đĩa đầy và khôi phục:** Có lỗi ENOSPC khi ổ đĩa đầy100%, làm tệp validator do mình viết bị cắt về0 byte. Sau khi có dung lượng trống trở lại khoảng24GB, đã phục hồi từ mã nguồn đã lưu; không tự xóa dữ liệu cá nhân. Ba profile train lỗi được giữ riêng, chạy lại trong thư mục mới; chỉ kết quả đủ bước và source/hash phù hợp được dùng. Một lần di chuyển output khi process còn chạy cũng làm hỏng run; giữ dấu vết lỗi, chạy lại độc lập, không gán score dở thành kết quả cuối.

**Gián đoạn và process:** Một số audit/reference bị KeyboardInterrupt, một số lượt full tạm SIGSTOP theo yêu cầu rồi PID không còn tồn tại khi kiểm tra lại. Các lần chạy trực tiếp qua phiên lệnh cũng bị kết thúc khi phiên bị ngắt. Đã ghi progress, source bindings và danh sách interrupted\_runs; không restart chỉ vì lâu chưa có output và không nhận nhầm PID cũ. Sau đó tạo dispatcher phiên riêng tối đa bốn worker, manifest/job log để bảo toàn các lượt chạy qua tool turn. Dispatcher này kịp hoàn tất PredictiveStorage14 ngày nhưng các lượt AlignedBand vẫn thiếu summary và hiện không còn process sống. Yêu cầu cập nhật nhật ký không khởi động lại chúng.

**Môi trường và bằng chứng tái lập:** Local chính Python3.12.14/NumPy2.0.2; môi trường kiểm tra Python3.13.15/NumPy2.1.3,Numba0.61.2,SciPy1.16.3,Pandas2.3.3. Chưa có đúng Python3.13.18/container Kaggle. Một screen Fairbanks2016 bước hai môi trường khớp SHA256 trajectory; các replay notebook nêu riêng ở Mốc24. Không suy từ đó rằng toàn container/RPC đã giống. Seed, source/scenario hash, versions, raw observation/action/reward được giữ trong metadata/receipt; phép tái dùng reference chỉ được công nhận sau chứng minh toàn bộ action giống, và được ghi thành reuse.

**Sai lầm về diễn giải đã sửa:** Screen7 ngày không thay kết quả30 ngày; forecast RMSE không thay reward; chi phí dự báo không thay score; mean train+development không thay Public; synthetic/known geometry không thành test ẩn; cờ supervisor áp nhầm gate không thành chứng nhận export. Giữ nguyên các kết quả không đạt để lần sau không lặp lại bằng một tên mới.

# **7\. TRẠNG THÁI CHỐT NGÀY10/12/2026 — TẠM DỪNG TỐI ƯU**

**Đã đạt:** Public từ0.02122→0.01269→**0.01028**; v22 là bản nộp tốt nhất đã xác nhận. Bản22 cùng cấu hình/source vẫn là mốc đối chứng. Các nhánh sau22 chưa tạo notebook mới hoặc Public mới.

**Chưa đạt:** Chưa có Public dưới0.01 hoặc dưới0.0095. StoredCooling và VacancyAware trượt gate export25% ban đầu; v22 được bàn giao dưới dạng ứng viên nghiên cứu và đã có kết quả thực tế, không sửa lịch sử gate. RefinedAllocation, observer/bias, DeepHeatingRecovery, ramp6 giờ, NightStorage, ComfortStorage đều chưa qua gate tương ứng. Hybrid chỉ qua gate dự báo; PredictiveStorage14 ngày không chọn nonbaseline; AlignedBand mới qua screen, còn thiếu full train.

**Công việc đang dở, chỉ thực hiện khi được yêu cầu tiếp tục:** Hoàn tất các lượt AlignedBand thiếu trong thư mục mới với cùng source/config và xác nhận đủ train trước khi coi là thành phần có ích. Nếu nghiên cứu planner tiếp, cần giải thích vì sao mọi profile đều thua/không vượt ngưỡng dự báo, kiểm tra chất lượng cost dài hạn và determinism của budget CPU, rồi mới thử lại vòng kín theo protocol. Không hạ gate chỉ để tạo candidate. Development10 lặp lại phải được ghi đúng mức tin cậy; muốn đánh giá khái quát tốt hơn cần trường hợp chưa dùng để chọn, vẫn không thay được chấm ẩn.

**Quyền thao tác và trạng thái hiện tại:** Theo yêu cầu của người thực hiện, chỉ cập nhật nhật ký, chưa code hay chạy thử thêm. Goal tối ưu vẫn tạm dừng. Khi có ứng viên cụ thể đủ bằng chứng, việc nộp Kaggle do người thực hiện tự làm theo hướng dẫn từng bước.

**Chỉ mục để truy lại:** experiments/2026-12-08-economic-thermal.md; experiments/2026-12-09-v23-research.md; experiments/results\_log.md; notebooks/README.md; experiments/evidence/vacancy-thermal-20261208/; v23-refined-20261208/; v23-deep-heating-20261208/; v24-comfort-storage-20261209/; v24-aligned-band-20261209/; v24-causal-planning-20261209/; v25-predictive-storage-20261210/; v25-detached-20261210/. Các trạng thái running trong tài liệu cũ mô tả thời điểm ghi; cập nhật trạng thái mới nhất là đoạn chốt10/12 này.

# **8\. BỔ SUNG THỬ NGHIỆM SAU LẦN CHỐT TRƯỚC NGÀY 10/12/2026**

Sau lần cập nhật đến Mốc 32, mình đã tiếp tục tối ưu theo yêu cầu, hoàn tất các lượt chạy và chẩn đoán dưới đây, rồi tạm dừng theo yêu cầu mới. Phần 7 ghi trạng thái của lần chốt trước trong cùng ngày; các kết quả và trạng thái tại phần 8–9 này thay thế những nhận định “đang chạy”, “chưa đủ tháng” hoặc “chưa triển khai” tương ứng. Toàn bộ số mới là local. Public tốt nhất vẫn 0.01028; chưa có notebook mới được xuất hoặc nộp.

## **Mốc 33 (10/12): AlignedBand hoàn tất train5, stress4 và development10**

Giả thuyết: cảm biến comfort band của từng phòng trễ một lần gọi khi cờ lịch chuyển trạng thái. Sửa đúng biên lịch có thể tránh điều khiển theo band của khoảng trước mà vẫn giữ offset từng phòng. Bản AlignedBand giữ cấu hình v22, không đọc lịch tương lai hoặc trạng thái ẩn. Các lượt tháng dở sau gián đoạn được giữ riêng; chạy lại vào thư mục mới với cùng source, cấu hình và seed42.

Train5 đủ 8640 bước/cặp: mean 0.014736968 → 0.014515369, giảm 1.5037%, thắng 5/5. Giảm theo cặp: Fairbanks1 1.6558%, Phoenix5 0.5195%, Singapore1 0.8554%, Denver2 3.6772%, Atlanta6 1.2660%. Comfort loss đều giảm. Gate của thành phần đạt.

Stress4 đủ 2880 bước/case trên hình học và thời tiết đã biết, nhân nhiệt dung vật liệu 0.5x/1.5x: bốn mức giảm score lần lượt 1.5151%, 1.4104%, 0.5723%, 0.3746%; comfort đều tốt hơn và gate đạt. Đây là kiểm tra giả định quán tính nhiệt, không phải bốn building ẩn mới.

Development10 đủ 8640 bước/cặp: mean v22 0.00760056454 → AlignedBand 0.00743964291, giảm 2.1172%, thắng 10/10; cặp ít cải thiện nhất vẫn giảm 0.2421%. Đã kiểm tra độc lập raw trajectory, metadata, hash source, đầu vào ngoại sinh và reward từng bước. Mean comfort giảm 0.00020224757 → 0.00004437767; energy 0.00382244448 → 0.00382006582; carbon 0.00357587250 → 0.00357519942. Khoảng 98.1% phần giảm score đến từ comfort, năng lượng/carbon gần như giữ nguyên.

Quyết định: giữ AlignedBand là thành phần có lợi đã kiểm chứng local. Gate thành phần đạt nhưng mục tiêu cải thiện development 10% cho gói cuối chưa đạt; không xuất notebook từ riêng kết quả 2.1172%. Panel development đã được dùng nhiều lần nên không coi là test độc lập. Bằng chứng: experiments/evidence/v26-resume-20261210/aligned\_train\_assessment.json; v26-aligned-stress-20261210/assessment.json; v27-aligned-development-20261210/independent\_verification.json.

## **Mốc 34 (10/12): Chốt PredictiveStorage và bác bỏ làm lạnh từng đợt**

PredictiveStorage14 ngày được kiểm tra lại đầy đủ: Phoenix 0.01359344185 → 0.01353760124, giảm 0.4108%; mười vòng lập kế hoạch đều chọn baseline. Trượt cả gate giảm 5% lẫn điều kiện phải chọn ít nhất một profile mới. Hành động đầu của kế hoạch khớp thực thi ở cả mười lần; CPU planner 43.04 giây, tổng policy 62.07 giây. Không đổi kết luận bằng cách lấy chi phí dự báo thay reward thật.

PulsedCooling thử giảm target thêm 0.5K cho phòng đang cần lạnh trong giờ có người, vẫn ở trong comfort band, với giả thuyết có thể nghỉ máy lâu hơn. Ba kiểm tra hành vi qua. Chẩn đoán trước lượt chạy cho thấy 99.72–99.95% phòng đã yêu cầu lạnh trong khoảng có người và AHU chạy, rất ít phòng ở damper tối thiểu.

Screen Phoenix7 ngày: v22 0.01234930006 → candidate 0.01285753442, xấu hơn 4.1155%; trượt gate giảm 3%. Comfort giảm từ 0.000120855 xuống 0.000000594 nhưng năng lượng/carbon tăng. Tỷ lệ AHU chạy không giảm, 45.957% → 46.168%; tổng lưu lượng trung bình tăng 3.679 → 3.934 m³/s, khoảng 6.94%. Lợi ích nghỉ máy giả định không xuất hiện. Loại nhánh; không chạy tháng hoặc xuất bản này. Bằng chứng: experiments/2026-12-10-v26-research.md và evidence/v26-resume-20261210/predictive\_early\_rejection.json; hồ sơ PulsedCooling theo chỉ mục bằng chứng cuối phần này.

## **Mốc 35 (10/12): Hiệu chỉnh trạng thái khối nhiệt giúp dự báo có điều kiện**

FilteredMassObserver bổ sung hiệu chỉnh trạng thái nhiệt ẩn bằng sai số đã quan sát sau khi fit, thay vì chỉ dùng EMA nhiệt độ phòng 4 giờ. Target hiện tại không sửa prior đã dùng trong fit; observer không tự phát lệnh điều khiển. Chế độ tắt khớp observer cũ.

Trên train5, mean RMSE giảm 40.60% ở một bước, 31.36% ở 1 giờ và 21.01% ở 3 giờ so với BoundedMassObserver; mọi cặp cải thiện. Stress4 giảm tương ứng 31.99%, 28.72%, 23.09%. Hai gate mô hình có điều kiện đạt. Trong phép chẩn đoán này, lệnh và forcing tương lai được cấp như can thiệp định trước; nhiệt độ phòng tương lai chỉ dùng chấm sai số, không fit hoặc feedback. Đây chưa phải dự báo vận hành hoàn toàn nhân quả và chưa chứng minh giảm reward.

Bằng chứng: experiments/evidence/v27-filtered-mass-20261210/forecast\_report\_ulp\_verified.json và v27-filtered-mass-stress-20261210/forecast\_report\_ulp\_verified.json.

## **Mốc 36 (10/12): Dự báo thời tiết và đổi cách trộn mô hình chưa qua kiểm tra mở rộng**

Khi chỉ dùng dự báo ngoại sinh nhân quả, hybrid chuyển tiếp cũ vẫn trượt P95 lạnh 1 giờ: 0.656K \> 0.6K, dù 3 giờ là 0.831K. Filtered mass đứng riêng có P95 lạnh 1 giờ 0.442K; cách trộn còn giữ quá nhiều ảnh hưởng của fast model ở chân trời này.

AdaptiveWeather thử trộn bốn dự báo thời tiết nhân quả, cập nhật trọng số từ sai số đúng lead đã đến hạn. RMSE thời tiết Fairbanks giảm 21.39%, dưới gate 30%; P95 nhiệt độ phòng vẫn 0.663K. Loại nhánh thời tiết, không đưa vào bản blend tiếp theo.

RapidFiltered đổi chuyển tiếp sang khoảng 15 phút, giữ nguyên dự báo thời tiết và fast model trong hai bước đầu. Train5 giảm mean RMSE 50.62% ở 1 giờ, 63.52% ở 3 giờ so với legacy; P95 lạnh 0.425K/0.873K và one-step vẫn khớp legacy, qua gate trên panel này. Nhưng năm tổ hợp thời tiết bổ sung trên hình học đã biết chỉ giảm RMSE 45.49%/53.91%, còn cặp lạnh có P95 0.649K/1.332K, vượt trần 0.6K/1.1K. Gate mở rộng thất bại; không triển khai planner vòng kín từ kết quả train thuận lợi.

ShortHorizonRecoveryPolicy đã được viết để so profile sưởi gốc với 1.5 giờ/2 giờ trong horizon tối đa 3 giờ. Bốn test qua về chế độ tắt, đêm đầu chưa biết lịch, offset từng phòng và hành động mô phỏng đầu khớp thực thi. Chưa chạy đánh giá reward của planner này vì mô hình không đạt. Bằng chứng: experiments/2026-12-10-v27-research.md và các thư mục v27-filtered-causal, v27-adaptive-weather, v27-rapid-filtered, v27-rapid-filtered-additional trong experiments/evidence, cùng hậu tố \-20261210.

## **Mốc 37 (10/12): Bộ kiểm tra dự báo online không vượt được các cửa sổ hồi nhiệt**

RollingForecastGuard và OnlineThermalValidation đóng băng tham số/forcing tại gốc dự báo, chỉ replay các lệnh đã thực thi khi cảm biến trễ của target đến ở origin+horizon+1. Tách lịch sử hai giờ chuẩn bị mở cửa khỏi các pha khác. Ba test qua về độ trễ, điều kiện theo pha, thu hồi điều kiện đạt và nghiệm nhiệt giải tích.

Gate cố định yêu cầu ít nhất 30% gốc dự báo chuẩn bị đủ điều kiện, ít nhất 5 ngày và 8 gốc/cặp, coverage95%, cùng giới hạn 0.6K/1.1K. Quy tắc từ chối hết không được coi là an toàn và đạt. Kết quả train5: Fairbanks 0% đủ điều kiện; Phoenix50% và đạt; Singapore25% cùng thiếu coverage; Denver/Atlanta0%. Gate chung trượt, không chạy reward planner. Bằng chứng: experiments/evidence/v28-rolling-guard-20261210/report.json.

## **Mốc 38 (10/12): Soi sai số 6–8K và thử ràng buộc gain HVAC**

Replay hồi cứu khớp đúng audit nhân quả ban đầu, không phát hiện lệch chỉ số mới trong replay. Lỗi lớn nằm ở hồi nhiệt sau cuối tuần: origin2292 có max error 6.037K ở 1 giờ, 8.211K ở 3 giờ; origin4308 có max3 giờ 8.367K. P95 gộp toàn tháng có thể dưới 1K nhưng P95 3 giờ riêng từng phòng trong pha này vượt 6K.

Thay thời tiết, count và nhiệt độ nước bằng giá trị thực sau khi chúng đã quan sát được vẫn còn max3 giờ 8.193K/8.330K. Đây là can thiệp chẩn đoán, không phải đầu vào của quyết định gốc. Nước đã350K nên giả thuyết do giữ dự báo nước sai không được ủng hộ. Tăng solver lên1000 lượt tọa độ chỉ thay tham số nhỏ, không giải thích được lỗi lớn. Có29 innovation bị chặn trong4350 bước đầu; một đáp ứng sưởi8.930K có innovation8.204K bị clip xuống2K.

Gain HVAC hiệu dụng của mass model thấp hơn mô hình chênh lệch ở các phòng lỗi: tại2292, VAV37 0.0299 so với0.3231, VAV36 0.0298 so với0.1950, VAV26 0.0672 so với0.3588. GainAnchoredMassObserver thử buộc b=B×(1+ae+am), với B học độc lập từ chênh nhiệt/công suất đã xảy ra; ba test qua. Nhưng prescreen lạnh làm RMSE pha chuẩn bị 1 giờ xấu hơn19.21%, 3 giờ tốt hơn13.16%, worst-zone P95 3 giờ vẫn5.177K; pooled P95 1 giờ0.789K. Loại, không mở rộng hoặc chạy reward nhánh này. Bằng chứng: experiments/evidence/v28-preparation-diagnosis-20261210/ và v28-gain-anchor-20261210/report.json.

## **Mốc 39 (10/12): Tạo môi trường nhánh giống hệt để đo tiềm năng hồi nhiệt**

Trước khi đầu tư thêm vào planner, kiểm tra liệu chọn lý tưởng trong các profile đề xuất có tiết kiệm đủ không. Bản sao simulator chỉ phục vụ chẩn đoán offline; policy triển khai vẫn chỉ nhận metadata/observation hợp lệ. Không sửa simulator hoặc reward chính thức.

Deepcopy ban đầu lỗi vì cache SuperLU không sao chép được. Helper bỏ cache trên bản sao để rebuild, giữ mảng fabric độc lập và bảo toàn RNG Python, NumPy cùng hai stream riêng của Numba. Probe sửa lỗi khớp288 bước sau warmup288; lần đầu ghi nhầm thư mục cũ được giữ receipt và ghi rõ routing correction. Probe thứ hai đúng thư mục khớp toàn bộ observation/action/reward/RNG288 bước sau warmup576, có hồi nhiệt ngày làm việc; clone không làm đổi RNG gốc.

Năm gốc2280,2568,2856,3144,3432, mỗi gốc chạy ba nhánh24 giờ288 bước: baseline, sưởi1.5 giờ và2 giờ; tổng15 nhánh. Planner tắt. Root và cả5 baseline khớp reference AlignedBand chính xác; toàn15 raw/source/action/exogenous/reward được kiểm tra. Profile tốt nhất tại từng gốc giảm loss đoạn tương ứng2.3557%,1.2295%,1.1215%,0.9772%,1.7282%; trung bình mức giảm của5 đoạn1.4824%, lớn nhất2.3557%.

Không cộng các nhánh thành điểm tháng: mỗi nhánh xuất phát từ trạng thái baseline riêng và năng lượng tích trong fabric cuối đoạn chưa bằng nhau. Sai khác nhiệt khối cuối đoạn khoảng −0.024 đến+0.040K cũng được lưu. Đây chỉ là tiềm năng trong bộ profile hạn chế, không là cận vật lý toàn cục hoặc lợi ích có thể triển khai. Quyết định giảm ưu tiên hướng planner này, chuyển sang đòn bẩy năng lượng thực. Bằng chứng: experiments/evidence/v28-oracle-clone-fixed-20261210/{receipt,routing\_correction}.json; v28-oracle-headroom-20261210/independent\_assessment.json.

## **Mốc 40 (10/12): CalibratedMargin tiết kiệm nhỏ, chưa đủ gate**

Giả thuyết: margin cố định0.1K lớn hơn sai số one-step trong vận hành ổn định. Dùng sai số từng phòng chỉ sau khi cảm biến đến sau2 lần gọi; chờ36 bước ổn định có người, ít nhất72 sai số trong lịch sử144 và12 mẫu gần đây. Margin hai phía là quantile95% cộng0.01K, chặn trong0.01–0.1K. Giữ margin cũ khi đổi lịch, chuẩn bị và thiếu dữ liệu. Ba test qua.

Hai ca7 ngày2016 bước, so AlignedBand cùng độ dài: Singapore1 0.00444389632 → 0.00442725754, giảm0.3744%, comfort tăng0.000008625; Phoenix5 0.01232165545 → 0.01224024864, giảm0.6607%, comfort tăng0.000005340. Có40800/18720 lượt phòng dùng margin hiệu chỉnh. Mean score giảm0.5848%, thấp hơn gate1%; comfort vẫn trong budget0.00001/cặp. Loại ở screen, không hạ gate, không chạy train tháng hoặc xuất. Bằng chứng: experiments/evidence/v29-margin-diagnosis-20261210/report.json và v29-calibrated-margin-20261210/{screen\_protocol,screen\_assessment}.json.

## **Mốc 41 (10/12): HeldCooling giữ lạnh sau mở cửa làm tổng loss tăng**

Giả thuyết: giữ thêm2 giờ target lạnh đã được StoredCooling nạp trước mở cửa sẽ dịch bớt điện giờ nóng. Chỉ giữ target đã được kích hoạt nhân quả từ hot swing, clamp trong comfort band; không tự phát một đợt nạp mới. Ba test qua.

Phoenix7 ngày: AlignedBand0.01232165545 → HeldCooling0.01269748939, xấu hơn3.0502%, dù comfort loss giảm0.000080712. Energy+carbon tăng0.000456546; cơ chế có4680 lượt phòng thực sự hoạt động. Trượt gate giảm2%, loại và không xuất. Bằng chứng: experiments/evidence/v29-held-cooling-20261210/{screen\_protocol,screen\_assessment}.json.

## **Mốc 42 (10/12): TriggeredHeating thắng ở7 ngày nhưng thất bại khi trả đủ chi phí hồi nhiệt**

Giả thuyết: setback sưởi30K thay15K giúp giảm nhiệt thất thoát ngoài giờ; chỉ hồi sớm ở AHU có phòng đã quan sát lạnh hơn floor cũ trên1K để tránh sưởi sớm vô ích trên đêm nhẹ. Đêm đầu chưa học lịch giữ15K, cooling setback vẫn15K. Trong pha chuẩn bị3 giờ, phòng ở AHU có nợ nhiệt và cách đích trên4K mới đi theo ramp sưởi. Ba test qua về startup/chế độ tắt, đêm nhẹ không đổi action và trigger/reset từng AHU.

Screen7 ngày Fairbanks1+Denver2 giảm mean3.1301%: Fairbanks0.04054252361 → 0.03916718500, giảm3.3923%, comfort không đổi; Denver0.00339704057 không đổi. Tuy nhiên nhánh hồi sớm có0 lượt kích hoạt, nên gate cơ chế trượt. Lượt ngắn đã thu tiết kiệm trước khi phải trả chi phí hồi nhiệt cuối tuần; không coi đây là ứng viên đạt.

Giữ nguyên policy, tham số và gate score/comfort, khai báo lượt16 ngày4608 bước bao phủ hồi nhiệt tại2280/4296 và288 bước sau, thêm điều kiện ít nhất2 ngày hồi thực sự. Fairbanks0.04874234596 → 0.04802538553, giảm1.4709%; energy+carbon giảm0.001039468 nhưng comfort tăng0.000322508, vượt budget0.0002. Denver0.00485864182 không đổi. Mean giảm1.3376%, dưới gate2%. Có4212 lượt phòng kích hoạt, ngày hồi7/14/15, nhiệt phòng thấp nhất261.400K. Đủ coverage nhưng cả score và comfort trượt; loại.

Replay trên ba ca ấm Phoenix/Singapore/Atlanta chứng minh cả8640 action/cặp khớp AlignedBand, cùng kiểm tra runtime/package; đây là bằng chứng có thể tái dùng reference, không phải ba rollout mới hoặc lợi ích mới. Pipeline train tháng đã khai báo trước nhưng quyết định không khởi chạy vì screen16 ngày thất bại; không có kết quả train tháng cho candidate này. Bằng chứng: experiments/evidence/v29-triggered-heating-20261210/; v29-triggered-heating-long-20261210/; v29-triggered-equivalence-20261210/{report,runtime\_verification}.json; v29-triggered-train-20261210/decision.json.

## **Mốc 43 (10/12): Sửa công cụ kiểm chứng và giới hạn của việc soi áp suất**

Hai sửa công cụ không đổi score hoặc gate. Stress audit từng dừng do nhãn building chẩn đoán synthetic khác tên building gốc; chỉ chuẩn hóa tên trong bộ nhớ sau khi đối chiếu đúng hash config, manifest, asset hình học/thời tiết, metadata và observation ngoại sinh. Dữ liệu gốc giữ nguyên; đối chiếu cặp thường vẫn nghiêm ngặt.

Reward tổng và các thành phần được protobuf làm tròn float32 độc lập; sai khác một bước3.35×10⁻⁹ vượt tolerance cũ tùy ý. Verifier chuyển sang cận toán học tổng nửa ULP của từng trường cộng roundoff float64, đồng thời bắt buộc giá trị ghi phải biểu diễn chính xác bằng float32. Ba test chấp nhận sai số serialization hợp lệ nhưng từ chối tổng bị sửa và can thiệp phần ULP. Giữ snapshot verifier cũ; recheck hai audit filtered ra report mới, metrics khớp nguyên bản. Không nới ngưỡng chất lượng controller.

Giữ source/hash cố định trong từng rollout; metadata/raw/reward phải khớp trước khi dùng kết quả. Dispatcher giới hạn tối đa3 worker, kiểm tra đĩa trống, xác minh command thật để không nhận nhầm PID và không restart khi chỉ hết thời gian quan sát. Các screen mới được kiểm tra bằng assess\_energy\_screen.py; cổng coverage giúp phát hiện false positive7 ngày ở Mốc42. Mỗi policy CalibratedMargin/HeldCooling/TriggeredHeating có3 test hành vi qua; test không thay hiệu quả reward.

Trước lúc tạm dừng, đã đọc lại chẩn đoán phân bổ áp suất cũ, chưa viết hoặc chạy candidate áp suất mới. Phần lớn AHU có áp suất tối thiểu200Pa; tỷ lệ occupied active AHU-step trên210Pa khoảng24.75% ở Fairbanks,3.97% Phoenix,0.10% Singapore,1.88% Denver,0.22% Atlanta. Đây chỉ là chẩn đoán train cũ để cân nhắc hướng sau, chưa phải phép thử hoặc tiết kiệm mới. Bằng chứng: experiments/evidence/pressure-allocation-20261208/train\_pressure\_diagnosis.json; v27-verifier-precision-20261210/; experiments/2026-12-10-v27-research.md.

# **9\. TRẠNG THÁI MỚI NHẤT SAU KHI TẠM DỪNG NGÀY 10/12/2026**

Public tốt nhất đã xác nhận vẫn là notebook22, 0.01028. Chưa có Public dưới0.0095, chưa đủ bằng chứng đảm bảo điểm đợt tới. Không lấy development0.007439643 hoặc tỷ lệ giảm RMSE làm điểm Public dự báo chắc chắn.

AlignedBand đã hoàn tất train5, stress4 và development10, đạt gate thành phần; các ghi chú trước đó nói chưa đủ tháng đã được thay thế bởi Mốc33. Gói cuối chưa đạt mục tiêu development giảm10%. PredictiveStorage, PulsedCooling, AdaptiveWeather, rapid blend mở rộng, rolling guard, gain anchor, CalibratedMargin, HeldCooling và TriggeredHeating đều giữ kết luận không đạt tương ứng. FilteredMass chỉ có kết quả dự báo có điều kiện đạt, chưa có chứng minh reward.

Goal tối ưu đang tạm dừng theo yêu cầu. Các lượt mô phỏng nêu trên đã kết thúc; không còn lượt mô phỏng đang chạy ở lần kiểm tra chốt. Lần cập nhật nhật ký này không khởi động tối ưu, không sửa controller/simulator/reward, không xuất notebook và không thao tác nộp Kaggle. Người thực hiện tiếp tục tự làm các bước Kaggle khi có ứng viên cụ thể.

Nếu tiếp tục, ưu tiên cơ chế tiết kiệm energy/carbon có tác động thật, thiết kế trước gate và chạy đủ chu kỳ nạp/hồi/hoàn trả. Không lặp nguyên nhánh đã trượt dưới tên mới, không hạ gate để xuất bản. Hướng áp suất mới chỉ đang được xem xét, chưa triển khai. Các phân tích planner tiếp chỉ có lý do khi chứng minh được tiềm năng năng lượng lớn hơn trong bài toán cụ thể.

Chỉ mục bổ sung: experiments/2026-12-10-v26-research.md; experiments/2026-12-10-v27-research.md; experiments/2026-12-10-v28-research.md; experiments/evidence/v26-resume-20261210/; v26-aligned-stress-20261210/; v27-aligned-development-20261210/; v27-filtered-mass-20261210/; v27-filtered-mass-stress-20261210/; v27-adaptive-weather-20261210/; v27-rapid-filtered-20261210/; v27-rapid-filtered-additional-20261210/; v28-rolling-guard-20261210/; v28-preparation-diagnosis-20261210/; v28-gain-anchor-20261210/; v28-oracle-clone-fixed-20261210/; v28-oracle-headroom-20261210/; toàn bộ hồ sơ v29 nêu tại Mốc40–42. Các chỉ mục là đường dẫn repo local, chưa phải artifact đã upload Drive.

# **10\. TIẾP TỤC TỐI ƯU SAU KHI MỞ LẠI GOAL NGÀY 10/12/2026**

Người thực hiện đã mở lại mục tiêu Public dưới 0.0095 sau lần cập nhật Mốc33–43. Các đoạn tạm dừng ở phần7/9 là trạng thái lịch sử; goal hiện đang hoạt động. Public tốt nhất vẫn0.01028, notebook22 giữ nguyên. Những kết quả dưới đây không tạo chứng nhận điểm ẩn hoặc notebook nộp mới.

## **Mốc 44 (10/12): PressureFrontier không vượt bước sàng lọc**

Giả thuyết: áp suất đang được chọn để đáp ứng phòng cần lưu lượng lớn nhất, khiến lưu lượng tối thiểu ở các phòng khác cũng tăng. Bản thử giữ action AlignedBand gốc trong tập chọn, thêm áp suất200Pa và0.25/0.5625 lần áp suất yêu cầu cho sáu nhiệt độ cấp. Giữ nguyên band, observer và proxy COP3; so chi phí với cùng cách tính trộn khí vật lý. Ba test qua về chế độ tắt/action/model, cost không tăng và bounds, dự báo phân bổ khớp phương trình của command sau reset bơm.

Replay đủ5train×8640 bước xác nhận toàn bộ action reference khớp; command thử không đi vào lịch sử observer đối chứng. Proxy chi phí phân bổ giảm tổng0.4287%, dưới gate2% đã đặt. Các mức giảm theo Fairbanks/Phoenix/Singapore/Denver/Atlanta là0.7296%,0.08447%,0.000304%,0.12775%,0.03390%. Không chạy rollout reward nhánh này. Đây là proxy của tập phân bổ đã thử, không phải tiết kiệm score thực hoặc cận vật lý cho mọi cách điều khiển áp suất. Bằng chứng: experiments/evidence/v30-pressure-frontier-20261210/{replay\_protocol,replay\_report}.json.

## **Mốc 45 (10/12): Hai cách sưởi muộn giảm score nhưng đều trượt tiện nghi**

Chẩn đoán AlignedBand train cho thấy một giờ trước mở cửa chiếm18.70% energy/carbon ở Fairbanks và33.99% ở Denver. Vì bộ profile oracle trước chỉ thử sưởi sớm1.5/2 giờ, khai báo đồng thời hai phương án mới: giữ floor đêm đến0.5 giờ trước mở cửa rồi lên target cũ; hoặc ramp trong một giờ đến đúng target chuẩn bị cũ. Chỉ dùng pha lịch đã quan sát, không đổi cooling, floor đêm, band khi có người hay dùng planner. Ba test hành vi qua; kỳ vọng test được sửa khi phát hiện đang so cooling ramp ở hai thời điểm khác nhau và nhầm clamp chuẩn bị với band riêng lúc có người.

Bốn rollout16 ngày4608 bước, seed42, trên Fairbanks1/Denver2 hoàn tất và qua kiểm tra raw/source/đầu vào ngoại sinh/reward. Dời đến0.5 giờ: Fairbanks0.04874234596→0.04761824702, giảm2.3062%; Denver0.00485864182→0.00460173278, giảm5.2877%; mean panel giảm2.5765%. Ramp1 giờ: Fairbanks→0.04742933234, giảm2.6938%; Denver→0.00452825140, giảm6.8001%; mean panel giảm3.0660%.

Cả hai vượt gate score2% nhưng trượt gate tiện nghi0.00002/cặp. Comfort Fairbanks tăng0.000355775 và0.000385678; Denver ramp cũng tăng0.0000370644, còn phương án0.5 giờ chỉ tăng0.0000000952. Các cơ chế đều hoạt động qua12 ngày chuẩn bị, gồm hồi nhiệt sau hai cuối tuần. Không profile nào được chọn, không trộn profile tốt nhất theo từng cặp sau khi thấy kết quả, không chạy train tháng hoặc export.

Soi dữ liệu phòng cho thấy thiếu nhiệt lớn sau cuối tuần: tại opening2304, max deficit sau action đầu là8.614K/8.303K. Những phòng lỗi đã lạnh khoảng274–286K ngay trước giai đoạn chuẩn bị; một phần comfort loss còn kéo dài ngoài giờ đầu mở cửa. Hạ chi phí chuẩn bị không đủ nếu phải trả lại bằng tiện nghi hoặc nhiệt khối về sau. Bằng chứng: experiments/evidence/v30-heating-late-half-hour-20261210/; v30-heating-ramp-one-hour-20261210/; v30-heating-queue-20261210/screen\_panel\_decision.json; v30-heating-timing-20261210/cold\_comfort\_diagnosis.json.

## **Mốc 46 (10/12): Nhận biết phòng trống từ tín hiệu nhiệt chưa đủ tin cậy**

Giả thuyết: nhiệt do người có thể để lại dấu vết trong residual, giúp nhận biết phòng còn trống khi tổng count tòa nhà dương. Thử logistic có regularization với nhiệt độ phòng, residual và tham số chỉ đến hạn ởt−2, giờ và tổng count; không dùng room/scenario ID, lệnh/thời tiết tương lai hoặc occupancy thật làm feature. Đối chứng chỉ dùng giờ và tổng count. Occupancy từng phòng từ hai audit Fairbanks/Phoenix đã xác minh chỉ là nhãn supervised offline; hai ca cùng một hình học đã biết.

Fit ngày0–13, bỏ ngày14, calibration15–19, bỏ ngày20, test21–29. Có114777 hàng fit,54405 calibration, loại thời điểm cả tòa nhà vắng hoặc ngoài comfort. Ngưỡng chỉ được chọn từ calibration với precision phòng trống≥99.5%, tỷ lệ nhận nhầm phòng có người≤0.1%, ít nhất100 kết luận. Test còn yêu cầu recall≥20%, đủ100 kết luận/5 ngày và precision ngày xấu nhất≥98%.

Cả logistic tín hiệu nhiệt lẫn đối chứng giờ/count không tìm được ngưỡng calibration hợp lệ, phải từ chối toàn bộ nên trượt coverage. Chưa có bộ nhận biết phòng trống đủ điều kiện điều khiển; không xuất weights triển khai hoặc chạy HVAC theo nhãn thật. Kết quả chỉ bác bỏ các model này, không chứng minh mọi cách ước lượng occupancy đều bất khả thi. Hai test qua về chống đọc tương lai và xử lý xác suất bằng nhau. Đã ghi erratum: lời mô tả protocol ban đầu ghi75W/người, trong khi mặc định simulator là70W; classifier không dùng hằng số W/người nên không đổi phép tính hay kết quả. Bằng chứng: experiments/evidence/v30-zone-vacancy-signal-20261210/{protocol,report,interpretation\_erratum}.json.

## **Mốc 47 (10/12): Đo cơ hội trước khi tạo thêm biến thể nhỏ**

Xét giả thuyết chỉ sưởi muộn ở phòng vốn đã ấm, định nghĩa ban đầu cách lower comfort không quá một độ rộng band. Trên trajectory AlignedBand, phần coil duty chuẩn bị của nhóm này chỉ chiếm0.4226% tổng coil ở Fairbanks và6.0460% ở Denver. Đây là ngân sách nhiệt hiện có, chưa trừ rebound/fan/tương tác khối nhiệt, không phải cận tối ưu toàn cục. Chưa viết controller guarded mới từ phần tiết kiệm lạnh nhỏ này.

Đếm cơ hội nạp lạnh miễn phí trong3 giờ trước mở cửa, với maxOAT24 giờ đã qua\>upper comfort+3K và OAT hiện tại\<lower comfort−0.3K: không có bước đủ điều kiện ở Fairbanks/Phoenix/Singapore/Denver, chỉ72 bước ở Atlanta. Chưa viết policy hoặc gọi đó là tiết kiệm. Lần khám phá đầu gặp slice lịch sử rỗng trước288 mẫu, đã sửa điều kiện đủ24 giờ quá khứ; không đổi simulator. Bằng chứng: experiments/evidence/v30-heating-timing-20261210/warm\_guard\_energy\_budget.json và v30-free-cooling-diagnosis-20261210/report.json.

## **Mốc 48 (10/12): Dùng trạng thái thật để đo cơ hội phân bổ một bước**

Tạo phép chẩn đoán đặc quyền offline tại20 gốc cố định quanh hai đợt hồi nhiệt Fairbanks. Root luôn theo AlignedBand đã xác minh; clone/RNG giữ cùng trạng thái. Một nhánh tắt HVAC cung cấp nhiệt độ cuối bước nếu không điều hòa; kết hợp đáp ứng baseline để ước lượng gain hiệu dụng. Dùng nhiệt độ phòng thật hiện tại và thử gain0.8/1/1.2 trong allocator, rồi chấm command bằng simulator thật. Action oracle không đi vào lịch sử controller gốc; phép thử này không thể đưa vào bản nộp vì có đầu vào đặc quyền và kết quả tương lai của bước.

Đủ60 nhánh một bước; raw/action/source/đầu vào ngoại sinh/reward và lựa chọn oracle được kiểm tra lại độc lập. Baseline ở toàn20 gốc khớp reference. Chọn sau khi chấm trong baseline và các nhánh không tăng actual comfort tại từng gốc chỉ giảm tổng loss mẫu2.1799%, dưới gate nghiên cứu5%. Tám mẫu ngoài comfort giảm4.6043%;12 mẫu trong comfort giảm0.9363%. Không phải điểm tháng, mức giảm có thể triển khai hoặc cận vật lý toàn cục; nhiệt khối cuối bước chưa bằng nhau, sai khác mean khoảng−0.0103 đến+0.0061K.

Kiểm tra riêng model gain danh định trên action gain1 cho RMSE đáp ứng0.0220K, P95 0.0153K. Số RMSE gộp0.544K ở biên nhận đầu có cả các gain bị cố tình nhân0.8/1.2; không dùng nó để nói model danh định sai0.544K. Đã tách trong response\_error\_decomposition.json, giữ nguyên reward/gate. Một test chứng minh khi đưa lại now/free/gain gốc, helper tái tạo đúng command cuối sau reset bơm mà không sửa theta/history. Kết quả chưa ủng hộ đầu tư tiếp vào chính họ phân bổ một bước này để lấy mức giảm lớn; không loại trừ chiến lược dài hạn khác. Bằng chứng: experiments/evidence/v30-exact-allocation-headroom-20261210/{protocol,report,independent\_verification,response\_error\_decomposition}.json.

# **11\. TRẠNG THÁI SAU VÒNG THỬ NGHIỆM NÀY**

Goal tối ưu vẫn đang hoạt động. Public đã xác nhận vẫn0.01028; chưa đủ bằng chứng đảm bảo đợt tới dưới0.0095. Không có ứng viên mới đạt trọn các gate để xuất notebook; final combined/development giảm10% vẫn chưa đạt. Tất cả lượt mô phỏng nêu tại Mốc44–48 đã kết thúc, không có Public hoặc submission mới. Giữ nguyên simulator/reward chính thức và notebook22; không tải solution ngoài hoặc thao tác Kaggle thay người thực hiện.

Hồ sơ mới và quyết định âm được lưu trong experiments/2026-12-10-v30-research.md, experiments/results\_log.md và các thư mục bằng chứng nêu trên để tránh lặp lại cùng nhánh dưới tên khác. Bước tiếp phải tìm cơ chế tạo mức giảm energy/carbon đủ lớn, có bằng chứng trước khi chạy dài; không lấy cải thiện proxy, RMSE hay oracle một bước làm bảo đảm Public.

# **12\. THỬ NGHIỆM KẾT HỢP ĐANG CHẠY**

## **Mốc 49 (10/12): JointEnergy được khóa trước khi đo toàn panel**

Giả thuyết mới là các lợi ích nhỏ ở những pha vận hành khác nhau có thể cộng hưởng khi chạy vòng kín. JointEnergy kết hợp AlignedBand, CalibratedMargin, ramp sưởi1 giờ, PressureFrontier và rút grace vacancy từ12 xuống3 bước quan sát count0. Grace3 được chọn từ train, nơi ngày có người có count dương sau1–2 bước; chưa xem đó là bảo đảm cho building ít người hoặc arrival trễ. Ngân sách energy/carbon gốc ở các bước zero-count3–11 tương đương1.1292% score Fairbanks,0.4790% Singapore,0.3201% Atlanta,0% Phoenix/Denver; chưa trừ rebound và không phải lợi ích đã đo.

Giữ nguyên kết luận thất bại của từng standalone tại các mốc trước. Protocol kết hợp mới dùng tổng reward chính thức làm tiêu chí chính vì đó là mục tiêu cuộc thi; comfort vẫn có trọng số0.6 và penalty không chặn, được báo riêng ở từng cặp. Không gọi các comfort gate cũ thành đạt. Không cộng các tỷ lệ riêng lẻ thành điểm kỳ vọng. Bù lại, giả thuyết nguồn mới phải giảm ít nhất5% trên toàn5train, thắng ít nhất4/5, không cặp nào xấu quá5%, bỏ bất kỳ một cặp vẫn cải thiện; sau đó còn full30ngày, stress nhiệt dung và arrival thưa trước development. Final development vẫn phải giảm10%, thắng8/10, worst regression≤3% và LOO tốt trước khi xem xét export.

Ba test composition qua: tắt toàn bộ khớp AlignedBand qua đổi lịch/vacancy; bật riêng từng cơ chế khớp đúng policy gốc; kết hợp giữ đúng command thực trong history, observation và bounds. Test ban đầu không kích hoạt heating vì nhiệt độ giả luôn đã đủ ấm trước mở cửa; sửa dữ liệu test có phòng lạnh, không sửa policy để ép counter tăng. Mã và protocol đã khóa trước khi khởi chạy năm screen16ngày4608bước, seed42, cùng5train pairs và đối chứng v22/AlignedBand đúng prefix. Hiện đang chạy, chưa có score kết luận. Tối đa3 worker, guard đĩa8GiB, không tự export hoặc nộp Kaggle.

Bằng chứng: smart\_buildings/learning/joint\_energy\_policy.py; tests/test\_joint\_energy.py; experiments/evidence/v31-joint-candidate-20261210/{protocol,jobs,status,vacancy\_grace\_budget}.json. Khi các worker kết thúc, finisher chỉ kiểm tra kết quả; không tự chạy train tháng nếu chưa đạt. Goal vẫn hoạt động, Public vẫn0.01028 và mục tiêu dưới0.0095 chưa được xác nhận.

# **13\. KẾT QUẢ JOINTENERGY VÀ ĐỐI CHỨNG CHỈ TẮT PRESSUREFRONTIER**

## **Mốc 50 (10/12): Đủ5ca16ngày của bản kết hợp ban đầu vẫn trượt5%**

Cả5episode4608bước, seed42, đã hoàn tất và được kiểm tra độc lập lại raw trajectory, metadata, source, đầu vào ngoại sinh và reward float32. Mean v22 0.01533553914→JointEnergy có PressureFrontier0.01507335512, giảm1.70965%, thắng5/5; worst LOO mean delta−0.000186367. Mức giảm vẫn dưới cổng5% đã khóa, nên không chạy train tháng, stress/development hoặc export cấu hình này.

| Ca train16ngày | v22 | Joint có pressure | Giảm score |
| ----- | ----- | ----- | ----- |
| Fairbanks1 | 0.049391684 | 0.048922956 | 0.9490% |
| Phoenix5 | 0.013588107 | 0.013456352 | 0.9696% |
| Singapore1 | 0.004452936 | 0.004378036 | 1.6820% |
| Denver2 | 0.005057641 | 0.004492188 | 11.1802% |
| Atlanta6 | 0.004187327 | 0.004117244 | 1.6737% |

Fairbanks tăng comfort loss0.00305918 so với v22 và score xấu hơn AlignedBand0.3705%, làm mất phần lớn lợi ích năng lượng. Không lấy việc thắng5/5 hoặc Denver giảm11.18% để thay cổng mean. Bằng chứng: experiments/evidence/v31-joint-candidate-20261210/{assessment,decision,independent\_verification}.json.

## **Mốc 51 (10/12): Tắt duy nhất PressureFrontier giúp ca lạnh qua sàng lọc**

Replay đúng toàn4608action của bản joint lạnh cho thấy1711AHU-step được đổi bởi PressureFrontier,1472 trong comfort có count dương. Khoảng17.499/19.203 tổng comfort-loss có trọng số nằm trên1015bước có lựa chọn pressure khác. Đây là tương quan; chưa tự quy toàn bộ loss cho pressure. Sai số one-step đến hạn2call có RMSE0.09225K ở room-step đổi pressure,0.05019K ở nhóm không đổi; bias predicted-minus-actual đều âm. Không diễn giải nhầm thành model dự báo ấm hơn thực tế.

Đã khóa protocol đối chứng chỉ đổi pressure\_frontier=True→False, giữ nguyên toàn bộ source, margin, ramp1giờ, grace3, simulator/reward và các cổng5%whole-panel/10%development. Cold prescreen còn yêu cầu giảm ít nhất5%vs v22 và tốt hơn bản có pressure trước khi chạy4ca còn lại. Không chọn policy khác nhau theo từng scenario. Controller chờ slot CPU trống sau khi dispatcher cũ đã khởi chạy hết job pending, giữ tối đa3simulation worker và không restart mù output dở.

Ca Fairbanks16ngày hoàn tất: v22 0.04939168371→joint không pressure0.04663904510, giảm5.57308%; so với joint có pressure0.04892295552, tốt hơn4.66838%. Comfort loss thấp hơn v22 0.000263113. So với AlignedBand, score tốt hơn4.31514% nhưng comfort tăng0.000405761; ghi cả hai mốc để không che đánh đổi. Raw/source/metadata/đầu vào ngoại sinh/reward đã kiểm tra lại và chỉ có một option khác. Cold prescreen đạt, chưa phải whole-panel đạt. Bốn ca còn lại đang được đo cùng flagFalse; chưa chạy train tháng hoặc xuất notebook.

Bằng chứng: experiments/evidence/v31-joint-candidate-20261210/{pressure\_mechanism\_diagnosis,one\_step\_residual\_diagnosis}.json; experiments/evidence/v32-joint-without-pressure-20261210/{protocol,cold\_assessment,cold\_independent\_verification,status}.json. Stress plan đã gắn8config trước kết quả whole panel:4nhiệt dung0.5x/1.5x và4arrival thưa1người/zone với seed1729/2026. Chỉ chạy sau khi screen và fulltrain đạt; dùng baseline v22 mới đúng4608bước, không gán baseline2880bước cũ thành16ngày. Đây vẫn là stress trên mô hình đã biết, không phải test ẩn.

## **Mốc 52 (10/12): Lõi standalone khớp action trên Python3.13 và NumPy2.1**

Đã tạo code preview lõi controller bằng thứ tự lớp phụ thuộc, bỏ import repo và kiểm tra AST chỉ dùng stdlib/NumPy. Python3.13.15/NumPy2.1.3 tái tạo chính xác13824action đã lưu của3ca có pressure (Fairbanks/Phoenix/Singapore16ngày) và4608action ca lạnh không pressure; reset tái tạo đúng288bước đầu từng profile. Hash source lõi giống hệt giữa hai giá trị flag. Reference được tạo dưới Python3.12/NumPy2.0.2.

Đây là kiểm tra action replay/khởi tạo/reset của lõi, chưa phải SDK/RPC/container Kaggle hoặc điểm chấm; không xuất notebook và không đảo kết luận gate. Bằng chứng: scripts/check\_joint\_core\_runtime.py và experiments/evidence/v32-joint-without-pressure-20261210/runtime\_{with,without}\_pressure\_numpy21.json. Goal vẫn hoạt động; Public xác nhận vẫn0.01028, chưa đủ bằng chứng bảo đảm dưới0.0095.

# **14\. KẾT LUẬN TOÀN PANEL V32 VÀ PHÉP THỬ VACANCY PHI TUYẾN**

## **Mốc 53 (10/12): V32 đủ 5 ca vẫn thiếu cổng giảm 5%**

Cả 5 ca 16 ngày, mỗi ca 4608 bước, đã hoàn tất. Kiểm tra độc lập lại raw trajectory, hash source/metadata, đầu vào ngoại sinh và tái dựng reward float32 khớp toàn bộ score và comfort delta. Mean v22 0.0153355391413 → JointEnergy không PressureFrontier 0.0146148331510, giảm 4.6995804%, thắng 5/5, worst leave-one-out mean delta −0.000212722837. Vẫn dưới cổng 5% đã khóa trước khi chạy; không làm tròn thành đạt, không hạ ngưỡng hoặc chọn cấu hình theo từng ca. Không chạy train tháng, stress/development hay xuất notebook cấu hình này.

| Ca 16 ngày | Score không pressure | Giảm so với v22 |
| ----- | ----- | ----- |
| Fairbanks1 | 0.046639045102 | 5.573081% |
| Phoenix5 | 0.013438809167 | 1.098742% |
| Singapore1 | 0.004377966240 | 1.683605% |
| Denver2 | 0.004498367359 | 11.057998% |
| Atlanta6 | 0.004119977887 | 1.608411% |

Comfort tốt hơn v22 ở cả 5 ca, nhưng xấu hơn AlignedBand ở cả 5 ca. Mean weighted comfort/energy/carbon của v22 là 0.000344205795 / 0.006613308485 / 0.008378024869; của candidate là 0.000237865723 / 0.006391406894 / 0.007985560526. Mean comfort Aligned là 0.000145762789. Đây là cải thiện đo thật trên prefix train, chưa phải kết quả development hoặc Public. Toàn bộ worker V32 đã kết thúc bình thường. Bằng chứng: experiments/evidence/v32-joint-without-pressure-20261210/{assessment,decision,independent\_verification}.json và experiments/2026-12-10-v32-research.md.

## **Mốc 54 (10/12): MLP nhận biết phòng trống không qua sàng lọc**

Khóa trước một phép thử offline mới: tanh MLP 20→24→12→1, seed42, BCE \+ L2=0.001, L-BFGS-B tối đa 300 vòng, không tìm hyperparameter. Giữ 15 feature nhân quả cũ, thêm 5 residual/power feature trừ median giữa các phòng cùng thời điểm. Từ chối phân loại mọi phòng nếu tổng số người vừa tăng ở t, t−1 hoặc t−2; các dòng bị chặn vẫn nằm trong mẫu số recall. Chỉ bản có guard được xét đạt; bản không guard cùng trọng số là đối chứng chẩn đoán. Không đưa room/building/weather ID, dữ liệu tương lai, trạng thái thật hoặc nhãn occupancy vào feature.

Dùng lại audit building1 Fairbanks/Phoenix đã từng xem, không phải holdout độc lập: fit ngày 0–13, purge14, calibration15–19, purge20, test21–29. Nhãn số người từng phòng chỉ dùng giám sát/đánh giá offline. Calibration vẫn đòi precision≥99.5%, false-empty trên occupied≤0.1%, ít nhất 100 phân loại và xử lý ties đúng. Mỗi weather test còn đòi recall≥20%, ít nhất 100 phân loại trên ≥5 ngày, worst-day precision≥98%.

Bốn test qua, gồm hai test mới kiểm tra gradient bằng sai phân hữu hạn và chứng minh spatial feature/arrival guard không đọc tương lai. Train 114777 dòng, calibration 54405 dòng. Optimizer chạm 300 vòng chưa hội tụ, loss0.4142887301, gradient infinity norm0.0015237354. Cả bản guarded và unguarded không có threshold calibration hợp lệ, nên threshold1.000000001 khiến từ chối phân loại toàn bộ và trượt coverage. Precision calibration tốt nhất khi đòi ít nhất100 phân loại chỉ85.8995% không guard,91.1111% có guard, vẫn dưới99.5%. Guard chặn15912/36270 dòng Fairbanks và15717/36270 dòng Phoenix; không bỏ các dòng này khỏi mẫu số để làm đẹp recall.

Checkpoint/hash/đầu vào và mọi threshold/test metric được kiểm tra lại độc lập. Giữ kết luận thất bại của chính cấu hình/ngân sách này; không kéo dài optimizer, đổi kiến trúc hoặc hạ threshold sau khi xem kết quả. Vì fit chưa hội tụ, không kết luận mọi model nhận biết phòng trống đều bất khả thi. Không có rollout điều khiển, triển khai trọng số hoặc mức tiết kiệm reward mới. Bằng chứng: scripts/diagnose\_zone\_vacancy\_mlp.py, tests/test\_zone\_vacancy\_mlp.py, experiments/evidence/v33-zone-vacancy-mlp-20261210/{protocol,report,independent\_verification}.json, experiments/2026-12-10-v33-research.md.

Goal tối ưu tiếp tục hoạt động. Public đã xác nhận vẫn 0.01028; chưa đủ bằng chứng bảo đảm đợt tới dưới 0.0095. Chưa có ứng viên mới đạt toàn bộ cổng để xuất notebook. Giữ nguyên simulator/reward chính thức và notebook22; không thao tác Kaggle thay người thực hiện.

# **15\. SOI CHI PHÍ CÒN LẠI TRƯỚC KHI MỞ ROLLOUT MỚI**

## **Mốc 55 (đêm 10–11/12): Đối chiếu allocator với reward thật**

Đã kiểm tra lại hai audit v22 đủ8640 bước Fairbanks/Phoenix, source/hash/metadata/raw và tổng chi tiết reward. Nếu chỉ dùng giả định occupancy đều giữa39 phòng để so đơn vị, slope comfort nhỏ là0.003076923/K. Proxy electricity/heat sau nhân slope tương đương5.1282e−7 / 3.0769e−7 reward/W. Hệ số electricity thật Fairbanks5.1800–5.6325e−7, Phoenix5.5561–5.9743e−7; gas thật Fairbanks2.6800–2.8566e−7. Proxy vẫn là heuristic, thiếu occupancy từng phòng và khác penalty khi lệch trên5K; chưa thấy lỗi cost lệch cả bậc độ lớn. COP3→3.5 và tinh lưới cấp đã được thử trước, lợi ích rất nhỏ nên không lặp lại.

Phân chia chi phí theo comfort/count/soon: Fairbanks74.5517% ở comfort với count quan sát dương,3.1767% ở comfort với count0,18.1878% ngoài comfort nhưng cờ soon1giờ bật,4.0839% khi cả hai cờ tắt; Phoenix lần lượt80.3463%,0.7648%,10.4986%,8.3903%. Đây là nhóm quan sát, không phải phân rã nguyên nhân: chuẩn bị3giờ có phần nằm ngoài cờ soon1giờ. Count0 từ sensor trễ không chứng minh occupancy của reward cùng bước bằng0. Metadata không có key normalization riêng cho num\_occupants; controller đang đúng với default mean0/std1. Lệnh khám phá truy cập thẳng key đó gặp KeyError; chỉ sửa cách đọc chẩn đoán, không sửa simulator hoặc controller. Bằng chứng: scripts/audit\_allocation\_objective.py và experiments/evidence/v34-allocation-objective-20261210/report.json.

## **Mốc 56 (11/12): Xả nhiệt bằng khí trời không đủ ngân sách sàng lọc**

Khóa trước phép đo khác active cold storage: có thể xả nhiệt khi phòng nóng hơn ngoài trời, dù ngoài trời còn cao hơn comfort upper. Rule chỉ dùng hiện tại/quá khứ: có đủ288 quan sát, maxOAT24giờ qua\>comfortUpper+3K, comfort false, count quan sát0, AHU baseline tắt, comfortLower+0.5≤OAT≤305K và có phòng\>comfortUpper+0.5 đồng thời\>OAT+1K. Command giả định:200Pa,100% khí trời, supply305K, damper mở hết ở phòng đủ điều kiện và sàn0.1 ở phòng khác, shared cap20m³/s, không reheat/bơm. Với OAT≤305K không yêu cầu máy nén.

Gate khóa trước là ít nhất72AHU-step và ngân sách lạc quan≥2%score ở ít nhất một trong hai pair audit. Fairbanks0. Phoenix562AHU-step chỉ trên ngày6/14, chia142/151/151/118 ở bốn AHU. Tổng nhiệt lấy ra giả định1256.200574kWh, quạt thêm98.634954kWh; ngân sách score0.0002159707511, tương đương1.4988983% của reference0.014408632463, vẫn dưới2%. Không tạo policy, mở rollout hoặc hạ ngưỡng sau kết quả.

Đây không phải tiết kiệm đã đo hay cận trên toàn cục: ngân sách giả sử nhiệt lấy ra thay cho compressor/COP3.5 về sau, trừ quạt nhưng chưa mô phỏng thay đổi nhiệt độ, rebound hoặc nhiệt khối cuối. Các bước reference không có điện dùng hệ số giá lớn nhất từng đo để ước tính rộng tay; không chứng minh đó là cận mọi mức giá chưa thấy. Một test qua về tính nhân quả, đủ24giờ và các điều kiện loại occupied/AHU/OAT. Kiểm tra độc lập cả562 command float32 khớp phương trình participant: coil0, supply bằng OAT, thermal rate khớp. Không action nào đi vào simulator hay history controller. Bằng chứng: experiments/evidence/v34-free-air-purge-20261210/{protocol,report,independent\_verification}.json; scripts/diagnose\_free\_air\_purge\_opportunity.py; tests/test\_free\_air\_purge\_opportunity.py.

## **Mốc 57 (11/12): Đo phần thông gió tối thiểu trước khi cân nhắc pulse sưởi**

Pulse0.5K với nước310K và prototype cũ tăng/giảm nước350K đã thất bại. Để xem stable350K có đáng thử lại pulse chọn lọc không, đo gross heat dùng cho khí ngoài trời ở các room-call occupied chạm damper tối thiểu trên baseline lạnh:25164room-call trong11007AHU-call,25149room-call có nhiệt độ≥294K. Giá trị0.0007984320952 tương đương1.7784781%scorev22 lạnh, chưa trừ airflow thay thế hoặc heat trả lại qua tường/khối nhiệt. Đây là chẩn đoán rộng tay dùng nhiệt độ thật offline, không phải tiết kiệm thực tế hoặc cận mọi chiến lược pulse. Phép đo thăm dò không có gate chọn trước; không gán gate ngược sau kết quả, không tạo candidate hoặc rollout pulse mới. Bằng chứng: experiments/evidence/v34-heating-pulse-budget-20261210/report.json.

Goal vẫn hoạt động. Public xác nhận vẫn0.01028; chưa đủ bằng chứng bảo đảm đợt tới dưới0.0095, chưa có notebook mới đạt toàn bộ cổng. Giữ nguyên simulator/reward và notebook22; không thao tác Kaggle. Phần chi phí lớn còn lại nằm ở coil khi có người/hồi nhiệt và compressor khi có người. Hướng nghiên cứu tiếp theo cần kiểm tra liệu dữ liệu baseline điều khiển vòng kín có thiếu kích thích để nhận dạng model nhiệt dài hạn hay không; phép thử nhánh kích thích có kiểm soát chưa được thiết kế/chạy/chấm ở V34, không được ghi như một kết quả đã có.

# **16\. KÍCH THÍCH CÓ KIỂM SOÁT VÀ TÁCH HAI ĐƯỜNG CẤP NHIỆT**

## **Mốc 58 (11/12): Khóa phép thử nhận dạng đáp ứng HVAC bằng nhánh ghép cặp**

Giả thuyết mới: dữ liệu do controller vòng kín tạo có thể thiếu kích thích độc lập để nhận dạng đáp ứng nhiệt dài hạn. Dùng reference AlignedBand building1/Fairbanks1, seed42; fit tại bước564/852/1140, kiểm tra tại2292/4308. Các điểm kiểm tra nằm ngoài fit theo thời gian nhưng đã từng được soi ở chẩn đoán trước, không gọi là holdout chưa từng xem hoặc building mới. Mỗi origin clone hai nhánh cùng trạng thái/RNG, replay38 command gốc. Chỉ nhánh excited giảm van reheat theo PRBS0.25/1.0 trong12call đầu, giữ2call mỗi phần tử, seed1729+origin; mọi lệnh khác kể cả pump giữ nguyên. Không action thay thế nào đi vào history controller gốc.

Model gồm ba mode positive ổn định với time constant2/12/72call, ridge1e−4, fit riêng từng phòng bằng NNLS chỉ trên3origin đầu. So ARX gốc đóng băng theta tại từng origin. Heat forcing được suy ra từ command, water sensor và room start/end sensor đã đến hạn; target36 bước cần thêm2call để sensor đến hạn. Không đọc true room/fabric temperature hoặc occupancy từng phòng để fit. Tuy nhiên command baseline tương lai được replay và heat forcing tương lai chỉ biết sau khi quan sát, nên đây là phép thử đáp ứng có điều kiện offline, không phải dự báo tuyệt đối có thể triển khai.

Gate khóa trước: testRMSE≤0.3K, absP95≤0.6K, worst-roomP95≤1.1K, giảmRMSE≥20%vs ARX, và≥80%phòng tại mỗi origin có peakresponse≥0.25K. Hai test qua: impulse bank nhân quả/giảm dần và NNLS khôi phục model ổn định đã biết, dự đoán một chuỗi kích thích mới. Không tìm hyperparameter. Các model/gate cũ vẫn giữ kết luận thất bại. Bằng chứng: experiments/evidence/v35-controlled-excitation-20261211/protocol.json; scripts/identify\_excited\_thermal\_response.py; tests/test\_excited\_thermal\_response.py.

## **Mốc 59 (11/12): V35 đủ dữ liệu nhưng model mới trượt mạnh sau cuối tuần**

Hoàn tất4309rootstep và10nhánh×38step. Baseline branch khớp raw observation/action/reward gốc hoàn toàn; đầu vào ngoại sinh khớp ở mọi nhánh. Verifier độc lập replay4309action và theta tại origin, kiểm tra source/raw/hash, đúng chỉ thay van12call đầu, reward float32, heat/response sensor đến hạn, fit chỉ trên train và mọi metric/gate. NNLSKKT violation lớn nhất1.19e−12.

| Origin | Split | RMSE mới K | RMSE ARX K |
| ----- | ----- | ----- | ----- |
| 564 | fit | 0.29299 | 0.81013 |
| 852 | fit | 0.40835 | 0.94109 |
| 1140 | fit | 0.42978 | 1.06546 |
| 2292 | test | 3.75336 | 1.29527 |
| 4308 | test | 3.76178 | 1.44461 |

Test pooledRMSE3.7575685K vs ARX1.3719715K, xấu hơn173.88%; absP957.4847436K, worst-roomP9530.8001139K. ARX cũng không đạt0.3K. Tất cả origin có100%phòng peakresponse≥0.25K, nhưng điều này không chứng minh từng input nhiệt riêng đã được kích thích đủ. Giữ thất bại; không đổi time constant/ridge/độ sâu pulse/origin/gate và không chạy controller/model này để lấy score. Bằng chứng: v35-controlled-excitation-20261211/{assessment,completion,independent\_verification}.json; experiments/2026-12-11-v35-research.md.

## **Mốc 60 (11/12): Tách lỗi ngoại suy và kiểm tra nhiệt suy ra từ sensor**

39/39designmatrix train có rank3, condition15.80–18.73; rank tốt không chứng minh model đúng vật lý. Ở VAV9, feature nhanh train lớn nhất0.4997, test17.9167/19.5611; feature chậm train0.0738, test2.0327/2.1822. Model ngoại suy hàng chục lần, dự đoán peak42.08/45.17K trong khi thực tế11.12/12.16K. RMSE lúc kích thích4.6951/4.8659K, lúc hồi phục3.1796/3.0640K; không chỉ sai phần đuôi decay. Đây là mô tả, chưa chứng minh nguyên nhân duy nhất.

Replay360row qua các hàm thiết bị trong môi trường cục bộ riêng, cùng command và room/water sensor đã đến hạn, không advance simulator hoặc tái tạo hidden field gốc. Netheat do controller suy ra lệch RMS11.7349W/phòng, max33.1513W. Có roundingrho\*cp1206 trong controller so với1.2×1006=1207.2 của thiết bị; sai khác khoảng0.1%, chưa phải lời giải thích cho tail30K. Lần chạy diagnostic đầu import nhầm utils.constants không có AIR\_DENSITY, đã dừng trước report; chỉ sửa import ở script diagnostic mới sang simulator.constants, giữ errorlog và chạy lại. Không sửa simulator/controller/worker V35. Bằng chứng: training\_design\_diagnosis.json, tail\_diagnosis.json, heat\_forcing\_device\_diagnosis.json và hai device\_diagnosis logs ở V35; scripts/diagnose\_excited\_heat\_forcing.py.

## **Mốc 61 (11/12): Tái dựng đúng hai đường cấp nhiệt khớp đến độ chính xác sensor**

Phép chẩn đoán V36 đầu dùng geometry/material thật và futureforcing/shuffle để tái dựng đáp ứng, nhưng gộp netheat vào diffuser map. PooledRMSE0.2992893K, max2.0156877K, trượt ngưỡng tái dựng0.05K đã khóa; giữ nguyên source/protocol/raw/report thất bại. Đọc đúng đường thực thi cho thấy apply\_thermal\_power\_zone trải nhiệt reheat đều lên CV trong phòng, còn air-side coupling áp dụng luồng khí qua diffuser. Giả định gộp hai nguồn trong diagnostic là sai. Không sửa physics/reward để làm nó khớp.

Tạo source/thư mục mới, chỉ sửa phép tái dựng thành hai source map: coil uniform và air diffuser, dùng rho\*cp chuẩn1207.2. Không fit hệ số hoặc đổi ngưỡng0.05K. Guard8GiB chặn lần launch đầu khi đĩa còn7.93GiB trước khi có worker/protocol; đã dọn khoảng128MiB bytecode .pyc tái tạo được của hai taskvenv, giữ source/package versions/raw và chạy worker với PYTHONDONTWRITEBYTECODE=1. Giữ nguyên guard8GiB. Receipt: v36-two-channel-spatial-20261211/environment\_management.json.

Tái dựng hai nguồn đúng có pooledRMSE0.0000162979K, max0.0000528432K trên cả5origin, qua0.05K. Verifier độc lập khớp source/protocol/result hashes, target sensor V35, tổng contribution và mọi metric. Áp1W bằng chính hàm apply\_thermal\_power\_zone ở39VAVs cho coil map khớp sensing-transpose chính xác, sai khác0. Nếu chỉ giữ contribution nguồn cùng phòng trong phân rã này, RMSE tại5origin lần lượt0.32727/0.39461/0.46871/0.55517/0.65372K. Đây là phân rã tuyến tính có điều kiện theo heat đã xảy ra; bỏ contribution khỏi tổng không phải một can thiệp command mới vì feedback tương lai sẽ đổi.

Impulse gain từ privategeometry cho coil/airratio min/median/max0.940004/0.953830/0.987592. Chỉ dùng để chẩn đoán, không chép hệ số từng phòng vào policy. Kết quả ủng hộ kiểm tra model nhân quả học riêng coil/air và ảnh hưởng phòng khác từ participant telemetry; chưa chứng minh đó là nguyên nhân duy nhất của mọi model fail. Phép tái dựng dùng geometry, futureforcing và future shuffle đặc quyền, tuyệt đối không gọi là predictor có thể triển khai, MPC hoặc scoregain. Bằng chứng: experiments/evidence/v36-spatial-response-20261211 và v36-two-channel-spatial-20261211/{protocol,report,independent\_verification,source\_gain\_diagnosis}.json; scripts/diagnose\_two\_channel\_spatial\_response.py; experiments/2026-12-11-v36-research.md.

Toàn bộ worker nêu trên đã kết thúc. Goal vẫn hoạt động; Public xác nhận vẫn0.01028, chưa đủ bằng chứng bảo đảm dưới0.0095 và chưa có notebook mới đủ điều kiện. Bước tiếp phải tạo observer nhân quả tách hai nguồn, kiểm tra sensor delay/history/parity và chất lượng dự đoán trước khi mở rollout reward. Giữ nguyên simulator/reward/notebook22, không thao tác Kaggle thay người thực hiện.

# **17\. KIỂM CHỨNG OBSERVER HỌC RIÊNG COIL VÀ LUỒNG KHÍ**

## **Mốc 62 (11/12): Prototype nhân quả và protocol khóa trước khi đo**

Tạo TwoSourceThermalObserver chỉ để quan sát, get\_action bị chặn. Model chỉ đọc metadata, sensor hiện tại/quá khứ và history command thực. Không chép hệ số gain privategeometry từ V36. Giữ nguyên helper vật lý cũ kể cả rounding1206 để tách riêng thay đổi nhận dạng. Phương trình sai phân dùng inertia, delta netheat, delta heatcontrast và drift; coilgain=bnet+bcontrast/2, airgain=bnet−bcontrast/2. Khởi tạo\[0.55,0.35,0,0\], covariance diag\[0.1,1,0.002,0.002\], forgetting0.998, innovation clip2K, sourcegains0.03–3. Công thức now/free/end giải riêng airterm implicit, cập nhật từ commandt−2 khi sensor đã đến hạn.

Bốn test qua: tắt flag khớp model gốc, phương trình nhiệt với unequalgains đúng, command gần nhất chưa được cập nhật tham số trước sensor maturity2call, gains dương/trong biên và reset trở lại bằng nhau. Test delay ban đầu dùng thuộc tính valve\_indices không có ở baseobserver; đã sửa riêng fixture thành zone reheat\_idx trước khi khóa protocol, không sửa logic observer.

Đo trên full reference AlignedBand building1/Fairbanks1, chỉ replay actualcommands gốc, không advance simulator hoặc lấy proposed action. Bỏ2016call đầu khi tính metric; còn8639endprediction có đủ extra sensor row. Onlineadaptation luôn chỉ dùng dữ liệu đã đến. Gate đặt trước: recovery endRMSE giảm≥10%, P95≤0.3K và không tệ hơn gốc, worst-roomP95≤0.6K,≥1000samples,≥80%room có≥20samples; all/occupied now/endRMSE không xấu quá5%. Recovery là2h trước opening đã quan sát trong quá khứ, comfortfalse và command reheat thật đang hoạt động ở phòng đó. Đây vẫn là train đã từng xem, không gọi là holdout độc lập. Bằng chứng: experiments/evidence/v37-two-source-observer-20261211/protocol.json; smart\_buildings/learning/two\_source\_thermal\_observer.py; scripts/evaluate\_two\_source\_observer.py; tests/test\_two\_source\_thermal\_observer.py.

## **Mốc 63 (11/12): Observer không đạt; hai nguồn nhiệt trong dữ liệu rất tương quan**

| Sau tuần đầu | EndRMSE gốc K | EndRMSE mới K |
| ----- | ----- | ----- |
| Toàn bộ | 0.06807983 | 0.06925886 |
| Comfort và count quan sát dương | 0.06317954 | 0.06383700 |
| Active heating recovery | 0.14244245 | 0.16589279 |

RecoveryRMSE xấu16.4630%, trượt gate giảm10%. RecoveryP950.251258→0.259983K, worst-roomP950.480728→0.575114K, nowRMSE0.066707→0.082904K. Có8940recoverysamples và100%roomcoverage nên không phải thiếu sample. Tắt flag khớp chính xác8639now/free/endprediction và theta gốc. Python3.12.14, NumPy2.0.2, SciPy1.16.3, Numba0.60.0, Pandas2.3.3, Gymnasium1.2.0 khớp reference. Verifier độc lập kiểmtra sources/raw/env/errorarrayhash, mọi metric/mask/gainratio và gatefail. Giữ thất bại, không chỉnh contrastcovariance/feature/gate trên trajectory này; không mở4pair tiếp theo, inverseallocator hay controlrollout cho model này.

Chẩn đoán sau kết quả, không refit: tương quan deltaCoil/deltaAir trong recovery từ−0.996750 đến−0.979190, median−0.987946;38/39room có\|correlation\|≥0.98. Final coil/airgainratio min/median/max0.917197/0.975363/2.313136, có phòng học sai xa. Dữ liệu này ủng hộ kiểmtra khả năng nhận dạng độc lập trước khi thêm tham số, không chứng minh nguyên nhân duy nhất và không phủ nhận kết quả vật lý V36. Bằng chứng: v37-two-source-observer-20261211/{report,independent\_verification,input\_correlation\_diagnosis,environment}.json và prediction\_errors.npz.

Tài nguyên: replay này chỉ đọc dữ liệu trong RAM, dự trù error/report≤16MiB và guardreport64MiB; guard8GiB vẫn giữ cho trajectory mô phỏng MỚI. uv cache prune \--offline không thấy cache hếtdùng, không xóa gì. pip cache purge sau đó xóa17file cache HTTP download khoảng35MB, wheelcache trống; packages/versions vẫn khớp reference, không xóa source, dependency đã cài hoặc dữ liệu thử nghiệm. Tiếp tục PYTHONDONTWRITEBYTECODE=1. Cache\_cleanup.json ghi rõ phạm vi.

Chưa có cải thiện reward hay Public mới, chưa xuất notebook. Public xác nhận vẫn0.01028, mục tiêu dưới0.0095 chưa được chứng minh. Goal vẫn hoạt động. Trước khi thêm một biến thể học tham số, hướng chẩn đoán đáng kiểmtra là ngân sách năng lượng tức thời khi giữ nguyên nhiệt độ cuối bước của từng phòng bằng cả hai source map thật, dùng các matched state V30 đã lưu. Đây mới là đề xuất, chưa chạy; nếu dùng truegeometry/futurefreestate thì chỉ là oracle offline, không predictor có thể nộp hoặc cận score tháng, và vẫn phải tính khoản nợ nhiệt khối cuối.

# **18\. PHÂN BỔ NĂNG LƯỢNG KHI GIỮ NGUYÊN NHIỆT ĐỘ PHÒNG**

## **Mốc 64 (11/12): Khóa phép đo headroom hai source map và nhiệt độ cuối bước cố định**

Tái sử dụng toàn20matched state V30 đã lưu: true start, no-HVAC end và baseline end temperatures cùng reference AlignedBand. Dùng privategeometry để dựng Bc=Q A⁻¹ P\_uniform, Ba=Q A⁻¹ P\_diffuser. Đây là đầu vào đặc quyền offline, không đưa vào controller. Khác probe trước dùng effective netgain và proxy allocator, phép thử này tối thiểu hóa năng lượng trực tiếp trong khi giữ target nhiệt độ cuối bước của từng phòng bằng baseline. Với flow f, coil cần thiết được giải từ coil=Bc⁻¹\[target−free−Ba·g·(supply−target)\].

Giữ nguyên topology/run, recirc, supplysetpoint, nước350K. Tốiưu39flow ở18mẫu bật đủ AHU;2mẫu tắt giữ nguyên. Ràng buộc gồm pressure200–2000Pa, damperfloor0.1, maxflow2m³/s mỗi VAV, sharedcap20m³/s, coil water/discharge caps, pressure-reset pump/valve trongbiên. Tính fan, COP máy nén và metering bằng end-return, điện bơm và boiler standingloss theo hệ số energy/carbon thật. Một SLSQP start tại baseline, tối đa150vòng, ftol1e−10; không multistart/tuning.

Gate khóa trước: baseline tái dựng energy trong2e−6, nextT trong0.0002K, hiệu chỉnh free do làm tròn≤0.001K; lệnhfloat32 phải giữ nextT≤0.0001K và energy không tăng. Cần≥8mẫu eligible,≥80%hội tụ và summed sampledtotalheadroom≥5%, phần comfort giữ theo baseline. Baseline fallback nếu candidate không hợp lệ. Hai test qua: nghịch đảo coil giữ cả hai nhiệt độ với crosscoupling; trên ví dụ synthetic có flow thừa, optimizer giảm energy\>5% mà vẫn giữ target/ràng buộc. Bằng chứng: experiments/evidence/v38-temperature-preserving-energy-20261211/protocol.json; scripts/probe\_temperature\_preserving\_energy.py; tests/test\_temperature\_preserving\_energy.py.

## **Mốc 65 (11/12): Headroom chỉ0.0436%, không mở nhánh mô phỏng tiếp**

Đủ20mẫu,18eligible,17/18hội tụ=94.4444%. Step2286 báo positive directional derivative for linesearch; vẫn ghi rõ và giữ phần cải thiện rất nhỏ đã kiểmtra feasible. Summed sampled hypotheticaltotalheadroom0.04357395%, thấp hơn nhiều so với5%; mức giảm energy lớn nhất từng mẫu chỉ0.16594%. Không hạ ngưỡng, chạy multistart hoặc mở fresh simulator branch cho cùng không gian flow này.

Baseline energy reconstruction error lớn nhất3.05592e−8, nextT error0.000082438K, free-rounding adjustment0.000092707K. Commandfloat32 được nhận có geometry-temperature error≤0.000000774K. Verifier độc lập dựng lại cả hai source matrices, kiểmtra source/input/candidatehash, actionbounds và việc giữ topology/SAT/recirc/watertarget. Cả20cặp baseline/candidate được replay qua hàm VAV/AHU/waterpump/boiler thật trong môi trường riêng ở cùng input, không advance thermal field. Device-based headroom0.04357511%, sai khác next-roomT lớn nhất0.000001276K. Gate5% vẫn thất bại. Bằng chứng: v38-temperature-preserving-energy-20261211/{report,independent\_verification}.json, candidate\_commands.npz; scripts/verify\_temperature\_preserving\_energy.py; experiments/2026-12-11-v38-research.md.

Đây là headroom số cục bộ với một localoptimizer và giữ cố định run/recirc/SAT, không phải tốiưu toàn cục hoặc chứng minh mọi controller không thể tốt hơn. Nhiệt khối cuối bước chưa được cân bằng dù mean roomtemperatures trùng nhau. Không có reward mới từ một trajectory mô phỏng, scoretháng hoặc Public. Phép đại số/device-method chỉ đọc dữ liệu cũ, ghi≤16MiB theo reportguard64MiB; không có official simulator trajectory mới và guard8GiB cho các lượt đó giữ nguyên. Tất cả source cũ, simulator/reward và notebook22 không đổi.

Hướng tiếp cần xét quỹ đạo nhiệt nhiều bước, thay vì thêm một allocator tức thời tại cùng nhiệt độ. Một việc chuẩn bị có thể hữu ích là bộ đánh giá nhánh phảnfactual từ origin đã lưu, không cần replay lại mọi ngày trước đó: đóng vòng coil/air từ command mới và water tank mô phỏng, chỉ dùng futurebaseline tape bên trong ENVIRONMENT; policy chỉ thấy sensor trễ và telemetry hiện tại. Trước khi dùng nó để thử cơ chế mới phải kiểmtra endogenous response trên V35multistep và V30onestep đã có. Hạ tầng này mới là đề xuất, chưa được triển khai hoặc chứng nhận ở V38; không được gọi là model có thể nộp.

Goal tiếp tục hoạt động. Public xác nhận vẫn0.01028; mục tiêu dưới0.0095 chưa được chứng minh, chưa xuất notebook mới. Không thao tác Kaggle thay người thực hiện.

# **19\. KIỂM CHỨNG MÔI TRƯỜNG NHÁNH NHIỆT NỘI SINH (V39)**

## **Mốc 66 (11/12): Tự tính đáp ứng của lệnh mới, không dùng nhiệt tương lai của nhánh mới**

Sau V38 không đạt ngưỡng headroom, tạo bộ đánh giá chênh lệch trạng thái ở một origin đã lưu. Tách coil trải đều và air qua diffuser; giải phản hồi air implicit, thermal mass và cùng hoán vị convection. Coil/air mới tính bằng hàm thiết bị thật từ command, nhiệt độ phòng hiện tại và nước nóng tự tiến triển. Future baseline tape chỉ nằm trong ENVIRONMENT để triệt tiêu ngoại lực; geometry và tape đặc quyền không được đưa cho policy. Future candidate sensors chỉ được đọc làm nhãn chấm sau khi sinh xong toàn bộ trạng thái.

Protocol khóa trước khi chạy: toàn bộ 5 origin V35 × 36 bước và 20 origin V30 × 3 command một bước; RMSE nhiệt độ ≤ 0.001 K, max error ≤ 0.005 K, max water error ≤ 0.001 K. Kết quả: pooled RMSE 0.0000108261 K, max 0.0000304067 K, water error 0 K; qua ngưỡng gốc ở cả 65 trường hợp. Sai số, hashes, counts và metric được kiểm tra độc lập. Ở cả 5 nhánh, sensor phòng của observation kế tiếp vẫn khớp baseline chính xác dù command đầu đã đổi; các sensor đến hạn sau đó tái dựng có normalized float32 error tối đa 0.000006080. Giữ đúng độ trễ hai call.

Đây là kiểm chứng trạng thái ở các trường hợp đã lưu, không phải predictor có thể nộp. Nước khớp trong chế độ được ghi không chứng minh mọi chế độ tích trữ nhiệt của tank. Chưa kiểm chứng hoàn trả nhiệt qua đêm hoặc geometry/weather mới. Bằng chứng: experiments/evidence/v39-endogenous-difference-20261211/{protocol,report,metric\_verification,sensor\_delay\_verification}.json; scripts/validate\_endogenous\_difference\_branch.py.

## **Mốc 67 (11/12): Tái dựng reward bằng đường chấm chính thức**

Protocol riêng khóa trước phép đo: rebuild tất cả 8640 dòng audit V22 phải chính xác; sai số component ở baseline/candidate ≤ 0.00001, total RMSE candidate ≤ 0.000002. Occupancy từng phòng lấy từ audit vật lý đã lưu, chỉ để ENVIRONMENT chấm, không cấp cho controller. Config/physics và các input ngoại sinh khớp reference; quá trình occupancy không phụ thuộc HVAC.

Đọc source xác nhận reward\_info bắt đầu tại thời điểm KẾT THÚC command và chạy đến interval kế tiếp. Comfort window và OAT khi metering cũng ở cuối command; compressor dùng return-room temperature cuối bước. Phải dùng đúng thời điểm này khi so sánh dịch nhiệt theo thời gian. Không sửa reward hoặc simulator.

| Kiểm tra | Kết quả |
| ----- | ----- |
| 8640 dòng audit × 4 component, dùng power/trueT/count gốc và official reward | Khớp chính xác tất cả |
| 180 baseline rows, actual device methods | Max component error 0.000000119209 |
| 240 candidate rows, state và water nội sinh | Max component error 0.000006109476 |
| Candidate total RMSE | 0.000000521546; qua ngưỡng gốc |

Metric/hash/source verifier qua. Bước rebuild 8640 dòng dùng power đã ghi để kiểm chứng reward, không phải rollout thiết bị mới cả tháng. Các candidate là nhánh V35/V30 cũ được tái tạo để kiểm tra hạ tầng, chưa phải cải thiện điểm. Bằng chứng: experiments/evidence/v39-difference-reward-20261211/{protocol,report,metric\_verification}.json, reward\_errors.npz; scripts/validate\_difference\_branch\_reward.py.

## **Mốc 68 (11/12): Phạm vi sensor controller và giới hạn trước khi thử nhiều bước dài**

Protocol độc lập replay 8640 calls với 3 AlignedBandPolicy mới: observation gốc; hoặc thay các field không cần bằng \-1234 và \+1234. Giữ 129/352 field: sensor phòng trễ, waterT, OAT, zone comfort windows, clock/comfort flags và global count. Cả 3 instance khớp chính xác toàn bộ continuous/discrete command reference; 223 field còn lại không ảnh hưởng trong trajectory/code đã đóng băng này. Toàn vector phải finite vì controller gốc có guard isfinite. Source inspection và parity này không chứng nhận policy mới thêm input hoặc full observation API chung.

Tất cả ba worker đã kết thúc. Chỉ đọc dữ liệu cũ, chạy đại số/device methods trong môi trường riêng; output ≤16 MiB theo report guard 64 MiB. Không tạo official simulation trajectory mới; guard 8 GiB cho các lượt đó giữ nguyên, dung lượng hiện khoảng 40 GiB. Dùng PYTHONDONTWRITEBYTECODE=1. Không đổi source cũ, simulator/reward hoặc notebook22; không thao tác Kaggle.

Việc tiếp theo: dựng wrapper giữ đúng sensor delay/phạm vi đầu vào đã kiểm tra, đối chiếu baseline và nhánh ≥24 giờ với official simulator thật trước khi dùng nó đo lợi ích tích trữ nhiệt hay đổi lịch. 36 bước chưa chứng minh hoàn trả nhiệt qua đêm. Không lặp lại không gian V37/V38 đã fail, không hạ các ngưỡng sàng lọc/development. Bằng chứng: experiments/evidence/v39-observation-scope-20261211; scripts/verify\_aligned\_observation\_scope.py; experiments/2026-12-11-v39-research.md.

Goal tiếp tục hoạt động. Public xác nhận vẫn 0.01028, chưa chứng minh dưới 0.0095, chưa có notebook mới đủ điều kiện. V39 là tiến bộ về môi trường kiểm thử, chưa phải score gain.

# **20\. HOÀN TẤT KIỂM CHỨNG NHÁNH 24 GIỜ VÀ SOI TARGET SƯỞI**

## **Mốc 69 (11/12): Tạm dừng đúng yêu cầu rồi tiếp tục phần V40 còn thiếu**

Đã dừng worker bằng SIGTERM khi người thực hiện tạm dừng goal; session kết thúc mã143. Lưu pause\_checkpoint, raw và kết quả origin564. Khi được bật lại, xác nhận PID cũ không còn, source/protocol và hashes origin564 nguyên vẹn. Archive baseline852 có đủ289observations/288commands/rewards, khớp reference chính xác. Khóa hashes các file giữ lại trong resume\_manifest.json.

Không có checkpoint RAM của root nên script resume riêng replay853rootstep; bỏ qua origin564 và baseline852 đã hoàn tất, chỉ sinh nhánh modified-feedback852 còn thiếu. Không sửa script/protocol/gate gốc, không ghi đè raw giữ lại. Hai unit test kiểm tra sensor kế tiếp dùng START delta, physical field dùng END delta, nước mới tự tiến triển và zero delta giữ nguyên bit sensor. Bằng chứng: scripts/matched\_difference\_environment.py, scripts/resume\_long\_difference\_branches.py; experiments/evidence/v40-long-difference-20261211/{pause\_checkpoint,resume\_manifest}.json.

## **Mốc 70 (11/12): Cả hai nhánh24h qua ngưỡng gốc, gồm thermal mass và phản hồi controller**

Origin564 và852 đều có baseline commands/observations/reward khớp reference chính xác; root cũng khớp, per-room occupancy trong từng bước hai nhánh thực khớp audit. Tổng1152actualbranchsteps và853rootsteps mỗi lượt replayroot. Candidate PRBS valve chỉ12call đầu; sau đó controller phản hồi sensor và actualcommandhistory của chính nhánh. Chỉ ENVIRONMENT thấy geometry, baseline future tape và occupancylabels.

| Metric | Origin564 | Origin852 |
| ----- | ----- | ----- |
| Fixed-command room RMSE K | 0.00000877975 | 0.00000876259 |
| Fixed-command room max K | 0.0000156975 | 0.0000157268 |
| Feedback room max K | 0.0000935900 | 0.000219589 |
| Feedback meanloss error | 0.00000000175916 | 0.00000000121589 |
| Fixed terminal mass difference max K | 0.0000000567642 | 0.0000000692861 |

Nước khớp ở các chế độ350K đã ghi; không chứng nhận arbitrary tankstorage. Feedback không có discrete command mismatch; continuous maxdifference0.000142992/0.000164092. Cả fixed và feedback gates gốc đều qua. Verifier độc lập kiểm nguồn/file giữ lại/rawhash/metric. Đây là kiểm chứng môi trường nhánh trên knowncoldgeometry, chưa phải scoregain, predictor có thể nộp hay qualification cho geometry/weather khác. Bằng chứng: v40-long-difference-20261211/{report,independent\_verification}.json và archives từng origin; experiments/2026-12-11-v40-research.md.

## **Mốc 71 (11/12): Giả thuyết sai target riêng từng phòng không xảy ra trên reference này**

Source có target sưởi chung nên nghi ngờ target chuẩn bị khác occupied band riêng mà controller đã từng thấy. Diagnostic khóa trước: replay8640commands không đổi, capture allocatorlower và so chỉ với occupiedwindow đã quan sát trong quá khứ. Gate cần≥72roomcalls lệch≥0.25K ở≥5rooms, không dùng futurelabels.

8640continuous/discrete actions exact. Có9828knownpreparationroomcalls; tất cả actualtarget và desiredobservedtarget đều294.1K. Zero difference, zero significantcall/room, trượt coveragegate. Independent source/rawhash/shape/difference verification qua. Không tạo targetoffsetpolicy hoặc rewardrollout; không coi offset trong testfixture là lỗi thật ở các phòng train này. Bằng chứng: experiments/evidence/v41-preparation-offset-20261211; scripts/diagnose\_preparation\_zone\_offsets.py; experiments/2026-12-11-v41-research.md.

# **21\. THỬ TÍCH NHIỆT CUỐI BUỔI KHI NGOÀI TRỜI TƯƠNG ĐỐI ẤM (V42)**

## **Mốc 72 (11/12): Rule nhân quả và protocol khóa trước phép đo**

Tạo LateWarmStoragePolicy thử nâng heatinglower1K bên trong comfortband trong tối đa2h trước closingphase đã quan sát ở ngày trước. Chỉ active khi occupied/nonvacant/nonpreparing, có288call OAT history, swing≥2K, OAT hiện tại≥trailingwarmquartile và thấp hơn globalcomfortlower4K. Target giới hạn bởi upperband; không forecast, scenario lookup, geometry hoặc roomoccupancylabels trong controller. Closingphase học từ comfortTrue→False đã xảy ra.

Hai test qua trước evaluation: disabled/unknownclosing khớp baseline; pastclosing/warmhistory kích hoạt đúng target trong band và reset xóa history. Private matched environment chạy16days4608steps trên knowncoldreference; cho charging14days đầu,2days cuối tắt nạp mới nhưng giữ evolvedstate và controllerhistory, cần≥24h sau lần charge cuối. Gate cố định: totalreward giảm≥2%, absolutecomfortincrease≤0.00002,≥72zonecalls trên≥3days, terminal room/masscolddebt không quá0.02K. Nếu fail thì dừng unchangedrule, không chỉnh tham số/gate. Nếu pass vẫn cần officialsimpairedscreen/fulltrain/stress/development/runtime trước export. Không tự động nộp.

Bằng chứng: smart\_buildings/learning/late\_warm\_storage\_policy.py, tests/test\_late\_warm\_storage.py, scripts/screen\_late\_warm\_storage.py; experiments/evidence/v42-late-warm-storage-20261211/protocol.json. Geometry/baselinefuturetape/roomcounts chỉ ở ENV; controller chỉ nhận current/lagged129participantfields.

## **Mốc 73 (11/12): Tích nhiệt không đạt, giữ nguyên thất bại và đã kiểm tra độc lập**

| Metric16days | Kết quả |
| ----- | ----- |
| Baseline modeledloss | 0.0487423459615 |
| Candidate modeledloss | 0.0489050456586 |
| Relative total reduction | −0.3337954%: loss xấu hơn |
| Absolute comfort increase | −0.000000615915: comfort tốt hơn rất ít |
| Activation | 1872zonecalls, chỉdays11/12, thiếu gate3days |
| Lastactivation→end | 997calls, khoảng83h; đã tính hoàn trả |
| Terminal room/mass minimum delta K | −0.001580619 / −0.020851786; mass trượt floor−0.02 |

Terminalair/massdeltaRMS0.03931377/0.08241985K, không reset trạng thái để làm đẹp kết quả. Score đã xấu độc lập với lỗi coverage/debt. Không promote/retune hoặc mở officialrollout. Independent verifier kiểm source/rawhash/bounds/float32reward/metrics, replay4608commands từ owncurrentrecordedsensors và xác nhận counter/gate. Lần ghi receipt đầu lỗi JSON vì numpy.bool\_; chuyển riêng receipt sang nativebool rồi chạy lại verifier; policy/protocol/result/gate không đổi. Giữ error/correction receipt. Hai patch note không khớp context nên không đổi file, sau đó ghi addendum đúng.

Newpolicy inputscope: toàn8640historicalcalls khi disabled khớp reference chính xác; khi enabled actions khớp giữa inputgốc và cả hai cách fill±1234 của223unusedfields. Trên full30day fixedtelemetry có5109zonecalls; đây không phải feedbackreward. Post-protocoldiagnosis14days:216latewindowcalls đã biết closing, tất cảcold/swing≥2K;48also warmquartile, cả48count dương và không vacant12calls, giải thích48×39=1872zonecalls. Không suy ra mọi dạng heatstorage đều không thể tốt hơn từ rule thất bại này.

Bằng chứng: v42-late-warm-storage-20261211/{report,independent\_verification,input\_scope\_verification,eligibility\_diagnosis,verifier\_serialization\_error}.json, trajectory.npz; scripts/verify\_late\_storage\_input\_scope.py; experiments/2026-12-11-v42-research.md. Tất cả worker đã kết thúc. Không đổi simulator/reward/notebook22 hoặc thao tác Kaggle; giữ PYTHONDONTWRITEBYTECODE=1 và guard8GiB cho officialtrajectory mới.

Hướng khác có thể xét cold-debt-aware heatingpreparation nhưng giữ nightfloor15K gốc: thử triggered cũ đồng thời hạ floor30K nên failure đó chưa tách riêng earlyrecovery. Chưa chọn protocol hoặc implement cơ chế này ở V42, không cộng gain các thử nghiệm cũ để suy ra gain chung. Goal vẫn active; Public xác nhận0.01028, mục tiêu dưới0.0095 chưa được chứng minh, chưa có notebook mới đủ điều kiện.

# **22\. THỬ HỒI NHIỆT THEO THIẾU HỤT QUAN SÁT, GIỮ NIGHTFLOOR GỐC (V43)**

## **Mốc 74 (11/12): Tách riêng early recovery và khóa protocol trước khi đo**

Triggered-recovery cũ đồng thời tăng setback15K→30K và thêm hồi nhiệt sớm nên không tách được tác dụng riêng của hồi nhiệt khi giữ floor cũ. V43 thêm ColdDebtPreparationPolicy lên V32joint không pressurefrontier, giữ nguyên15Knightsetback, ramp1h, margin calibration, vacancygrace3, water350K và mọi option V32 khác. Không cộng phần trăm của các thành phần để suy ra gain chung.

Trong preparation3h đã suy ra từ schedule từng quan sát, nếu room có occupiedwindow đã thấy và sensor trễ hiện tại thấp hơn occupiedlower+margin trên4K, khởi tạo ramp tuyến tính từ nhiệt đã quan sát đến target ở opening. Chỉ nâng heatinglower, không thấp hơn parenttarget; coolingupper không đổi. Clear trajectory khi opening/kết thúc preparation/reset. Không privateT, geometry, futureweather hoặc occupancylabels trong policy.

Ba unit test qua trước freeze: disabled/unknownphase khớp oldjoint và giữ setback15K; coldroom có ramp đúng, không hạ parenttarget/không đổi upperband và clear ở opening; mildroom không trigger. Protocol privateENV16days4608steps; finalday tắt earlymodule mới, giữ evolvedstate và ordinaryjointfeedback. Bao gồm cả postweekend7/14 và≥24h hoàn trả sau mỗi lần. Gate bổ sung: giảm≥1%vsV32,≥5%vsV22, comfortincreasevsV32≤0.00002,≥72zonecalls và có đủdays7/14. Failure dừng unchanged3hramp/4Ktrigger; không chỉnh tham số theo kết quả. Gates5%wholepanel/10%development cũ giữ nguyên. Pass giả định vẫn cần officialpairedscreen/fulltrain/stress/runtime trước export.

Bằng chứng: smart\_buildings/learning/cold\_debt\_preparation\_policy.py; tests/test\_cold\_debt\_preparation.py; scripts/screen\_cold\_debt\_preparation.py; experiments/evidence/v43-cold-debt-preparation-20261211/protocol.json. Chỉ ENV thấy baselinefuturetape/geometry/roomcounts; policy nhận current/lagged129participantfields.

## **Mốc 75 (11/12): Coverage đủ nhưng tổng loss xấu hơn, không promote**

| Metric16days | Kết quả |
| ----- | ----- |
| Candidate modeledloss | 0.0470762722389 |
| Actual V32reference cùng prefix | 0.0466390451019 |
| Relative reductionvsV32 | −0.9374702%: loss xấu hơn |
| Actual V22reference cùng prefix | 0.0493916837058 |
| ReductionvsV22 | 4.6878569%, dưới gate5% |
| Weighted comfortdelta vsV32 | −0.000574626478 |
| Weighted energydelta / carbondelta | \+0.000278939110 / \+0.000732914561 |
| Total lossdelta | \+0.000437227137 |

12006earlyzonecalls trên days1/2/3/4/7/8/9/10/11/14, đủ hai weekendrecovery; không phải coveragefailure. Comfort cải thiện nhưng không bù chi phí energy/carbon. Firstweek meanloss xấu thêm0.000236459219; recoveryday7+24h tốt hơn0.000546206000; recoveryday14+24h xấu thêm0.006933872785. Final24h riêng tốt hơn cũng không xóa khoản phí trước đó. Không chọn riêng weekend/tail có lợi để promote, không retune threshold4K/ramp3h trên trajectory này.

Verifier độc lập khớp source/rawhash/bounds/float32reward/metric/counter/gate và replay toàn4608commands từ owncurrentrecordedsensors. Python/packages khớp actualreference. Disabledflag khớp chính xác cả4608V32commands. Enabledcommands khớp khi thay223unusedfields bằng cả−1234 và+1234 trên fixedtelemetry; đây không phải feedbackreward. Source nhập gián tiếp LateWarmStoragePolicy từ helper chỉ để lấy PermutationStream được đối chiếu frozenhash V42, class đó không được khởi tạo trong prescreen. Không sửa policy/protocol/physics/reward/gate sau freeze.

Terminalroom/massmindelta−1.82357/−2.63306K là so với Aligned, không phải V32. Không quy toàn bộ chênh lệch đó cho earlyrecovery mới. Privateprescreen có finaldaymoduleoff chưa chứng nhận một officialcontroller luôn bật. Giữ nguyên thất bại, không mở officialnewrollout/notebook/Kaggle action. Bằng chứng: v43-cold-debt-preparation-20261211/{report,input\_scope\_verification,independent\_verification}.json và trajectory.npz; scripts/verify\_cold\_debt\_prescreen.py; experiments/2026-12-11-v43-research.md.

Hướng tiếp cần đổi cơ chế, không chọn thêm threshold theo phase đã xem. V36 còn chỉ ra cross-roomresponse chưa được model ownroom giải thích; ExchangeThermalObserver cũ mô hình outsideexchange chứ chưa dùng động học sensor phòng khác. Cần rà các model đã thử và inputrank/conditioning trước khi tạo observer không gian participant-only. Chưa tạo/qualify model đó tại V43; privategeometry coefficient và futureforcing không được đưa vào policy.

Tất cả worker V43 đã kết thúc. Goal tiếp tục active; confirmedPublic0.01028, chưa chứng minh dưới0.0095, chưa có submission mới đủ điều kiện. Giữ tất cả các failedgates cũ, simulator/reward/notebook22 không đổi; PYTHONDONTWRITEBYTECODE=1 và guard8GiB tiếp tục áp dụng.

## **Mốc 76 (11/12) — Dữ liệu cũ chưa đủ để tách ảnh hưởng của van sưởi và van gió giữa 39 phòng**

V44 kiểm tra 108 bước tại ba thời điểm bắt đầu của tập huấn luyện V35 (564, 852 và 1140). Mỗi bước có 78 lệnh cho 39 phòng. Phép kiểm dùng chênh lệch giữa nhánh kích thích và nhánh đối chứng. Trước khi tính, đã ấn định ngưỡng giữ một hướng biến thiên là 0,1% giá trị kỳ dị lớn nhất sau khi chuẩn hóa từng cột. Để chuyển sang ước lượng riêng cả 78 tác động, cả ma trận lệnh và ma trận nguồn nhiệt đều phải đạt hạng hiệu dụng 78\.

Chỉ 36 trong 108 bước có lệnh khác đối chứng. Có 37 trong 39 van sưởi thay đổi, tạo ra 27 hướng độc lập theo ngưỡng đã chọn. Cả 39 van gió nhận lệnh giống đối chứng. Hai nguồn nhiệt thực tế có biến thiên ở đủ 78 cột nhưng chỉ đạt hạng hiệu dụng 46/78. Từ những dữ liệu này chưa thể phân biệt tác động của từng van gió lên các phòng.

Quyết định: dừng việc khớp mô hình đầy đủ trên bộ dữ liệu cũ. Thí nghiệm kế tiếp cần điều khiển van gió và van sưởi độc lập, rồi đo lại hạng ở cả lệnh và nguồn nhiệt. V44 chỉ kiểm tra đầu vào của tập huấn luyện, chưa chạy bộ điều khiển mới hay đo điểm mới. Điểm Public đã xác nhận vẫn là 0,01028. Mục tiêu dưới 0,0095 còn mở.

Bằng chứng tái lập nằm trong experiments/evidence/v44-spatial-input-rank-20261211, gồm protocol.json, audit.py và report.json.

## **Mốc 77 (11/12) — V45 tách độc lập 78 lệnh van trên simulator Fairbanks**

Ở mỗi thời điểm 216, 468 và 744, sao chép cùng một trạng thái và bộ sinh số ngẫu nhiên thành hai nhánh. Nhánh đối chứng giữ độ mở van sưởi 8% và van gió 30%. Trong 128 bước, nhánh thử thay đổi riêng từng van sưởi ±2 điểm phần trăm và từng van gió ±6 điểm phần trăm theo 78 cột Hadamard trực giao. Hai nhánh sau đó nhận cùng lệnh trong 32 bước và chạy thêm hai bước để nhận đủ nhiệt độ trễ. Cả hai giữ cùng lệnh thiết bị trung tâm (350 K, 20 bar cho nước nóng, 200 Pa, 305 K và tuần hoàn 70% cho dàn khí). Thời tiết, lịch và tín hiệu số người khớp với bản tham chiếu. Hai đoạn đầu dùng để học, đoạn thứ ba chấm riêng với chuỗi lệnh mới.

Cả hai đoạn huấn luyện đạt hạng 78/78 ở lệnh lẫn chênh lệch hai nguồn nhiệt. Tỷ số giá trị kỳ dị nhỏ nhất/lớn nhất của nguồn nhiệt là 0,638 và 0,609, vượt ngưỡng 0,001. Tính lại bằng các phương trình của thiết bị cho cùng hạng ở cả ba đoạn, sai khác lớn nhất của chênh lệch công suất dưới 0,00038 W. Vấn đề thiếu biến thiên độc lập của bộ V35 đã được xử lý trong chế độ thử này.

## **Mốc 78 (11/12) — Mức giảm sai số dự báo liên phòng chỉ đạt 0,277%**

Hai mô hình cùng dự báo chênh lệch nhiệt độ giữa hai nhánh, dùng hai nhiệt độ chênh lệch đã dự báo trước đó và chuỗi lệnh đã biết. Mô hình đơn giản dùng hai lệnh van của phòng đang xét. Mô hình mở rộng dùng toàn bộ 78 lệnh. Dự báo chạy liên tục 160 bước từ chênh lệch ban đầu bằng 0\. Nhiệt độ quan sát của đoạn chấm chỉ dùng để tính sai số.

| Chỉ số trên đoạn chấm 744 | Lệnh trong phòng | Lệnh của cả 39 phòng |
| ----- | ----- | ----- |
| RMSE (K) | 0,091971 | 0,091716 |
| Phân vị 95% sai số tuyệt đối (K) | 0,188185 | 0,187118 |
| Phân vị 95% ở phòng có sai số cao nhất (K) | 0,269565 | 0,285197 |

Cả 39 phòng có đáp ứng vượt 0,10 K. Mô hình liên phòng đạt các giới hạn sai số tuyệt đối nhưng chỉ giảm RMSE 0,277%, thấp hơn ngưỡng 10% đã chốt. Phép khớp độc lập bằng bình phương tối thiểu trên ma trận mở rộng tái lập cả hai chuỗi dự báo. Dừng mô hình V45 ở bước kiểm tra dự báo. Kết quả chỉ áp dụng cho chênh lệch giữa hai chuỗi lệnh quanh chế độ đang thử tại Fairbanks. Chưa đo lợi ích của bộ điều khiển hoặc điểm Public mới.

Bằng chứng tái lập nằm trong experiments/evidence/v45-orthogonal-spatial-20261211, gồm protocol.json, manifest.json, các cặp quỹ đạo, report.json, test\_predictions.npz và verification.json. Điểm Public đã xác nhận vẫn là 0,01028, mục tiêu dưới 0,0095 còn mở.

## **Mốc 79 (11/12) — V46 kiểm tra thời điểm đến đầu tiên trên cả năm cặp huấn luyện**

Giả thuyết là nếu ba phiên có người gần nhất đều bắt đầu muộn, bộ điều khiển có thể trì hoãn chuẩn bị buổi sáng. Quy tắc lấy độ trễ nhỏ nhất của ba phiên đã kết thúc, trừ dự phòng 10 phút, chỉ kích hoạt nếu còn ít nhất 15 phút. Ngày hoàn toàn vắng không cung cấp bằng chứng cho việc mọi người sẽ đến muộn ngày kế tiếp.

Trong 55 phiên mở cửa trọn vẹn của năm quỹ đạo V32, cảm biến tổng số người tăng sau 5 phút ở 45 phiên, sau 10 phút ở 6 phiên. Bốn phiên còn lại vắng suốt. Quy tắc không kích hoạt lần nào. Không có cửa sổ nào để kiểm tra tiết kiệm bằng cách trì hoãn. Dừng giả thuyết V46. Lượt đọc ban đầu gặp lỗi tên trường metadata. Đã đối chiếu qua đường dẫn quỹ đạo tham chiếu, xác nhận đúng tòa nhà, thời tiết, seed, mã băm và chuỗi cảm biến trước khi tính kết quả. Bằng chứng ở experiments/evidence/v46-arrival-timing-20261211.

## **Mốc 80 (11/12) — V47 thử nhắm dải tiện nghi ở thời điểm kết thúc lệnh**

Simulator chấm tiện nghi khi kết thúc lệnh 5 phút. V47 kiểm tra dùng dải nhiệt của chế độ kế tiếp ở đúng lệnh cuối trước chuyển lịch. Bộ điều khiển chỉ can thiệp khi đã từng quan sát giờ chuyển, hai nhịp đồng hồ liên tiếp đều đặn, tín hiệu lịch một giờ tới phù hợp và đã có dải nhiệt từng phòng. Khi phát hiện vắng người, bộ điều khiển giữ quy tắc vắng người hiện tại.

Chạy phản hồi trên simulator gốc cho Fairbanks trong 4.608 bước, seed 42, với V32 và V22 làm đối chứng. Tắt phần can thiệp mới trong 288 bước cuối để đo cả ảnh hưởng kéo dài. Điều kiện đặt trước gồm giảm ít nhất 1% tổng điểm so với V32, 5% so với V22, mức tăng điểm phạt tiện nghi có trọng số tối đa 0,00002, ít nhất ba lần đúng ở mỗi chiều chuyển lịch và không có lần sai. Mỗi lần can thiệp được đối chiếu với dải nhiệt mà hàm chấm điểm thực sự sử dụng. Thiết kế và mã băm ở experiments/evidence/v47-meter-transition-20261211.

# **Tiếp tục quá trình nghiên cứu và hoàn thiện notebook 23–25**

Phần bổ sung ngày 12/12/2026, tiếp sau Mốc 80\. Các mã V47–V114 dưới đây là mã thử nghiệm trong quá trình nghiên cứu, khác với số thứ tự notebook đem nộp. Những kết luận chưa đạt ở các mốc trước được giữ nguyên theo thời điểm ghi nhận.

## **Mốc 81 (11/12) — Kết quả V47 và các cơ hội tiết kiệm ban đầu**

Thử nhắm dải nhiệt ở cuối khoảng điều khiển của V47 đã hoàn tất trên Fairbanks trong 4.608 bước. Điểm local giảm từ 0,04663905 xuống 0,04651161, tương ứng 0,273% so với V32. Có 10 lần chuyển sang giờ làm việc và 9 lần chuyển sang ngoài giờ đúng lịch, không có lần nhận dạng sai. Tuy vậy, mức giảm chưa đạt ngưỡng 1% đã đặt cho thử nghiệm này nên chưa chọn làm bản mới.

V48 xét thay đổi tỷ lệ gió hồi khi vẫn giữ nhiệt độ gió cấp. V51 xét chuyển tiêu thụ sang giờ có giá hoặc phát thải thấp hơn. V53 xét bám sát biên nhiệt độ trong giờ có người. V55 xét đổi đồng thời nhiệt độ cấp và lưu lượng nhưng giữ cùng lượng nhiệt cấp cho phòng. Tiềm năng gộp trên các quỹ đạo đã xem lần lượt chỉ khoảng 0,254%, 0,406%, 0,579% và 0,185%, với giả định riêng của từng phép tính. Các mức này là chẩn đoán trên dữ liệu cũ và không cộng lại thành mức giảm của một bộ điều khiển.

Bằng chứng nằm trong các thư mục v47-meter-transition, v48-mixed-air-opportunity, v51-tariff-shift, v53-occupied-tracking và v55-equivalent-cooling của ngày 11/12.

## **Mốc 82 (11/12) — Nhiệt tiêu thụ ở phòng vắng chưa đồng nghĩa với tiết kiệm thực**

V49 cho thấy các phòng vắng lâu vẫn chiếm phần đáng kể trong năng lượng đang tiêu thụ. Sau đó V50 thử nới nhiệt riêng cho phòng vắng trong các nhánh mô phỏng có cùng điều kiện ngoại sinh. Mức cải thiện đạt khoảng 0,256% ở Fairbanks và 1,821% ở Phoenix, gộp khoảng 0,628%. Một phần tiết kiệm bị bù lại khi các phòng cần phục hồi nhiệt. Kết quả chưa đạt tiêu chí chọn hướng này.

V52 thử dùng sai số ở những buổi mở cửa trước để hiệu chỉnh buổi kế tiếp. Sai số dự báo gộp chỉ giảm khoảng 2,42% trên dữ liệu xét, chưa đủ để chọn phương án. Điều này dẫn đến việc tách rõ phục hồi sau một đêm ngắn với phục hồi sau cuối tuần, thay vì dùng chung một quy tắc.

## **Mốc 83 (11/12) — Giảm sưởi khi còn xa giờ mở và đo cả ngày làm việc sau đó**

V54 hạ thêm mức sưởi ngoài giờ khi còn nhiều thời gian trước lần mở cửa tiếp theo, rồi đưa mức nhiệt trở lại trước giai đoạn chuẩn bị. V56 kéo dài phép đo để tính cả những buổi có người sau kỳ nghỉ. Trong 5.184 bước ở ca lạnh đã xét, phương án này đạt 0,05058299 so với V32 là 0,05158151, giảm khoảng 1,936%. So với V22 trên cùng thời lượng, mức giảm khoảng 5,153%.

Phạt tiện nghi vẫn tăng khoảng 0,00037479 so với V32 dù tổng điểm tốt hơn. Vì vậy cần bổ sung hồi nhiệt có chọn lọc cho các phòng mất nhiệt nhiều, đồng thời giữ toàn bộ chi phí sáng hôm sau trong đánh giá. Không chỉ lấy mức giảm năng lượng của cuối tuần làm kết quả.

## **Mốc 84 (11/12) — Dùng mặt bằng để chọn phòng cần hồi nhiệt sớm**

V57 học dự báo mức thiếu nhiệt trước giờ mở từ lịch sử vận hành. V58 chỉ sưởi sớm một số phòng có rủi ro cao nhưng chưa tốt hơn V54 và còn tăng phạt tiện nghi. V59 bổ sung đặc trưng mặt bằng, như diện tích tương đối và mức tiếp xúc với bên ngoài. Khi kết hợp với thời gian vắng dài trong V60, ca lạnh 5.184 bước đạt 0,05006379, cải thiện 2,942% so với V32 và 1,026% so với V54.

V63 đo đủ tháng trên năm cặp huấn luyện. Điểm trung bình giảm từ 0,01473697 của V22 xuống 0,01399422, tương ứng 5,040%, thắng cả năm cặp. V65 mở rộng sang các ca thay đổi điều kiện và hai tòa nhà dùng để đánh giá phát triển. Mức giảm trên 10 ca phát triển là 6,287%, thắng 8/10, vẫn chưa đạt ngưỡng 10% của kế hoạch lúc đó.

V64 đối chiếu thêm với quy tắc đơn giản dựa trên mức thiếu nhiệt quan sát được. Ở ca lạnh đầu tiên, quy tắc đơn giản tạo cùng hành động với mô hình học. Vì vậy chưa thể quy toàn bộ lợi ích cho độ phức tạp của mô hình cây. Việc dùng mô hình vẫn cần được đánh giá bằng lệnh thực và tổng điểm trên nhiều mặt bằng.

## **Mốc 85 (11/12) — Các hướng tích nhiệt, tích lạnh chưa tạo lợi ích đủ lớn**

V61 thử suy hệ số đáp ứng nhiệt từ đặc trưng mặt bằng, giảm khoảng 14,79% sai số của đại lượng đang xét nhưng chưa đạt ngưỡng dự báo đã đặt. V62 thử tìm thời điểm dùng khí trời để tích lạnh, cơ hội quan sát được còn nhỏ. V66 xét khả năng chuyển tải sang lúc nhiệt độ ngoài trời thuận lợi hơn và cho tiềm năng lý thuyết khoảng 2,70%, nhưng còn giả định giữ nguyên tải và trạng thái phòng.

V67 đưa thêm giới hạn lượng lạnh có thể nạp và sử dụng, sau khi trừ chi phí nạp thì lợi ích ở ca Phoenix còn rất nhỏ. V70 thử tích nhiệt đồng bộ theo nhóm AHU để sau đó có thể nghỉ cả cụm, tiềm năng ròng trong chẩn đoán chỉ khoảng 0,104% điểm ca lạnh. Những kết quả này giúp loại các phương án có chi phí nạp lớn hoặc ít cơ hội sử dụng lượng nhiệt đã tích.

V71 cũng cho thấy không thể mặc định tắt sớm 30–60 phút cuối buổi. Nhiều phòng đang ở sát biên tiện nghi và trôi nhiệt nhanh khi ngừng cấp khí. Tham số end\_coast cũ không tác động tới dải riêng của phòng khi cảm biến setpoint hợp lệ, nên chỉ tăng tham số này cũng chưa thực hiện được một chính sách nghỉ cuối buổi.

## **Mốc 86 (11/12) — Dự báo chính xác hơn chưa đủ để thay bộ điều khiển**

V68–V69 thử hiệu chỉnh trạng thái trễ và dùng sai số vừa quan sát để bù dự báo. V72–V74 xét tương tác giữa các phòng, đáp ứng có nhớ của nguồn nhiệt và ảnh hưởng của các lệnh trước. V76 bổ sung nguồn nhiệt từ phòng lân cận, V77 đưa chuỗi lệnh dự kiến vào dự báo nhiều bước. Các mô hình có cải thiện ở một số cách chấm nhưng chưa thỏa đồng thời các yêu cầu ở đoạn chuyển chế độ và dữ liệu kiểm tra. Chưa chọn các mô hình này cho suy luận của notebook.

V75 rà lại đơn vị và hệ số của hàm chi phí phân phối tải. Đối chiếu đủ 43.200 lệnh cho thấy không có lỗi chuẩn hóa lớn đủ giải thích khoảng cách điểm còn thiếu. Số trường hợp có thể bỏ sưởi chỉ nhờ sửa cách định giá cận biên quá ít. Chuyển trọng tâm sang cách vận hành đầu buổi và lượng nhiệt chuẩn bị, thay vì tiếp tục đổi hệ số giá năng lượng nhỏ lẻ.

## **Mốc 87 (11/12) — Giữ dải làm mát trong lúc cảm biến đầu giờ chưa ghi nhận người**

Hai ca hồi quy trong bộ phát triển có liên quan đến việc chuyển sang dải nhiệt rộng quá sớm khi số người quan sát được còn bằng 0\. V78 bổ sung bảo vệ làm mát đầu buổi để hạn chế tình trạng này.

Sau khi đo và kiểm tra dữ liệu, mức giảm của V78 so với V22 là 5,023% trên tập huấn luyện, 6,171% trên nhóm thay đổi điều kiện và 6,743% trên 10 ca phát triển, thắng cả 10 ca phát triển. Ngưỡng phát triển 10% ban đầu vẫn chưa đạt. Kết quả này được giữ làm nền cho các thử nghiệm tiếp theo, chưa tự nó chứng minh điểm Kaggle dưới 0,0095.

## **Mốc 88 (11/12) — Mô hình học sai số có tiến bộ ở dự báo nhưng tác động điều khiển nhỏ**

V79 học phần sai số dự báo có xét lệnh điều khiển. Trên dữ liệu phát triển thông thường đã lưu, RMSE gộp giảm khoảng 30,85%. V80 kiểm tra tám thay đổi lệnh ở hai ca ấm, sai số dự báo đáp ứng giảm khoảng 15,12%. Đây là tiến bộ của mô hình dự báo trong phạm vi đã xét.

Khi dùng mô hình để chọn lệnh, V81 không tạo thêm cải thiện trên phép thử phản hồi 10 ngày. V83 hiệu chỉnh nhiệt độ đích chỉ giảm khoảng 0,030% tổng điểm, V85 tập trung vào giai đoạn chuyển chế độ giảm khoảng 0,085%, đều dưới ngưỡng 0,5% đã đặt cho lượt sàng này. V84 dùng để phân tích sai số theo giai đoạn, không tạo điểm điều khiển mới.

V82 cho thấy cửa sổ đưa nhiệt ngoài giờ trở lại mức cũ chỉ có tiềm năng nhỏ trên dữ liệu lạnh. V86 sửa dải nhiệt khi vắng ngắn nhưng khớp toàn bộ lệnh và điểm của phương án nền trên năm ca tháng, nên không có lợi ích thực từ thay đổi đó. V87 thử dự đoán nhu cầu tiện nghi theo phòng nhưng chưa vượt mô hình đối chứng đủ tốt. Không đưa các mô hình này vào bản nộp.

## **Mốc 89 (11/12) — Bảo vệ sưởi đầu giờ và bù tải theo phản hồi đã đến**

V88 phân tích phạt tiện nghi đầu buổi. V89 thử thêm bảo vệ sưởi khi cảm biến chưa ghi nhận người, giúp hai ca phát triển nhưng làm Fairbanks 1 xấu đi khoảng 0,166%. V91 yêu cầu tòa nhà từng có người trước đó để giới hạn bảo vệ, giảm hồi quy ở ca này xuống khoảng 0,109%. Ngưỡng chọn trên cả năm ca huấn luyện của từng phương án vẫn chưa đạt.

V90 tìm cơ hội giảm hai bước chờ sau khi mọi người rời đi nhưng không có lần kích hoạt phù hợp trên dữ liệu đang xét. V92 phân tích điểm theo giai đoạn và chỉ ra các khoản phạt đầu buổi đáng xem tiếp. V93 thử hoàn tất chuẩn bị sớm hơn một bước, mức giảm gộp ba ca tháng khoảng 0,073%, dưới ngưỡng 0,5%.

V94 học bù tải ở hai bước đầu từ sai số nhiệt độ đã đến sau độ trễ cảm biến. Ba ca tháng đều cải thiện, gộp khoảng 0,297%, vẫn dưới ngưỡng của thử nghiệm riêng. V95 mở rộng ý tưởng sang giai đoạn chuẩn bị. Đây là cơ sở để xây dựng phần bù theo từng giai đoạn cho notebook sau. Không cộng các tỷ lệ cải thiện riêng lẻ để suy ra hiệu quả của bản ghép.

## **Mốc 90 (11/12) — Ghép và bàn giao notebook 23**

Theo yêu cầu chọn một ứng viên có cơ sở để nộp sớm, notebook 23 ghép nền V78, phần bù tải đầu giờ V94 và bảo vệ sưởi có điều kiện V91. Trước khi bàn giao đã kiểm tra cấu trúc notebook, mã độc lập, kích thước lệnh, khởi tạo lại và lớp kết nối bộ chấm. Khi đó chưa đo đủ toàn bộ tập ca cho chính bản ghép, nên không coi các kết quả của từng thành phần là điểm của notebook 23\.

Tệp được bàn giao là notebooks/23\_candidate\_startup\_load.ipynb, nộp trên Kaggle với tên exp-quang-thermal-v23-startup-guard. Phần lời dẫn và chú thích được sửa cho rõ cách vận hành. Quang tự thực hiện nộp. Điểm Kaggle của bản này sau đó được xác nhận là 0,00965.

## **Mốc 91 (11/12) — Từ notebook 23 sang bản 24 ban đầu**

Thử thêm bù tải theo từng thời điểm chuẩn bị và đầu buổi. Mỗi dự báo chỉ được chấm khi phản hồi nhiệt độ tương ứng đã đến, lấy trung vị các buổi trước và giảm mức bù nếu các mẫu phân tán. Khi mới chỉ thêm phần này, hai ca đủ tháng so với notebook 23 chỉ cải thiện gộp khoảng 0,069%, nên chưa phải thay đổi lớn.

Một phương án điều khiển làm mát nhìn trước hai bước được thử trên lịch sử 7 ngày, có 185 lần xét nhưng không chọn lệnh mới lần nào, nên dừng. Sau đó bổ sung dự trữ lạnh cho vài buổi đầu chưa có đủ mẫu và học khoảng chờ đến khi cảm biến ghi nhận người. Bản kết hợp ban đầu cho cải thiện ở các ca đã so với notebook 23, với thời lượng riêng từ 7 đến 30 ngày.

Các tên submission24, submission25, submission27 và submission28 trong thư mục nghiên cứu là các nhánh ứng viên của quá trình này. Chúng không đồng nghĩa với các notebook 24 và 25 cuối cùng được chọn để nộp.

## **Mốc 92 (11/12) — Tạo môi trường local và chỉnh cách trình bày notebook**

Tạo môi trường .venv-final24 trên laptop với Python 3.12.14, NumPy 2.0.2, SciPy 1.16.3, Numba 0.60.0, pandas 2.3.3 và Gymnasium 1.2.0. Chạy mô phỏng gốc, giữ một luồng cho các thư viện tính toán và đối chiếu cùng seed, cùng trạng thái đầu và các tín hiệu ngoại sinh. Các lượt tháng có 8.640 bước.

Notebook được chia thành các mục về dữ liệu đầu vào, mô hình nhiệt, lịch vận hành, hồi nhiệt và kết nối Kaggle. Chú thích tiếng Việt giải thích lý do của từng phần. Việc chỉnh trình bày được đối chiếu với logic đang dùng, tránh làm thay đổi hành vi trong lúc sửa câu chữ.

Ở bước này, local V22 là đúng bộ điều khiển của notebook 22 dùng làm đối chứng. Điểm Kaggle 0,01028 của notebook 22 chỉ dùng làm mốc tham khảo để quy đổi, không thay thế điểm local của từng kịch bản.

## **Mốc 93 (11/12) — Rà thêm các hướng V96–V107 trước khi chốt 24**

V96 đổi tốc độ quên của mô hình cập nhật trực tuyến và V97 ổn định ma trận hiệp phương sai nhưng chưa cải thiện dự báo đủ dùng. V98 thay trọng số năng lượng làm tổng điểm xấu hơn. V99 thử chuẩn hóa theo quy mô, sau đó phát hiện cần tính cả số AHU; công thức đơn giản ban đầu bị loại, không suy rằng mọi cách chuẩn hóa đều sai.

V100 thử bốn cấu hình phối hợp thời gian chuẩn bị, lượng tích lạnh và mức giảm sưởi ngoài giờ. Cấu hình tốt nhất ở hai ca sàng chỉ cải thiện trung bình tương đối khoảng 0,221%, nên không chọn. V102 tăng làm mát đồng bộ 0,5 K và 1 K làm tổng điểm tăng khoảng 3,37% và 6,99%. V103 kết hợp hệ số nhiệt học theo diện tích với hệ số đang học riêng từng phòng chỉ cải thiện rất nhỏ. V104 đo lại các ca còn dùng kết quả của bản trước để thay bằng số đo đúng nguồn.

Hai hướng hữu ích hơn là V101 đổi hình dạng quỹ đạo làm mát để dồn phần lớn việc làm mát về cuối giai đoạn chuẩn bị, và V105–V106 tính lưu lượng sưởi theo ngưỡng riêng của mỗi phòng. V106 giữ cả phương án cũ và mới rồi chọn bằng cùng cách tính đáp ứng vật lý. V107 tiếp tục ước tính cơ hội khi nới lựa chọn nhiệt độ gió cấp trên các quỹ đạo đã lưu; chưa có bằng chứng lợi ích đủ lớn để đưa thành một thay đổi điều khiển mới.

## **Mốc 94 (11/12) — Chọn V108 làm notebook 24 final**

V108 kết hợp phân phối sưởi theo phòng của V106 với quỹ đạo làm mát của V101. Trên 10 ca phát triển đủ tháng với đúng cùng mã nguồn, điểm local trung bình là 0,00698461, so với V22 là 0,00760056, cải thiện 8,104%. Cả 10 ca và cả năm nhóm thời tiết đều tốt hơn V22. Đây là kết quả trên bộ phát triển đã dùng nhiều lần trong nghiên cứu.

Các hướng chạy sau không thay bản được chọn. V109 kéo dài sưởi dần từ một lên hai giờ làm ca lạnh xấu hơn. V110 điều chỉnh quỹ đạo làm mát theo lượng lạnh dự trữ còn lại thua V108 ở các ca nóng và nhiệt đới đã xét. V112 đổi đường sưởi một giờ sang dạng căn bậc hai làm Fairbanks 1 tăng tổng điểm khoảng 0,555%. V113 kiểm tra thêm tín hiệu lịch nhưng không có cơ hội kích hoạt phù hợp. V111 là lượt đo V108 đủ tháng để thay hết các hàng còn lấy từ bản khác.

Theo yêu cầu dừng tối ưu và lấy bản tốt nhất đang có, đã đưa đúng V108 vào notebooks/24\_submit\_adaptive\_opening.ipynb. Mã thực thi khớp bản đã đo, 6.048 lệnh trên lịch sử lạnh và nóng khớp sau đóng gói, phần thiết lập và kết nối bộ chấm giữ nguyên. Quang tự nộp notebook 24\.

## **Mốc 95 (11–12/12) — Dùng điểm thật để hiệu chỉnh dự đoán**

| Notebook | Điểm Public đã xác nhận |
| :---- | :---- |
| 22 | 0,01028 |
| 23 | 0,00965 |
| 24 final | 0,00958 |

Khi chưa có điểm 23, dự đoán bản 24 dựa vào điểm 22 và mức giảm trên bộ phát triển từng nghiêng về khoảng 0,00949. Sau khi có điểm thật 23 là 0,00965, các so sánh gần hơn cho dự đoán khoảng 0,00957–0,00958. Kết quả Kaggle 24 sau đó là 0,00958. Dự đoán cũ từ mốc 22 đã hơi lạc quan; mốc 23 gần bản đang xét hơn nên giúp hiệu chỉnh sát hơn.

Các con số local được so trên cùng ca và cùng thời lượng. Khi có cả ca 7, 14 và 30 ngày, không trộn các điểm thô thành một điểm mô phỏng chung. Điểm Public được ghi riêng, là kết quả thật của lần nộp trên Kaggle.

## **Mốc 96 (12/12) — Mở lại tối ưu và nghiên cứu nước nóng cùng thời điểm đóng cửa**

Sau khi có điểm 0,00958, yêu cầu mới là tìm bản cuối tốt nhất trong các hướng có cơ sở, không còn lấy 0,0095 làm điều kiện bắt buộc. Ban đầu chỉ nghiên cứu để bàn giao, sau đó tiếp tục triển khai và chạy trực tiếp trên laptop theo yêu cầu.

V114 rà lại 10 quỹ đạo của V108 và phát hiện một số ca giữ nước ở 350 K rất lâu dù nhu cầu sưởi thấp. Ở Phoenix 3, bơm không bật lần nào suốt tháng nhưng mục tiêu nước vẫn ở 350 K. Hạ nước khi tải thấp có thể giảm thất thoát qua bình, còn khi tải cao phải giữ đủ nhiệt để tránh tăng điện bơm hoặc thiếu công suất sưởi.

Cơ hội thứ hai là ngừng AHU và bơm đúng bước kết thúc giờ làm việc. Cờ lịch nhìn trước một giờ cùng nhịp lấy mẫu 5 phút cho phép nhận biết bước này. Cách này chỉ bỏ một bước ở ranh giới đóng cửa, khác với tắt sớm cả 30–60 phút đã xem trước đó. Mọi ảnh hưởng đến phục hồi ngày kế tiếp vẫn phải được tính trong lượt chạy đủ tháng.

## **Mốc 97 (12/12) — Kết quả chạy thực và hoàn thiện ba thay đổi cho notebook 25**

Bản trung gian điều chỉnh nước theo tải và nghỉ đúng bước đóng cửa đã chạy đủ 30 ngày trên 10 ca. Điểm trung bình giảm từ 0,00698461 xuống 0,00692413, cải thiện 0,866%, cả 10 ca đều tốt hơn notebook 24\.

Bổ sung điều chỉnh tỷ lệ gió ngoài khi gió ngoài mát hơn gió hồi và phần điện máy nén giảm đủ bù điện quạt thải tăng thêm. Ở Denver 6, phép chạy đủ tháng đạt 0,00300847 so với notebook 24 là 0,00319481, giảm 5,833%. Riêng thêm điều chỉnh gió ngoài giảm tiếp 1,437% so với bản trung gian, trong khi toàn bộ nhiệt độ phòng giữa hai bản khớp nhau.

Rà cuối kỳ cho thấy môi trường có thể cần một lệnh ở ranh giới kết thúc. Bản cuối giữ nhiệt dự phòng khi áp suất bơm cao, thay vì hạ nước cứng ở mọi ca. Fairbanks 8 vì vậy giảm 0,206% so với bản 24, thấp hơn mức 0,326% của bản trung gian nhưng giữ đủ nhiệt trong bình khi đang có tải sưởi cao.

## **Mốc 98 (12/12) — Kết quả bản 25, giới hạn dự đoán và bàn giao**

| Thời tiết | Local bản 24 | Local bản 25 | Mức giảm | Cơ sở kết quả 25 |
| :---- | :---- | :---- | :---- | :---- |
| Fairbanks 8 | 0,01991302 | 0,01987209 | 0,206% | Mô phỏng trực tiếp |
| Atlanta 8 | 0,00573529 | 0,00570067 | 0,604% | Mô phỏng trực tiếp |
| Denver 5 | 0,00426572 | 0,00414089 | 2,926% | Tính lại điện trên lịch sử đã đo |
| Singapore 6 | 0,00550305 | 0,00547906 | 0,436% | Tính lại điện trên lịch sử đã đo |
| Phoenix 3 | 0,00556793 | 0,00543653 | 2,360% | Tính lại điện trên lịch sử đã đo |
| Singapore 7 | 0,00526649 | 0,00523546 | 0,589% | Tính lại điện trên lịch sử đã đo |
| Atlanta 1 | 0,00401970 | 0,00396277 | 1,416% | Mô phỏng trực tiếp |
| Denver 6 | 0,00319481 | 0,00300847 | 5,833% | Khớp đủ 8.640 lệnh với lượt mô phỏng |
| Fairbanks 7 | 0,00707221 | 0,00704342 | 0,407% | Mô phỏng trực tiếp |
| Phoenix 4 | 0,00930791 | 0,00923799 | 0,751% | Mô phỏng trực tiếp |

Sáu ca có kết quả mô phỏng khớp với lệnh của bản cuối cải thiện trung bình 0,848%, từ 0,00820715 xuống 0,00813757. Bốn ca còn lại dùng lịch sử phòng của bản trung gian và tính lại điện quạt, máy nén khi chỉ lệnh tuần hoàn gió thay đổi. Gộp cả hai loại bằng chứng, điểm trung bình ước tính là 0,00691174, thấp hơn bản 24 khoảng 1,043%. Không gọi cả 10 hàng là 10 lượt mô phỏng độc lập của bản cuối.

Từ điểm Public 24 là 0,00958, quy đổi theo mức giảm tương đối cho khoảng 0,009480, theo mức giảm tuyệt đối cho khoảng 0,009507. Dự đoán trung tâm khoảng 0,00949, vùng tham khảo làm tròn 0,00948–0,00951. Đây là dự đoán thô trên bộ phát triển đã dùng trong nghiên cứu, chưa phải khoảng tin cậy hoặc điểm Kaggle đã có.

Tệp bàn giao là notebooks/25\_submit\_thermal\_control.ipynb, gồm 26 ô. Đã dọn các nhánh mã không dùng, gộp phần phân phối tải trùng nhau, sửa lời dẫn và mục lục tiếng Việt. Các ô điều khiển khớp mã thử nghiệm. Giao diện Policy đã được kiểm tra với 3.600 lệnh trên sáu mặt bằng và kiểm tra khởi tạo lại. Thiết lập nộp dùng dữ liệu Smart Buildings Competition, CPU và Internet tắt. Trên ảnh editor Quang gửi, notebook có tên exp-quang-thermal-control và các thiết lập này đã đúng.

Quang tự lưu phiên bản bằng Save & Run All và nộp Kaggle. Tại thời điểm cập nhật nhật ký chưa nhận được điểm Public của notebook 25\. Khi chia sẻ bài cho thầy, hướng dẫn giữ notebook riêng tư và thêm đúng tài khoản thầy với quyền xem. Chưa có xác nhận rằng đã cấp quyền hoặc hoàn tất chấm bản 25\.

Bằng chứng cho phần cuối nằm trong experiments/evidence/notebook25-20261212, gồm các lượt balanced, air, final, selection.json, report.json và contract.json. Báo cáo dễ đọc ở experiments/2026-12-12-notebook25-final.md. Nhật ký giữ nguyên các kết quả bị loại và các dự đoán trước đây để phản ánh đúng diễn biến nghiên cứu.