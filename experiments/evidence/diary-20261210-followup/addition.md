# 8. BỔ SUNG THỬ NGHIỆM SAU LẦN CHỐT TRƯỚC NGÀY 10/12/2026

Sau lần cập nhật đến Mốc 32, mình đã tiếp tục tối ưu theo yêu cầu, hoàn tất các lượt chạy và chẩn đoán dưới đây, rồi tạm dừng theo yêu cầu mới. Phần 7 ghi trạng thái của lần chốt trước trong cùng ngày; các kết quả và trạng thái tại phần 8–9 này thay thế những nhận định “đang chạy”, “chưa đủ tháng” hoặc “chưa triển khai” tương ứng. Toàn bộ số mới là local. Public tốt nhất vẫn 0.01028; chưa có notebook mới được xuất hoặc nộp.

## Mốc 33 (10/12): AlignedBand hoàn tất train5, stress4 và development10

Giả thuyết: cảm biến comfort band của từng phòng trễ một lần gọi khi cờ lịch chuyển trạng thái. Sửa đúng biên lịch có thể tránh điều khiển theo band của khoảng trước mà vẫn giữ offset từng phòng. Bản AlignedBand giữ cấu hình v22, không đọc lịch tương lai hoặc trạng thái ẩn. Các lượt tháng dở sau gián đoạn được giữ riêng; chạy lại vào thư mục mới với cùng source, cấu hình và seed42.

Train5 đủ 8640 bước/cặp: mean 0.014736968 → 0.014515369, giảm 1.5037%, thắng 5/5. Giảm theo cặp: Fairbanks1 1.6558%, Phoenix5 0.5195%, Singapore1 0.8554%, Denver2 3.6772%, Atlanta6 1.2660%. Comfort loss đều giảm. Gate của thành phần đạt.

Stress4 đủ 2880 bước/case trên hình học và thời tiết đã biết, nhân nhiệt dung vật liệu 0.5x/1.5x: bốn mức giảm score lần lượt 1.5151%, 1.4104%, 0.5723%, 0.3746%; comfort đều tốt hơn và gate đạt. Đây là kiểm tra giả định quán tính nhiệt, không phải bốn building ẩn mới.

Development10 đủ 8640 bước/cặp: mean v22 0.00760056454 → AlignedBand 0.00743964291, giảm 2.1172%, thắng 10/10; cặp ít cải thiện nhất vẫn giảm 0.2421%. Đã kiểm tra độc lập raw trajectory, metadata, hash source, đầu vào ngoại sinh và reward từng bước. Mean comfort giảm 0.00020224757 → 0.00004437767; energy 0.00382244448 → 0.00382006582; carbon 0.00357587250 → 0.00357519942. Khoảng 98.1% phần giảm score đến từ comfort, năng lượng/carbon gần như giữ nguyên.

Quyết định: giữ AlignedBand là thành phần có lợi đã kiểm chứng local. Gate thành phần đạt nhưng mục tiêu cải thiện development 10% cho gói cuối chưa đạt; không xuất notebook từ riêng kết quả 2.1172%. Panel development đã được dùng nhiều lần nên không coi là test độc lập. Bằng chứng: experiments/evidence/v26-resume-20261210/aligned_train_assessment.json; v26-aligned-stress-20261210/assessment.json; v27-aligned-development-20261210/independent_verification.json.

## Mốc 34 (10/12): Chốt PredictiveStorage và bác bỏ làm lạnh từng đợt

PredictiveStorage14 ngày được kiểm tra lại đầy đủ: Phoenix 0.01359344185 → 0.01353760124, giảm 0.4108%; mười vòng lập kế hoạch đều chọn baseline. Trượt cả gate giảm 5% lẫn điều kiện phải chọn ít nhất một profile mới. Hành động đầu của kế hoạch khớp thực thi ở cả mười lần; CPU planner 43.04 giây, tổng policy 62.07 giây. Không đổi kết luận bằng cách lấy chi phí dự báo thay reward thật.

PulsedCooling thử giảm target thêm 0.5K cho phòng đang cần lạnh trong giờ có người, vẫn ở trong comfort band, với giả thuyết có thể nghỉ máy lâu hơn. Ba kiểm tra hành vi qua. Chẩn đoán trước lượt chạy cho thấy 99.72–99.95% phòng đã yêu cầu lạnh trong khoảng có người và AHU chạy, rất ít phòng ở damper tối thiểu.

Screen Phoenix7 ngày: v22 0.01234930006 → candidate 0.01285753442, xấu hơn 4.1155%; trượt gate giảm 3%. Comfort giảm từ 0.000120855 xuống 0.000000594 nhưng năng lượng/carbon tăng. Tỷ lệ AHU chạy không giảm, 45.957% → 46.168%; tổng lưu lượng trung bình tăng 3.679 → 3.934 m³/s, khoảng 6.94%. Lợi ích nghỉ máy giả định không xuất hiện. Loại nhánh; không chạy tháng hoặc xuất bản này. Bằng chứng: experiments/2026-12-10-v26-research.md và evidence/v26-resume-20261210/predictive_early_rejection.json; hồ sơ PulsedCooling theo chỉ mục bằng chứng cuối phần này.

## Mốc 35 (10/12): Hiệu chỉnh trạng thái khối nhiệt giúp dự báo có điều kiện

FilteredMassObserver bổ sung hiệu chỉnh trạng thái nhiệt ẩn bằng sai số đã quan sát sau khi fit, thay vì chỉ dùng EMA nhiệt độ phòng 4 giờ. Target hiện tại không sửa prior đã dùng trong fit; observer không tự phát lệnh điều khiển. Chế độ tắt khớp observer cũ.

Trên train5, mean RMSE giảm 40.60% ở một bước, 31.36% ở 1 giờ và 21.01% ở 3 giờ so với BoundedMassObserver; mọi cặp cải thiện. Stress4 giảm tương ứng 31.99%, 28.72%, 23.09%. Hai gate mô hình có điều kiện đạt. Trong phép chẩn đoán này, lệnh và forcing tương lai được cấp như can thiệp định trước; nhiệt độ phòng tương lai chỉ dùng chấm sai số, không fit hoặc feedback. Đây chưa phải dự báo vận hành hoàn toàn nhân quả và chưa chứng minh giảm reward.

Bằng chứng: experiments/evidence/v27-filtered-mass-20261210/forecast_report_ulp_verified.json và v27-filtered-mass-stress-20261210/forecast_report_ulp_verified.json.

## Mốc 36 (10/12): Dự báo thời tiết và đổi cách trộn mô hình chưa qua kiểm tra mở rộng

Khi chỉ dùng dự báo ngoại sinh nhân quả, hybrid chuyển tiếp cũ vẫn trượt P95 lạnh 1 giờ: 0.656K > 0.6K, dù 3 giờ là 0.831K. Filtered mass đứng riêng có P95 lạnh 1 giờ 0.442K; cách trộn còn giữ quá nhiều ảnh hưởng của fast model ở chân trời này.

AdaptiveWeather thử trộn bốn dự báo thời tiết nhân quả, cập nhật trọng số từ sai số đúng lead đã đến hạn. RMSE thời tiết Fairbanks giảm 21.39%, dưới gate 30%; P95 nhiệt độ phòng vẫn 0.663K. Loại nhánh thời tiết, không đưa vào bản blend tiếp theo.

RapidFiltered đổi chuyển tiếp sang khoảng 15 phút, giữ nguyên dự báo thời tiết và fast model trong hai bước đầu. Train5 giảm mean RMSE 50.62% ở 1 giờ, 63.52% ở 3 giờ so với legacy; P95 lạnh 0.425K/0.873K và one-step vẫn khớp legacy, qua gate trên panel này. Nhưng năm tổ hợp thời tiết bổ sung trên hình học đã biết chỉ giảm RMSE 45.49%/53.91%, còn cặp lạnh có P95 0.649K/1.332K, vượt trần 0.6K/1.1K. Gate mở rộng thất bại; không triển khai planner vòng kín từ kết quả train thuận lợi.

ShortHorizonRecoveryPolicy đã được viết để so profile sưởi gốc với 1.5 giờ/2 giờ trong horizon tối đa 3 giờ. Bốn test qua về chế độ tắt, đêm đầu chưa biết lịch, offset từng phòng và hành động mô phỏng đầu khớp thực thi. Chưa chạy đánh giá reward của planner này vì mô hình không đạt. Bằng chứng: experiments/2026-12-10-v27-research.md và các thư mục v27-filtered-causal, v27-adaptive-weather, v27-rapid-filtered, v27-rapid-filtered-additional trong experiments/evidence, cùng hậu tố -20261210.

## Mốc 37 (10/12): Bộ kiểm tra dự báo online không vượt được các cửa sổ hồi nhiệt

RollingForecastGuard và OnlineThermalValidation đóng băng tham số/forcing tại gốc dự báo, chỉ replay các lệnh đã thực thi khi cảm biến trễ của target đến ở origin+horizon+1. Tách lịch sử hai giờ chuẩn bị mở cửa khỏi các pha khác. Ba test qua về độ trễ, điều kiện theo pha, thu hồi điều kiện đạt và nghiệm nhiệt giải tích.

Gate cố định yêu cầu ít nhất 30% gốc dự báo chuẩn bị đủ điều kiện, ít nhất 5 ngày và 8 gốc/cặp, coverage95%, cùng giới hạn 0.6K/1.1K. Quy tắc từ chối hết không được coi là an toàn và đạt. Kết quả train5: Fairbanks 0% đủ điều kiện; Phoenix50% và đạt; Singapore25% cùng thiếu coverage; Denver/Atlanta0%. Gate chung trượt, không chạy reward planner. Bằng chứng: experiments/evidence/v28-rolling-guard-20261210/report.json.

## Mốc 38 (10/12): Soi sai số 6–8K và thử ràng buộc gain HVAC

Replay hồi cứu khớp đúng audit nhân quả ban đầu, không phát hiện lệch chỉ số mới trong replay. Lỗi lớn nằm ở hồi nhiệt sau cuối tuần: origin2292 có max error 6.037K ở 1 giờ, 8.211K ở 3 giờ; origin4308 có max3 giờ 8.367K. P95 gộp toàn tháng có thể dưới 1K nhưng P95 3 giờ riêng từng phòng trong pha này vượt 6K.

Thay thời tiết, count và nhiệt độ nước bằng giá trị thực sau khi chúng đã quan sát được vẫn còn max3 giờ 8.193K/8.330K. Đây là can thiệp chẩn đoán, không phải đầu vào của quyết định gốc. Nước đã350K nên giả thuyết do giữ dự báo nước sai không được ủng hộ. Tăng solver lên1000 lượt tọa độ chỉ thay tham số nhỏ, không giải thích được lỗi lớn. Có29 innovation bị chặn trong4350 bước đầu; một đáp ứng sưởi8.930K có innovation8.204K bị clip xuống2K.

Gain HVAC hiệu dụng của mass model thấp hơn mô hình chênh lệch ở các phòng lỗi: tại2292, VAV37 0.0299 so với0.3231, VAV36 0.0298 so với0.1950, VAV26 0.0672 so với0.3588. GainAnchoredMassObserver thử buộc b=B×(1+ae+am), với B học độc lập từ chênh nhiệt/công suất đã xảy ra; ba test qua. Nhưng prescreen lạnh làm RMSE pha chuẩn bị 1 giờ xấu hơn19.21%, 3 giờ tốt hơn13.16%, worst-zone P95 3 giờ vẫn5.177K; pooled P95 1 giờ0.789K. Loại, không mở rộng hoặc chạy reward nhánh này. Bằng chứng: experiments/evidence/v28-preparation-diagnosis-20261210/ và v28-gain-anchor-20261210/report.json.

## Mốc 39 (10/12): Tạo môi trường nhánh giống hệt để đo tiềm năng hồi nhiệt

Trước khi đầu tư thêm vào planner, kiểm tra liệu chọn lý tưởng trong các profile đề xuất có tiết kiệm đủ không. Bản sao simulator chỉ phục vụ chẩn đoán offline; policy triển khai vẫn chỉ nhận metadata/observation hợp lệ. Không sửa simulator hoặc reward chính thức.

Deepcopy ban đầu lỗi vì cache SuperLU không sao chép được. Helper bỏ cache trên bản sao để rebuild, giữ mảng fabric độc lập và bảo toàn RNG Python, NumPy cùng hai stream riêng của Numba. Probe sửa lỗi khớp288 bước sau warmup288; lần đầu ghi nhầm thư mục cũ được giữ receipt và ghi rõ routing correction. Probe thứ hai đúng thư mục khớp toàn bộ observation/action/reward/RNG288 bước sau warmup576, có hồi nhiệt ngày làm việc; clone không làm đổi RNG gốc.

Năm gốc2280,2568,2856,3144,3432, mỗi gốc chạy ba nhánh24 giờ288 bước: baseline, sưởi1.5 giờ và2 giờ; tổng15 nhánh. Planner tắt. Root và cả5 baseline khớp reference AlignedBand chính xác; toàn15 raw/source/action/exogenous/reward được kiểm tra. Profile tốt nhất tại từng gốc giảm loss đoạn tương ứng2.3557%,1.2295%,1.1215%,0.9772%,1.7282%; trung bình mức giảm của5 đoạn1.4824%, lớn nhất2.3557%.

Không cộng các nhánh thành điểm tháng: mỗi nhánh xuất phát từ trạng thái baseline riêng và năng lượng tích trong fabric cuối đoạn chưa bằng nhau. Sai khác nhiệt khối cuối đoạn khoảng −0.024 đến+0.040K cũng được lưu. Đây chỉ là tiềm năng trong bộ profile hạn chế, không là cận vật lý toàn cục hoặc lợi ích có thể triển khai. Quyết định giảm ưu tiên hướng planner này, chuyển sang đòn bẩy năng lượng thực. Bằng chứng: experiments/evidence/v28-oracle-clone-fixed-20261210/{receipt,routing_correction}.json; v28-oracle-headroom-20261210/independent_assessment.json.

## Mốc 40 (10/12): CalibratedMargin tiết kiệm nhỏ, chưa đủ gate

Giả thuyết: margin cố định0.1K lớn hơn sai số one-step trong vận hành ổn định. Dùng sai số từng phòng chỉ sau khi cảm biến đến sau2 lần gọi; chờ36 bước ổn định có người, ít nhất72 sai số trong lịch sử144 và12 mẫu gần đây. Margin hai phía là quantile95% cộng0.01K, chặn trong0.01–0.1K. Giữ margin cũ khi đổi lịch, chuẩn bị và thiếu dữ liệu. Ba test qua.

Hai ca7 ngày2016 bước, so AlignedBand cùng độ dài: Singapore1 0.00444389632 → 0.00442725754, giảm0.3744%, comfort tăng0.000008625; Phoenix5 0.01232165545 → 0.01224024864, giảm0.6607%, comfort tăng0.000005340. Có40800/18720 lượt phòng dùng margin hiệu chỉnh. Mean score giảm0.5848%, thấp hơn gate1%; comfort vẫn trong budget0.00001/cặp. Loại ở screen, không hạ gate, không chạy train tháng hoặc xuất. Bằng chứng: experiments/evidence/v29-margin-diagnosis-20261210/report.json và v29-calibrated-margin-20261210/{screen_protocol,screen_assessment}.json.

## Mốc 41 (10/12): HeldCooling giữ lạnh sau mở cửa làm tổng loss tăng

Giả thuyết: giữ thêm2 giờ target lạnh đã được StoredCooling nạp trước mở cửa sẽ dịch bớt điện giờ nóng. Chỉ giữ target đã được kích hoạt nhân quả từ hot swing, clamp trong comfort band; không tự phát một đợt nạp mới. Ba test qua.

Phoenix7 ngày: AlignedBand0.01232165545 → HeldCooling0.01269748939, xấu hơn3.0502%, dù comfort loss giảm0.000080712. Energy+carbon tăng0.000456546; cơ chế có4680 lượt phòng thực sự hoạt động. Trượt gate giảm2%, loại và không xuất. Bằng chứng: experiments/evidence/v29-held-cooling-20261210/{screen_protocol,screen_assessment}.json.

## Mốc 42 (10/12): TriggeredHeating thắng ở7 ngày nhưng thất bại khi trả đủ chi phí hồi nhiệt

Giả thuyết: setback sưởi30K thay15K giúp giảm nhiệt thất thoát ngoài giờ; chỉ hồi sớm ở AHU có phòng đã quan sát lạnh hơn floor cũ trên1K để tránh sưởi sớm vô ích trên đêm nhẹ. Đêm đầu chưa học lịch giữ15K, cooling setback vẫn15K. Trong pha chuẩn bị3 giờ, phòng ở AHU có nợ nhiệt và cách đích trên4K mới đi theo ramp sưởi. Ba test qua về startup/chế độ tắt, đêm nhẹ không đổi action và trigger/reset từng AHU.

Screen7 ngày Fairbanks1+Denver2 giảm mean3.1301%: Fairbanks0.04054252361 → 0.03916718500, giảm3.3923%, comfort không đổi; Denver0.00339704057 không đổi. Tuy nhiên nhánh hồi sớm có0 lượt kích hoạt, nên gate cơ chế trượt. Lượt ngắn đã thu tiết kiệm trước khi phải trả chi phí hồi nhiệt cuối tuần; không coi đây là ứng viên đạt.

Giữ nguyên policy, tham số và gate score/comfort, khai báo lượt16 ngày4608 bước bao phủ hồi nhiệt tại2280/4296 và288 bước sau, thêm điều kiện ít nhất2 ngày hồi thực sự. Fairbanks0.04874234596 → 0.04802538553, giảm1.4709%; energy+carbon giảm0.001039468 nhưng comfort tăng0.000322508, vượt budget0.0002. Denver0.00485864182 không đổi. Mean giảm1.3376%, dưới gate2%. Có4212 lượt phòng kích hoạt, ngày hồi7/14/15, nhiệt phòng thấp nhất261.400K. Đủ coverage nhưng cả score và comfort trượt; loại.

Replay trên ba ca ấm Phoenix/Singapore/Atlanta chứng minh cả8640 action/cặp khớp AlignedBand, cùng kiểm tra runtime/package; đây là bằng chứng có thể tái dùng reference, không phải ba rollout mới hoặc lợi ích mới. Pipeline train tháng đã khai báo trước nhưng quyết định không khởi chạy vì screen16 ngày thất bại; không có kết quả train tháng cho candidate này. Bằng chứng: experiments/evidence/v29-triggered-heating-20261210/; v29-triggered-heating-long-20261210/; v29-triggered-equivalence-20261210/{report,runtime_verification}.json; v29-triggered-train-20261210/decision.json.

## Mốc 43 (10/12): Sửa công cụ kiểm chứng và giới hạn của việc soi áp suất

Hai sửa công cụ không đổi score hoặc gate. Stress audit từng dừng do nhãn building chẩn đoán synthetic khác tên building gốc; chỉ chuẩn hóa tên trong bộ nhớ sau khi đối chiếu đúng hash config, manifest, asset hình học/thời tiết, metadata và observation ngoại sinh. Dữ liệu gốc giữ nguyên; đối chiếu cặp thường vẫn nghiêm ngặt.

Reward tổng và các thành phần được protobuf làm tròn float32 độc lập; sai khác một bước3.35×10⁻⁹ vượt tolerance cũ tùy ý. Verifier chuyển sang cận toán học tổng nửa ULP của từng trường cộng roundoff float64, đồng thời bắt buộc giá trị ghi phải biểu diễn chính xác bằng float32. Ba test chấp nhận sai số serialization hợp lệ nhưng từ chối tổng bị sửa và can thiệp phần ULP. Giữ snapshot verifier cũ; recheck hai audit filtered ra report mới, metrics khớp nguyên bản. Không nới ngưỡng chất lượng controller.

Giữ source/hash cố định trong từng rollout; metadata/raw/reward phải khớp trước khi dùng kết quả. Dispatcher giới hạn tối đa3 worker, kiểm tra đĩa trống, xác minh command thật để không nhận nhầm PID và không restart khi chỉ hết thời gian quan sát. Các screen mới được kiểm tra bằng assess_energy_screen.py; cổng coverage giúp phát hiện false positive7 ngày ở Mốc42. Mỗi policy CalibratedMargin/HeldCooling/TriggeredHeating có3 test hành vi qua; test không thay hiệu quả reward.

Trước lúc tạm dừng, đã đọc lại chẩn đoán phân bổ áp suất cũ, chưa viết hoặc chạy candidate áp suất mới. Phần lớn AHU có áp suất tối thiểu200Pa; tỷ lệ occupied active AHU-step trên210Pa khoảng24.75% ở Fairbanks,3.97% Phoenix,0.10% Singapore,1.88% Denver,0.22% Atlanta. Đây chỉ là chẩn đoán train cũ để cân nhắc hướng sau, chưa phải phép thử hoặc tiết kiệm mới. Bằng chứng: experiments/evidence/pressure-allocation-20261208/train_pressure_diagnosis.json; v27-verifier-precision-20261210/; experiments/2026-12-10-v27-research.md.

# 9. TRẠNG THÁI MỚI NHẤT SAU KHI TẠM DỪNG NGÀY 10/12/2026

Public tốt nhất đã xác nhận vẫn là notebook22, 0.01028. Chưa có Public dưới0.0095, chưa đủ bằng chứng đảm bảo điểm đợt tới. Không lấy development0.007439643 hoặc tỷ lệ giảm RMSE làm điểm Public dự báo chắc chắn.

AlignedBand đã hoàn tất train5, stress4 và development10, đạt gate thành phần; các ghi chú trước đó nói chưa đủ tháng đã được thay thế bởi Mốc33. Gói cuối chưa đạt mục tiêu development giảm10%. PredictiveStorage, PulsedCooling, AdaptiveWeather, rapid blend mở rộng, rolling guard, gain anchor, CalibratedMargin, HeldCooling và TriggeredHeating đều giữ kết luận không đạt tương ứng. FilteredMass chỉ có kết quả dự báo có điều kiện đạt, chưa có chứng minh reward.

Goal tối ưu đang tạm dừng theo yêu cầu. Các lượt mô phỏng nêu trên đã kết thúc; không còn lượt mô phỏng đang chạy ở lần kiểm tra chốt. Lần cập nhật nhật ký này không khởi động tối ưu, không sửa controller/simulator/reward, không xuất notebook và không thao tác nộp Kaggle. Người thực hiện tiếp tục tự làm các bước Kaggle khi có ứng viên cụ thể.

Nếu tiếp tục, ưu tiên cơ chế tiết kiệm energy/carbon có tác động thật, thiết kế trước gate và chạy đủ chu kỳ nạp/hồi/hoàn trả. Không lặp nguyên nhánh đã trượt dưới tên mới, không hạ gate để xuất bản. Hướng áp suất mới chỉ đang được xem xét, chưa triển khai. Các phân tích planner tiếp chỉ có lý do khi chứng minh được tiềm năng năng lượng lớn hơn trong bài toán cụ thể.

Chỉ mục bổ sung: experiments/2026-12-10-v26-research.md; experiments/2026-12-10-v27-research.md; experiments/2026-12-10-v28-research.md; experiments/evidence/v26-resume-20261210/; v26-aligned-stress-20261210/; v27-aligned-development-20261210/; v27-filtered-mass-20261210/; v27-filtered-mass-stress-20261210/; v27-adaptive-weather-20261210/; v27-rapid-filtered-20261210/; v27-rapid-filtered-additional-20261210/; v28-rolling-guard-20261210/; v28-preparation-diagnosis-20261210/; v28-gain-anchor-20261210/; v28-oracle-clone-fixed-20261210/; v28-oracle-headroom-20261210/; toàn bộ hồ sơ v29 nêu tại Mốc40–42. Các chỉ mục là đường dẫn repo local, chưa phải artifact đã upload Drive.
