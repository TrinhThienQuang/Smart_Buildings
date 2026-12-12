# 10. TIẾP TỤC TỐI ƯU SAU KHI MỞ LẠI GOAL NGÀY 10/12/2026

Người thực hiện đã mở lại mục tiêu Public dưới 0.0095 sau lần cập nhật Mốc33–43. Các đoạn tạm dừng ở phần7/9 là trạng thái lịch sử; goal hiện đang hoạt động. Public tốt nhất vẫn0.01028, notebook22 giữ nguyên. Những kết quả dưới đây không tạo chứng nhận điểm ẩn hoặc notebook nộp mới.

## Mốc 44 (10/12): PressureFrontier không vượt bước sàng lọc

Giả thuyết: áp suất đang được chọn để đáp ứng phòng cần lưu lượng lớn nhất, khiến lưu lượng tối thiểu ở các phòng khác cũng tăng. Bản thử giữ action AlignedBand gốc trong tập chọn, thêm áp suất200Pa và0.25/0.5625 lần áp suất yêu cầu cho sáu nhiệt độ cấp. Giữ nguyên band, observer và proxy COP3; so chi phí với cùng cách tính trộn khí vật lý. Ba test qua về chế độ tắt/action/model, cost không tăng và bounds, dự báo phân bổ khớp phương trình của command sau reset bơm.

Replay đủ5train×8640 bước xác nhận toàn bộ action reference khớp; command thử không đi vào lịch sử observer đối chứng. Proxy chi phí phân bổ giảm tổng0.4287%, dưới gate2% đã đặt. Các mức giảm theo Fairbanks/Phoenix/Singapore/Denver/Atlanta là0.7296%,0.08447%,0.000304%,0.12775%,0.03390%. Không chạy rollout reward nhánh này. Đây là proxy của tập phân bổ đã thử, không phải tiết kiệm score thực hoặc cận vật lý cho mọi cách điều khiển áp suất. Bằng chứng: experiments/evidence/v30-pressure-frontier-20261210/{replay_protocol,replay_report}.json.

## Mốc 45 (10/12): Hai cách sưởi muộn giảm score nhưng đều trượt tiện nghi

Chẩn đoán AlignedBand train cho thấy một giờ trước mở cửa chiếm18.70% energy/carbon ở Fairbanks và33.99% ở Denver. Vì bộ profile oracle trước chỉ thử sưởi sớm1.5/2 giờ, khai báo đồng thời hai phương án mới: giữ floor đêm đến0.5 giờ trước mở cửa rồi lên target cũ; hoặc ramp trong một giờ đến đúng target chuẩn bị cũ. Chỉ dùng pha lịch đã quan sát, không đổi cooling, floor đêm, band khi có người hay dùng planner. Ba test hành vi qua; kỳ vọng test được sửa khi phát hiện đang so cooling ramp ở hai thời điểm khác nhau và nhầm clamp chuẩn bị với band riêng lúc có người.

Bốn rollout16 ngày4608 bước, seed42, trên Fairbanks1/Denver2 hoàn tất và qua kiểm tra raw/source/đầu vào ngoại sinh/reward. Dời đến0.5 giờ: Fairbanks0.04874234596→0.04761824702, giảm2.3062%; Denver0.00485864182→0.00460173278, giảm5.2877%; mean panel giảm2.5765%. Ramp1 giờ: Fairbanks→0.04742933234, giảm2.6938%; Denver→0.00452825140, giảm6.8001%; mean panel giảm3.0660%.

Cả hai vượt gate score2% nhưng trượt gate tiện nghi0.00002/cặp. Comfort Fairbanks tăng0.000355775 và0.000385678; Denver ramp cũng tăng0.0000370644, còn phương án0.5 giờ chỉ tăng0.0000000952. Các cơ chế đều hoạt động qua12 ngày chuẩn bị, gồm hồi nhiệt sau hai cuối tuần. Không profile nào được chọn, không trộn profile tốt nhất theo từng cặp sau khi thấy kết quả, không chạy train tháng hoặc export.

Soi dữ liệu phòng cho thấy thiếu nhiệt lớn sau cuối tuần: tại opening2304, max deficit sau action đầu là8.614K/8.303K. Những phòng lỗi đã lạnh khoảng274–286K ngay trước giai đoạn chuẩn bị; một phần comfort loss còn kéo dài ngoài giờ đầu mở cửa. Hạ chi phí chuẩn bị không đủ nếu phải trả lại bằng tiện nghi hoặc nhiệt khối về sau. Bằng chứng: experiments/evidence/v30-heating-late-half-hour-20261210/; v30-heating-ramp-one-hour-20261210/; v30-heating-queue-20261210/screen_panel_decision.json; v30-heating-timing-20261210/cold_comfort_diagnosis.json.

## Mốc 46 (10/12): Nhận biết phòng trống từ tín hiệu nhiệt chưa đủ tin cậy

Giả thuyết: nhiệt do người có thể để lại dấu vết trong residual, giúp nhận biết phòng còn trống khi tổng count tòa nhà dương. Thử logistic có regularization với nhiệt độ phòng, residual và tham số chỉ đến hạn ởt−2, giờ và tổng count; không dùng room/scenario ID, lệnh/thời tiết tương lai hoặc occupancy thật làm feature. Đối chứng chỉ dùng giờ và tổng count. Occupancy từng phòng từ hai audit Fairbanks/Phoenix đã xác minh chỉ là nhãn supervised offline; hai ca cùng một hình học đã biết.

Fit ngày0–13, bỏ ngày14, calibration15–19, bỏ ngày20, test21–29. Có114777 hàng fit,54405 calibration, loại thời điểm cả tòa nhà vắng hoặc ngoài comfort. Ngưỡng chỉ được chọn từ calibration với precision phòng trống≥99.5%, tỷ lệ nhận nhầm phòng có người≤0.1%, ít nhất100 kết luận. Test còn yêu cầu recall≥20%, đủ100 kết luận/5 ngày và precision ngày xấu nhất≥98%.

Cả logistic tín hiệu nhiệt lẫn đối chứng giờ/count không tìm được ngưỡng calibration hợp lệ, phải từ chối toàn bộ nên trượt coverage. Chưa có bộ nhận biết phòng trống đủ điều kiện điều khiển; không xuất weights triển khai hoặc chạy HVAC theo nhãn thật. Kết quả chỉ bác bỏ các model này, không chứng minh mọi cách ước lượng occupancy đều bất khả thi. Hai test qua về chống đọc tương lai và xử lý xác suất bằng nhau. Đã ghi erratum: lời mô tả protocol ban đầu ghi75W/người, trong khi mặc định simulator là70W; classifier không dùng hằng số W/người nên không đổi phép tính hay kết quả. Bằng chứng: experiments/evidence/v30-zone-vacancy-signal-20261210/{protocol,report,interpretation_erratum}.json.

## Mốc 47 (10/12): Đo cơ hội trước khi tạo thêm biến thể nhỏ

Xét giả thuyết chỉ sưởi muộn ở phòng vốn đã ấm, định nghĩa ban đầu cách lower comfort không quá một độ rộng band. Trên trajectory AlignedBand, phần coil duty chuẩn bị của nhóm này chỉ chiếm0.4226% tổng coil ở Fairbanks và6.0460% ở Denver. Đây là ngân sách nhiệt hiện có, chưa trừ rebound/fan/tương tác khối nhiệt, không phải cận tối ưu toàn cục. Chưa viết controller guarded mới từ phần tiết kiệm lạnh nhỏ này.

Đếm cơ hội nạp lạnh miễn phí trong3 giờ trước mở cửa, với maxOAT24 giờ đã qua>upper comfort+3K và OAT hiện tại<lower comfort−0.3K: không có bước đủ điều kiện ở Fairbanks/Phoenix/Singapore/Denver, chỉ72 bước ở Atlanta. Chưa viết policy hoặc gọi đó là tiết kiệm. Lần khám phá đầu gặp slice lịch sử rỗng trước288 mẫu, đã sửa điều kiện đủ24 giờ quá khứ; không đổi simulator. Bằng chứng: experiments/evidence/v30-heating-timing-20261210/warm_guard_energy_budget.json và v30-free-cooling-diagnosis-20261210/report.json.

## Mốc 48 (10/12): Dùng trạng thái thật để đo cơ hội phân bổ một bước

Tạo phép chẩn đoán đặc quyền offline tại20 gốc cố định quanh hai đợt hồi nhiệt Fairbanks. Root luôn theo AlignedBand đã xác minh; clone/RNG giữ cùng trạng thái. Một nhánh tắt HVAC cung cấp nhiệt độ cuối bước nếu không điều hòa; kết hợp đáp ứng baseline để ước lượng gain hiệu dụng. Dùng nhiệt độ phòng thật hiện tại và thử gain0.8/1/1.2 trong allocator, rồi chấm command bằng simulator thật. Action oracle không đi vào lịch sử controller gốc; phép thử này không thể đưa vào bản nộp vì có đầu vào đặc quyền và kết quả tương lai của bước.

Đủ60 nhánh một bước; raw/action/source/đầu vào ngoại sinh/reward và lựa chọn oracle được kiểm tra lại độc lập. Baseline ở toàn20 gốc khớp reference. Chọn sau khi chấm trong baseline và các nhánh không tăng actual comfort tại từng gốc chỉ giảm tổng loss mẫu2.1799%, dưới gate nghiên cứu5%. Tám mẫu ngoài comfort giảm4.6043%;12 mẫu trong comfort giảm0.9363%. Không phải điểm tháng, mức giảm có thể triển khai hoặc cận vật lý toàn cục; nhiệt khối cuối bước chưa bằng nhau, sai khác mean khoảng−0.0103 đến+0.0061K.

Kiểm tra riêng model gain danh định trên action gain1 cho RMSE đáp ứng0.0220K, P95 0.0153K. Số RMSE gộp0.544K ở biên nhận đầu có cả các gain bị cố tình nhân0.8/1.2; không dùng nó để nói model danh định sai0.544K. Đã tách trong response_error_decomposition.json, giữ nguyên reward/gate. Một test chứng minh khi đưa lại now/free/gain gốc, helper tái tạo đúng command cuối sau reset bơm mà không sửa theta/history. Kết quả chưa ủng hộ đầu tư tiếp vào chính họ phân bổ một bước này để lấy mức giảm lớn; không loại trừ chiến lược dài hạn khác. Bằng chứng: experiments/evidence/v30-exact-allocation-headroom-20261210/{protocol,report,independent_verification,response_error_decomposition}.json.

# 11. TRẠNG THÁI SAU VÒNG THỬ NGHIỆM NÀY

Goal tối ưu vẫn đang hoạt động. Public đã xác nhận vẫn0.01028; chưa đủ bằng chứng đảm bảo đợt tới dưới0.0095. Không có ứng viên mới đạt trọn các gate để xuất notebook; final combined/development giảm10% vẫn chưa đạt. Tất cả lượt mô phỏng nêu tại Mốc44–48 đã kết thúc, không có Public hoặc submission mới. Giữ nguyên simulator/reward chính thức và notebook22; không tải solution ngoài hoặc thao tác Kaggle thay người thực hiện.

Hồ sơ mới và quyết định âm được lưu trong experiments/2026-12-10-v30-research.md, experiments/results_log.md và các thư mục bằng chứng nêu trên để tránh lặp lại cùng nhánh dưới tên khác. Bước tiếp phải tìm cơ chế tạo mức giảm energy/carbon đủ lớn, có bằng chứng trước khi chạy dài; không lấy cải thiện proxy, RMSE hay oracle một bước làm bảo đảm Public.
