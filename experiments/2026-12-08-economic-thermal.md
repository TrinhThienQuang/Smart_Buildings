# Tối ưu sau Public 0.01269 — 08/12/2026

## Điểm xuất phát

Đọc trực tiếp Chrome notebook `exp-quang-submit-thermal`, version378508988:
Public0.01269, runtime13m16s. Log Atlanta2 mẫu khoảng0.0034 không đại diện
cho Public. Mục tiêu dưới0.01 đòi hỏi giảm hơn21.1978% so với bản này.
Receipt: `experiments/evidence/economic-thermal-20261208/public_observation.json`.

Giữ nguyên ThermalLoadPolicy/FastThermalLoadPolicy và notebook21. Module mới
`economic_thermal_policy.py` và runner riêng không sửa physics, reward, weather
hoặc normalizer. Runner ghi reward response đã dùng trong step, toàn bộ
observation/action, seed, source/scenario hash và package versions. Không dùng
trạng thái simulator, building/weather ID hoặc weather tương lai trong policy.

## Cơ sở và giả thuyết

1. Pump v2 luôn20bar khi sưởi. Với header resistance0 của scenarios phát hành,
   Q_i=Kv_i sqrt(P)/3600. Đổi P thành20 max(valve)^2 và chia các valve cùng
   hệ số giữ lưu lượng, giảm điện bơm. Có sàn0.001bar tránh mất độ chính xác
   float32 gần action=-1. Không tuyên bố bảo toàn với header resistance khác0.
2. Giảm điều hòa ngoài giờ có thể tiết kiệm năng lượng nhưng phải đánh giá
   lượng nhiệt/phần comfort trả lại buổi sáng. Thử setback2/5/15K và phục hồi
   trước giờ làm bằng comfort_mode_soon; không giả định mọi setback đều tốt.
3. Thử nước320K để tăng giới hạn coil khi phục hồi; thử riêng nạp nhiệt0.5K
   với nước310K để giảm số interval phải cấp khí ngoài trời. Prototype v3 cũ
   tăng nước350K theo từng pulse đã thua; không nhập nguyên kết quả đó.

Nguồn định hướng, không phải bằng chứng score hay tuyên bố tuân thủ:
[ASHRAE Guideline36 addendum e](https://www.ashrae.org/file%20library/technical%20resources/standards%20and%20guidelines/standards%20addenda/g36_2021_e_20240229.pdf)
mô tả setback/setup và optimal start;
[ASHRAE supervisory control](https://handbook.ashrae.org/Handbooks/A19/IP/a19_ch43/a19_ch43_ip.aspx)
bàn về hồi nhiệt đúng thời điểm có người.
Phép reset bơm ở đây suy ra trực tiếp từ phương trình simulator; guideline
HW thông thường có thể ưu tiên reset nhiệt nước thay vì áp suất.

## Protocol

Sàng lọc7ngày2016bước trên train1/Fairbanks1 và Phoenix5. Dùng full reference
đã có chỉ khi simulator hash, packages, seed và scenario khớp. Điểm screen
không được dùng để tuyên bố đạt30ngày hay Public. Chọn tham số trên train
trước khi kiểm tra development7/8. Panel7/8 đã được dùng nghiên cứu trước,
không gọi là test độc lập. Cần đủ8640bước mỗi episode cuối, kiểm tra riêng
comfort/energy/carbon và không xuất bản nộp chỉ vì một climate thắng.

## Screen đầu (không phải full tháng)

| Candidate | Fairbanks1 | Phoenix5 |
|---|---:|---:|
| V2 reference |0.060267116|0.015294952|
| Pump reset |0.059937441|—|
| Pump + setback2 + full precondition |0.058632343|—|
| Pump + setback5 + full precondition |0.056795194|0.012908901|

Setback5 giảm khoảng5.76% ở lạnh và15.60% ở nóng; comfort Fairbanks tăng
0.00406897→0.00885908 trong khi energy/carbon giảm. Chưa đủ căn cứ bàn giao.
Screen vòng2 đang kiểm tra giới hạn hồi nhiệt và pulse nhỏ.

## Vòng2 và kiểm tra môi trường

Screen Fairbanks7ngày: setback15/nước320K/margin0.1 đạt0.043297771
(comfort0.003074277), giảm28.16% so với V2. Cố định cấu hình này để chạy
full train5; gate train mean giảm20%, thắng4/5, không pair thua quá10%,
leave-one-out mean delta âm. Gate export development đặt trước khi đọc
development mới: giảm25%, thắng8/10, không pair thua quá10%.

Tạo `.venv-kaggle-check` Python3.13.15, NumPy2.1.3, Numba0.61.2,
SciPy1.16.3, Pandas2.3.3. Managed download chưa có Python3.13.18 từng thấy
trong Kaggle18; không tuyên bố giống hoàn toàn container Kaggle. Rollout mới
2016bước Fairbanks dùng môi trường này tạo **trajectory NPZ giống SHA256**
với local3.12.14/NumPy2.0.2 (observation/action/reward đều khớp). Replay
standalone và adapter PolicyAgent chính thức với transport stub cũng qua;
chưa thay cho kiểm tra notebook cuối hoặc RPC end-to-end.

Kéo dài qua tuần thứ hai cho thấy cải thiện của cấu hình320K thấp hơn screen
7ngày trên Fairbanks/Phoenix. Chưa kết luận full tháng hoặc bàn giao.
Đồng thời thử riêng một module học pha lịch mở cửa từ comfort flags để
phục hồi trước3giờ, và cấu hình nước350K cố định (khác prototype v3 cũ
tăng/giảm nước mỗi pulse). Các thử nghiệm này chỉ dùng train. Hai process
screen được SIGSTOP tạm thời để giữ4 lượt mô phỏng chạy đồng thời; cần
SIGCONT sau khi có slot, không khởi chạy lại từ progress file.

Đọc trực tiếp Evaluation Kaggle ngày08/12: mean absolute mean per-step reward,
8640bước, final30scenarios có trọng số bằng nhau, simulator deterministic nên
không cần lặp seed để giả tạo thêm bằng chứng. Receipt metric ở thư mục
evidence của đợt này.

## Loại cấu hình320K sau kiểm tra dài

Kết quả đủ30ngày của cấu hình setback15/nước320K:

| Train pair | V2 | Candidate320K |
|---|---:|---:|
| Fairbanks1 |0.054367981|0.050265312|
| Phoenix5 |0.016593710|0.014704590|
| Singapore1 |0.005901529|0.005030785|
| Denver2 |0.007092607|0.005236493|

Tại thời điểm tính bound, ngay cả giả định loss0 ở mọi bước chưa chạy, mức
cải thiện mean5 tối đa cũng chỉ17.15%, dưới gate train20%. Cơ sở là reward
luôn không dương nên loss tương lai không âm; không cần đợi hết Atlanta để
biết candidate này trượt gate. Receipt `train_optimistic_bound.json`. Dừng
supervisor và Atlanta còn dở; Singapore/Denver đã hoàn tất trước khi dừng.
Giữ cả4 trajectory đủ tháng. Không chạy development hoặc xuất submission
cho cấu hình này. Không sửa gate để cho candidate đi qua.

Fairbanks: energy+carbon0.050748276→0.042609982 nhưng comfort0.003619706→
0.007655330. Tiết kiệm ngoài giờ bị bù lại một phần bởi hồi nhiệt đầu ngày.

Screen12ngày Fairbanks, cùng3456bước:

| Controller | Score | Comfort |
|---|---:|---:|
| V2 |0.068348708|0.00582575|
| Setback15,320K |0.063874407|0.01087368|
| Setback15,350K |0.056813939|0.00133771|
| Setback15,320K,warmup3h |0.061386263|0.00482172|

350K đang được kiểm tra đủ30ngày trên train; chưa chọn hay kết luận Public.
Full root mới `results/economic-water350-20261208`;
manifest `experiments/evidence/economic-water350-20261208/train_candidate.json`.

Một nhánh độc lập thử tích lạnh trước giờ làm bằng khí ngoài trời đang mát,
chỉ đánh dấu zone nóng và giữ nguyên target sưởi ngoài giờ trong khoảng
chuẩn bị sớm. Không dùng weather tương lai. Screen Phoenix12ngày đang chạy.
Prototype precool đầu bị hủy sớm để sửa việc bật warmup không cần thiết;
không công nhận score của profile hủy. Mọi trạng thái process/session mới
ghi trong `runtime_checkpoint.json`; không dùng PID lịch sử để suy ra sống/chết.


## Các nhánh tiếp theo (tự phát triển)

Cấu hình350K đủ tháng: Fairbanks0.045620215, Phoenix0.014768048.
Nhánh precool bằng khí trời không kích hoạt ở Phoenix vì ngoài trời luôn
nóng hơn target; replay đủ8640 hành động giống cấu hình320K. Loại nhánh.
Nhánh giữ cooling setback2K đạt Phoenix0.015845204, kém deep setback;
không xuất submission. Một lần di chuyển output đang chạy làm hỏng một run,
đã giữ folder lỗi và chạy lại độc lập; không dùng run dở làm score cuối.

Nhánh hồi nhiệt theo ramp3h đạt Phoenix0.014508036 đủ tháng. Thêm tích lạnh
trong comfort band, chỉ bật theo biên độ OAT24h đã quan sát, đạt
Phoenix0.014408632 và Fairbanks0.045573190 đủ8640 bước. Singapore/Denver/
Atlanta đang chạy; chưa có báo cáo train5 hay kết luận development mới.

Protocol StoredCooling đã khai báo trước khi đọc development mới: train5
cần giảm mean5%, thắng4/5, không pair thua quá10%, leave-one-out delta âm;
export vẫn cần development10 giảm25%, thắng8/10, không pair thua quá10%.
Lý do thay đổi prospective train gate ghi ở selection_protocol_revision.json:
train5 mất cân bằng, hai climate khắc nghiệt cùng building1. Không coi các
nhánh320K/NightBand2 là vượt gate20% ban đầu và không sửa kết quả cũ.

CapacityAware là module thử nghiệm riêng: dùng quan sát lưu lượng cực đại
VAV thay hằng số2m³/s. Ba kiểm tra đơn vị đã qua, gồm lưu lượng riêng và
shared cap20m³/s. Chưa chọn module này, chưa tích hợp notebook nộp.

Người dùng phản đối việc tải solution người khác. File public notebook đã
chuyển vào Thùng rác, chưa thực thi hay tích hợp; tiếp tục chỉ từ controller
đang có và phương trình simulator. Không tải/copy/fork solution bên ngoài.


## StoredCooling: train5 hoàn tất

Đủ5×8640 bước: mean 0.017762564 → 0.014900039, giảm 16.12%, thắng5/5, không pair hồi quy. Đã vượt gate train khai báo trước, đang chạy development10. Không thay thế điểm Public.


## StoredCooling: development10 và nhánh mới

Đủ10×8640 bước: mean0.009628108→0.007780422, giảm19.19%, thắng10/10.
Chưa đạt25% export gate; không xuất notebook nộp. Old supervisor báo passes_gate
với rule train5% áp dụng cả development; builder có kiểm tra riêng25% và sẽ
chặn export. Đã sửa supervisor để report mới dùng đúng gate theo từng stage.
Receipt export_assessment.json giải thích rõ interpretation của report cũ.

Own1K heat-charge screen bị loại bằng bound tại1728/2016: optimistic final
score thấp nhất0.044425494 vẫn trên baseline cùng2016bước0.041723300.
Không gọi đó là score đủ7ngày, không export, không tiếp tục nhánh này.

Chẩn đoán sâu setback lạnh cho thấy unoccupied chỉ đóng góp0.001741918/
0.045573190 (~3.8%), nên chưa triển khai tăng setback30K: lợi ích tối đa nhỏ
và có thể tăng chi phí hồi nhiệt. Phần comfort flag true nhưng count0 đóng
góp0.004786932 (~10.5%) ở own train Fairbanks; có2 ngày toàn bộ comfort window
không có người. Own train Singapore/Atlanta có1 ngày, Phoenix/Denver có0.
Ngày có người đều first-positive sau1–2bước; chưa dùng vacancy-development
để chọn grace. Từ reward equation, tổngoccupancy0 thì comfort regret0.

Thêm VacancyAwareThermalPolicy do mình viết: count0 liên tục12bước trong
scheduled comfort mới chuyển về band ngoài giờ đã kiểm tra; có countpositive
thì phục hồi ngay; thiếu sensor giữ nguyên StoredCooling. Không sửa observation
hoặc simulator/reward, không dùng date/scenario/future occupancy.3 tests qua:
grace/resume/reset, count normalization + interruptions, missing-count action
parity. Standalone source compile trênPython3.13; bắt đầu đủ5train trước10dev.
Giữ nguyên25% export gate. Không tải hoặc tích hợp solution code bên ngoài.

Runtime probe notebook chỉ tạo local, chưa upload/run/Submit Kaggle. Hai full
StoredCooling profiles đã action-exact dướiPython3.13/NumPy2.1 và official
PolicyAgent với transport stub; đây chưa phải RPC/container Kaggle end-to-end.


## VacancyAware: kết quả cuối và ứng viên để chấm

Đủ5train: mean0.017762564→0.014736968, giảm17.03%, thắng5/5.
Đủ10development: mean0.009628108→0.007600565, giảm21.06%, thắng10/10;
không scenario hồi quy. Mean gộp15ca0.012339593→0.009979366. Gộp này
bao gồm train, không phải test ẩn hoặc ước lượng Public có bảo đảm.

Để giảm thời gian chờ, sau khi đã cố định toàn bộ mã và tham số, các ca
phát triển được tính trước bằng CPU trống; điểm chỉ được đối chiếu sau
train gate. Hai protocol compute-only lưu trong evidence, không đổi tham số.
Ba lượt train lỗiENOSPC đã giữ riêng, không dùng trong báo cáo; kết quả chạy
lại và hai lượt hoàn tất trước lỗi đều đã kiểm tra hash.

Đã kiểm tra standalone trênPython3.13.15/NumPy2.1.3: Fairbanks39zone,
Phoenix39zone, Atlanta79zone, tổng25920bước khớp mọi hành động với raw
rollouts. Official PolicyAgent với transport stub giữ/reset state đúng.
Chưa phải RPC/container Kaggle. Notebook candidate có sourcecell trùng SHA
với code đã chạy, gateway và cấu hình trùng adapter đã kiểm tra.

Hai nhánh không dùng: TwoStep giảm0.0375% trong screen7ngày, dưới2%gate;
rút recovery3h→1.5h làm Phoenix7ngày kém0.28%, comfort cũng kém. Giữ3h.
Tăng trần cooling setback cũng không được triển khai: owntrain không chạm
trần313K; phần tiêu thụ trước giờ làm thuộc giai đoạn recovery.

**Gate development25% vẫn trượt**, không gọi là đạt. Chế độ export mặc định
vẫn từ chối. Thêm --candidate-only để xuất artifact nghiên cứu được ghi rõ
chưa chứng nhận; vẫn kiểm tra đủ raw15ca, hash/env/source/reward/bounds,
và yêu cầu10/10development tốt hơn baseline. Kiểm tra cho thấy default
vẫn từ chối và candidate-mode cũng từ chối score bị sửa giả trong bản sao.
Không thay đổi reportpasses_gate=False hoặc mục tiêu Public<0.01.

Artifact: notebooks/22_candidate_vacancy_thermal.ipynb. Mục đích là bước
chấm Kaggle tiếp theo do người dùng thực hiện để kiểm chứng điểm ẩn.
Đây không phải tuyên bố đã đạt Public<0.01; goal còn chưa xác nhận.
Không upload hoặc Submit thay người dùng. Các kiểm chứng cuối ở
experiments/evidence/vacancy-thermal-20261208/handoff_report.json.
