# Tối ưu sau MLP V5 — 05/12/2026

## Kết quả cuối: controller nhận dạng tải nhiệt đủ30 ngày

Đã hoàn tất20 episode development local trên10 cặp buildings7/8, mỗi episode
8640 bước, seed42, cùng source/config/simulator. Mean **0.019837183 →
0.009628108**, giảm **51.4643%**, thắng **10/10**. Cặp ít cải thiện nhất vẫn
giảm35.0877%; worst leave-one-out mean delta=-0.008338551. Gate đã đặt trước
đạt, không thay ngưỡng hoặc chọn lại tham số bằng development. Panel này đã
được dùng trong nghiên cứu trước nên không gọi là test độc lập mới.

| Development pair | Champion local | Load v2 | Giảm score |
| --- | ---: | ---: | ---: |
| building7/atlanta_8 | 0.013931363 | 0.008896052 | 36.14% |
| building7/denver_5 | 0.012256133 | 0.004817902 | 60.69% |
| building7/fairbanks_7 | 0.017586627 | 0.010632408 | 39.54% |
| building7/phoenix_3 | 0.016573822 | 0.006604688 | 60.15% |
| building7/singapore_6 | 0.016392409 | 0.007113458 | 56.61% |
| building8/atlanta_1 | 0.009364975 | 0.006079019 | 35.09% |
| building8/denver_6 | 0.006905807 | 0.003611470 | 47.70% |
| building8/fairbanks_8 | 0.056389522 | 0.029345727 | 47.96% |
| building8/phoenix_4 | 0.033157295 | 0.012392810 | 62.62% |
| building8/singapore_7 | 0.015813880 | 0.006787542 | 57.08% |
| **Mean10** | **0.019837183** | **0.009628108** | **51.46%** |

Comfort loss mean đã nhân trọng số giảm0.008355861 →0.000409474 (95.10%);
energy0.006409469 →0.004772447 (25.54%); carbon0.005071854 →0.004446186
(12.34%). Tổng cải thiện chủ yếu đến từ comfort; cả ba term mean đều giảm.
Ở một số cặp riêng lẻ carbon có tăng nhẹ, nên không tuyên bố mọi term ở mọi
scenario đều tốt hơn. Fairbanks8 vẫn là trường hợp có score cao nhất0.029345727.

Máy khởi động lại trong lúc chạy, làm ngắt4 episode và còn1 episode chưa bắt
đầu. Các trajectory dở được chuyển nguyên trạng vào
`artifacts/thermal-paired-v1/interrupted-20261205-reboot/`, không tính vào mean.
Đã chạy lại đúng5 episode thiếu, dùng cùng seed/source/config; giữ nguyên các
episode hoàn tất. Supervisor phục hồi lưu log trong thư mục artifact thay vì
`/tmp`. Tất cả20 episode development cuối đều có8640 bước và final summary.

Bản tính nhanh `FastThermalLoadPolicy` đã khớp chính xác mọi action trên **15
trajectory candidate đủ30 ngày** (5 train +10 development). Do đó notebook21
chọn bản vector hóa tương đương; không đổi mô hình/tham số để cải thiện score
sau khi xem development. Benchmark288 calls trước đó nhanh hơn khoảng1.55x,
không được hiểu là toàn bộ lượt chấm nhanh hơn1.55x.

Đã tạo **notebooks/21_submit_thermal_load.ipynb**, chứa toàn bộ controller và
cấu hình, chỉ cần Competition; không dùng Output18/20 hoặc MLP. Builder kiểm
tra source bị đóng băng, các report/gate, raw reward/actions, receipt/hash và
môi trường development trước khi xuất. Mã trong notebook đã compile và adapter
đã qua kiểm tra với PolicyAgent chính thức (transport stub, chưa phải RPC).
Replay chính mã notebook bằng NumPy2.1.3 trên8640 observation Phoenix đã
hoàn tất: toàn bộ action khớp bitwise, max delta=0. Đây là replay quan sát ghi
sẵn trên Python3.12.14, không thay cho rollout Kaggle/Python3.13 mới. Receipt
`numpy21_submission_replay.json` gắn đúng SHA của notebook được bàn giao.
66 unittest qua; JSON notebook hợp lệ và các code cell compile, chưa dùng
nbformat vì thư viện này không có trong môi trường.

Bằng chứng: [report](evidence/thermal-controller/development_report.json),
[bảng paired](evidence/thermal-controller/development_paired.csv),
[biểu đồ](evidence/thermal-controller/development30.png),
[bằng chứng đóng gói](evidence/thermal-controller/submission_evidence.json).
**Đã đạt khoảng0.01 trên mean development local; Public mới chưa được chấm.**
Public được người dùng cung cấp vẫn0.02122. Không suy điểm Public từ mean local.

Các phần tiếp theo ghi lại quá trình nghiên cứu theo thời điểm, gồm những thử
nghiệm đã bị loại và các trạng thái đang chờ ở thời điểm cũ.

Mục tiêu người dùng đã xác nhận: Public score khoảng **0,01**. Ảnh Kaggle cung cấp trong chat hiển thị **0,02122**; cần giảm khoảng **52,9%**. Ảnh là bằng chứng của điểm hiện tại, chưa cung cấp toàn bộ Output của lần train V5.

## Điều tra động lực nhiệt sau notebook20

Chuyển sang ghi trajectory từng bước bằng `scripts/profile_controller.py`. Policy
chỉ nhận metadata/observation; trường nhiệt thật và lưu lượng từ simulator được
ghi riêng cho chẩn đoán offline. Reward breakdown lấy từ chính response đã dùng
trong `step`, không gọi lại reward hoặc sensor để tính loss.

Đối chứng local đủ8640 bước đã tái lập chính xác hai kết quả Kaggle18:
Fairbanks1 `0.08233851297645406`, Phoenix5 `0.03758988649998684`.
Source champion và cấu hình đóng băng được giữ nguyên.

Quan sát VAV báo nhiệt độ **đầu** interval trước: `obs[n+2]` khớp trường nhiệt
sau `action[n]` trong khoảng làm tròn float32 (~1.53e-5 K). Vì vậy dùng riêng
`T + lead*dT` không bù được tác động khác nhau của các action đã áp dụng.
Mô hình sai phân theo zone:

`delta_T[t] = a*delta_T[t-1] + b*(Q[t]-Q[t-1])/1000 + c`,

trong đó Q là nhiệt HVAC ròng, gồm coil và đối lưu khí cấp, không phải command
nhiệt độ AHU. Trên trajectory train đang chẩn đoán, fit offline có RMSE một bước
khoảng0.03–0.07K. Đây là sai số nhận dạng trên train, chưa phải kết quả validation.

`ThermalLoadPolicy` cập nhật RLS online bằng action **hai lần gọi trước**,
ước lượng trạng thái hiện tại qua cân bằng nhiệt ẩn, rồi tính ngược nhu cầu
nhiệt/lưu lượng. Không dùng building/weather ID, trạng thái simulator hoặc thời
tiết tương lai khi inference. Các kiểm thử dùng một hệ ARX tổng hợp độc lập để
kiểm tra căn chỉnh delay; thêm kiểm tra reset, action hữu hạn và các giới hạn
lưu lượng/discharge. Các test này không chứng minh score.

Một lỗi thiết kế đã tìm thấy trong bản load_v1: flow tăng quá ngưỡng coil giới
hạn bởi nước làm giảm nhiệt sưởi ròng khi ngoài trời lạnh. Ở nước310K, flow tối
ưu sưởi chỉ khoảng0.5m3/s/zone, không phải2m3/s. Bản load_v2 chặn flow tại đỉnh
`Q_water_max / (rho_air*cp_air*(T_discharge_max-T_supply))`.

Sàng lọc7 ngày/2016 bước, seed42, **không thay cho đánh giá30 ngày**:

| Train pair | Champion | load_v1 | load_v2 |
| --- | ---: | ---: | ---: |
| building1/Phoenix5 | 0.034749353 | 0.015294952 | Chạy full, chưa kết luận |
| building1/Fairbanks1 | 0.088458243 | 0.493356928 | 0.060267116 |

load_v1 lạnh bị loại. load_v2 nóng và các cặp Singapore/Denver đang được chạy
đủ8640 bước. Thí nghiệm load_v3 kiểm tra một cơ chế khác có cơ sở vật lý: tích
nhiệt trong deadband rồi tắt AHU để giảm chi phí làm nóng lượng outside-air tối
thiểu; khi nạp nhiệt cho phép nước nóng hơn để tránh giới hạn coil. Chưa có kết
luận cho v3 và chưa xuất submission mới tại thời điểm ghi đoạn này.

Cơ sở nghiên cứu cho nhận dạng tải online và điều khiển dự báo:
[Mostafavi et al.,2022](https://arxiv.org/abs/2211.10097),
[Zeng & Barooah,2021](https://arxiv.org/abs/2102.03856).
Phương trình và việc căn chỉnh sensor ở đây được suy ra/đo trên mã simulator
của cuộc thi; chưa tuyên bố triển khai nguyên vẹn thuật toán từ hai bài báo.

Kết thúc sàng lọc v3: Fairbanks1/2016 bước đạt `0.06720692850845693`, thua v2
`0.060267116355661864` khoảng11.52%. Cơ chế tích nhiệt bị loại theo train;
không đưa vào bản đang đánh giá30 ngày. Source prototype được lưu riêng trong
`artifacts/thermal-profile/thermal_load_policy_v3_source.py`. Đã cố định v2
trước khi xem development10. Default constructor đổi từ v1 sang v2; runner
luôn truyền variant v2 tường minh.

Kiểm tra môi trường cho thấy Kaggle18 dùng Python3.13.18, NumPy2.1.3,
Numba0.61.2, còn local là Python3.12.14, NumPy2.0.2, Numba0.60.0. Vì vậy
**không nhập baseline Kaggle vào phép đối chứng local** dù hai score đã tái lập
trùng hoàn toàn. Runner local đo lại ba baseline train còn lại và toàn bộ20
episode development. Một file `evaluate.py` cũng khác hash; các file physics
khác trong identity đã đối chiếu không khác. Không suy ra tương đương toàn bộ
môi trường chỉ từ hai episode trùng score.

`scripts/validate_thermal_controller.py` tiếp tục5 train pairs rồi mới chạy
10 development pairs khi train gate đạt. Mọi episode8640 bước, seed42; source,
runner và cấu hình bị đóng băng trong manifest. Các trajectory v2 khởi chạy
trước khi dọn prototype/default constructor được kiểm tra lại **từng action**
bằng source cuối trước khi nhận kết quả. Nếu khác bất kỳ action nào thì từ
chối. Các baseline profile local đầu tiên không có final summary hoặc snapshot
môi trường đầy đủ; receipt ghi rõ ngoại lệ legacy này, không tự gán package
version đã được audit cho chúng. Development20 được đo mới bằng cùng runner.

### V2 hoàn tất train5 đủ30 ngày

| Pair | Champion local | Load v2 |
| --- | ---: | ---: |
| building1/Fairbanks1 | 0.082338513 | 0.054367981 |
| building1/Phoenix5 | 0.037589886 | 0.016593710 |
| building2/Singapore1 | 0.010138710 | 0.005901529 |
| building4/Denver2 | 0.011089459 | 0.007092607 |
| building5/Atlanta6 | 0.011043917 | 0.004856993 |
| **Mean5 train** | **0.030440097** | **0.017762564** |

10 episode local, mỗi episode8640 bước,seed42. Mean giảm **41.6475%**,
thắng5/5; cặp ít cải thiện nhất vẫn giảm33.9702%; worst leave-one-out mean
delta=-0.008854283. Train gate đạt. Năm baseline local tái lập chính xác score
Kaggle18 dù môi trường Python/NumPy/Numba khác; không dùng kết quả Kaggle thay
cho các episode local này.

Đã cố định source trước development10. Khi train gần xong, các slot CPU trống
được dùng để tính trước **chỉ champion** của development; chương trình không
mở/đọc các score đó trước khi qua train gate và ghi selected.json. Các episode
candidate development chỉ chạy sau lựa chọn. Cách xếp hàng này không chọn lại
controller theo development và không tăng quá4 worker mô phỏng.

Đã qua66 unittest. Kiểm tra adapter dùng chính các lớp Policy/PolicyAgent từ
file server Kaggle đã tải, với transport stub: action đúng shape/dtype/bounds,
khớp standalone/reference, trạng thái tồn tại qua turn và reset khi đổi
scenario. Không gọi đây là test RPC/container end-to-end. Một tháng Phoenix
8640 observation được replay bằng NumPy2.1.3 trong target cách ly, toàn bộ
action khớp bitwise với bản2.0.2; đây không phải một rollout Kaggle mới.

Đã thử vector hóa khâu chọn supply trong `FastThermalLoadPolicy`: Phoenix đủ
8640 action khớp chính xác, CPU benchmark288 calls nhanh hơn khoảng1.55x.
**Chưa chọn bản này cho submission** vì các trajectory khác chưa kiểm tra;
candidate đóng băng và các score trong bảng vẫn dùng reference Load v2.

Notebook21 chỉ được tạo khi đủ20 episode development và các gate cuối đạt.
Tại thời điểm ghi phần này development đang chạy, chưa có Public mới.

## Chẩn đoán

- V5 học lại hành động zone từ teacher adaptive cố định. Validation được ghi trong notebook17: teacher `0.019837183`, student `0.019582425`, cải thiện khoảng `1.28%`, thắng `5/10`. Tăng epoch/width không trực tiếp tối ưu reward, không thay đổi chính sách plant và không bảo đảm cải thiện điều khiển vòng kín.
- Optimizer trước tìm 26 tham số, đánh giá nhanh 864 bước và xác nhận 2.880 bước. Cả hai đều ngắn hơn episode 8.640 bước dùng để chấm điểm. Các scenario bắt đầu Chủ nhật, và smoke 288 bước có thể không có người. Không dùng score ngắn để tuyên bố đạt mục tiêu.
- Artifact lịch sử `52c7b25:reports/quang-smart-buildings/champion/best_config.json` khớp hash champion `a4b5ef33f5b47b46d17a6f600cb80337f65184960e97aeab285d361957607038`. Bản cấu hình được lưu ở `configs/frozen_adaptive_champion.json`; không khôi phục thư mục report đã được xóa trước đó. Source policy hiện tại khớp hash `1b243673f716b37349b70fc7e34cb866c4e21f31284236d689ef7eca28644cb7`.
- Từ CSV ablation lịch sử trong cùng commit, loss champion trên 10 pairs gồm comfort `0.008355861`, energy `0.006409469`, carbon `0.005071854`. Chỉ giảm comfort hoặc tăng độ khớp hành động không đủ để suy ra score sẽ giảm một nửa.

## Cơ chế mới

`EfficientAdaptivePolicy` giữ nguyên mã adaptive gốc và thêm hai cơ chế có thể tắt riêng:

1. **Giảm áp suất và bù damper để giữ lưu lượng.** Với mỗi AHU, `flow_i ∝ max(0.1, damper_i) × sqrt(max(200, P))`. Chọn `P_new = max(200, P_old × max_i(damper_i)^2)` và nhân damper với `sqrt(P_old/P_new)`. Công suất quạt giảm theo áp suất trong khi lưu lượng từng zone được giữ theo mô hình. Nhiệt độ, recirculation và reheat được giữ nguyên. Cần kiểm chứng vòng kín vì làm tròn float và chuyển trạng thái có thể khuếch đại khác biệt nhỏ.
2. **Dự báo nhiệt độ ngắn từ lịch sử quan sát.** Dùng EMA của `T[t]-T[t-1]`, giới hạn mức dịch dự báo theo Kelvin. Không đọc weather tương lai, trạng thái simulator hoặc building/weather ID. Mỗi episode reset toàn bộ lịch sử.

Action áp suất chuẩn hóa dùng **0–2.000 Pa**, còn **200 Pa là sàn vật lý khi quạt chạy**. Bản mới lấy miền action từ metadata. Không thay hằng số của champion cũ vì sẽ làm mất đối chứng đã chấm.

## Thiết kế đánh giá

Train screen gồm 5 pairs cố định: building1/Fairbanks1, building1/Phoenix5, building2/Singapore1, building4/Denver2, building5/Atlanta6. Bốn cấu hình: champion; pressure reset; pressure reset + lead1; pressure reset + lead2 + margin0.3K. Mỗi episode đủ **8.640 bước**, seed42 và cùng simulator. Ghi riêng comfort/energy/carbon; tổng ba term phải khớp score.

Chọn cấu hình trên train, sau đó mới đánh giá cặp champion/candidate trên đủ 10 pairs buildings7/8. Panel7/8 đã được xem trong các thí nghiệm trước: đây là development validation, không phải test độc lập mới. Không fit/tune bằng hidden evaluation.

Gate dùng trước khi xuất bundle: mean giảm ít nhất5%, thắng ít nhất70% pairs, không pair nào thua hơn10%, và mean delta vẫn âm khi bỏ từng pair. Gate cuối phải có đủ10 pairs ×2 policies ×8.640 bước. Không đổi controller submission khi smoke hoặc chỉ một climate thắng.

Mỗi episode có receipt gắn manifest source/config/scenario/environment/seed/horizon. Cache bị thay đổi hoặc thiếu episode không được coi là kết quả hoàn chỉnh. Kết quả local và điểm Kaggle Public được ghi riêng.

## Chạy lại

```bash
.venv/bin/python scripts/run_efficiency_experiment.py --mode smoke --output results/efficiency-smoke-new
.venv/bin/python scripts/run_efficiency_experiment.py --mode screen --output results/efficiency-screen-new
# Chỉ chạy validation nếu train screen đạt gate. Kết quả Kaggle v1 phía dưới
# chưa có candidate đạt gate, vì vậy chưa chạy bước này cho v1.
```

Kaggle: import `notebooks/18_optimize_efficiency.ipynb`, chỉ gắn Competition, CPU/None, Internet Off. Chạy smoke; sau khi thành công, dùng session mới, đặt `MODE="full"`, Save & Run All. Notebook tự chọn theo train gate rồi kiểm tra10 pairs và chỉ tạo `efficiency_submission.json` khi gate cuối đạt. Gắn Output đó vào `notebooks/19_submit_efficiency.ipynb`. Không cần train MLP lại cho thí nghiệm này.

Rebuild: `.venv/bin/python scripts/build_efficiency_notebooks.py`.

## Nguồn nghiên cứu

- [Ross, Gordon & Bagnell — DAgger, 2011](https://arxiv.org/abs/1011.0686): hành động của policy làm thay đổi phân phối quan sát; imitation error thấp không tự bảo đảm chất lượng rollout. Đây là cơ sở cho việc đánh giá vòng kín, chưa phải bằng chứng nguyên nhân riêng của V5.
- [ASHRAE Guideline36, Addendum s, 2024](https://www.ashrae.org/file%20library/technical%20resources/standards%20and%20guidelines/standards%20addenda/g36_2021_s_20240229.pdf): reset static pressure và supply temperature theo nhu cầu zone. Phép biến đổi giữ lưu lượng ở đây được suy ra riêng từ phương trình simulator; chưa tuyên bố triển khai đầy đủ hay tuân thủ Guideline36.

## Kết quả và bàn giao đợt này

Người dùng chọn **bàn giao notebook để chạy trên Kaggle** sau khi đo tốc độ local. Các lượt full local đã được dừng; episode hoàn tất được giữ trong `results/efficiency-screen-v1/` và `results/heat-authority-screen-v1/`. Không coi chúng là một panel hoàn chỉnh.

| Policy | Scenario | Bước | Score | Ý nghĩa |
| --- | --- | ---: | ---: | --- |
| Champion | building1/Fairbanks1 | 8.640 | 0.082338513 | Đối chứng train đơn lẻ, không phải score Public hoặc mean5/10 |
| Champion | building1/Phoenix5 | 8.640 | 0.037589886 | Đối chứng train đơn lẻ |
| Champion | building1/Fairbanks1 | 2.880 | 0.093434272 | Tái lập horizon confirm của lần tối ưu cũ |
| Heat authority | building1/Fairbanks1 | 2.880 | 0.121855806 | Thua khoảng30,4%; không đưa vào notebook bàn giao |
| Champion | building4/Denver2 | 2.880 | 0.009922172 | Chỉ là baseline sàng lọc |

`Heat authority` tăng độ mở damper/van khi sưởi (`zone_damper_heat_k=1`, `heat_damper_thresh_k=0`, `reheat_full_k=1`, lead1), với các tham số còn lại giữ champion. Comfort và energy/carbon đều xấu hơn ở cặp đã hoàn tất. Không dùng kết quả ngắn này để tuyên bố hiệu quả cả tháng.

Local đo khoảng15 phút cho một episode building1 đủ30 ngày. Runtime Kaggle còn tùy máy; full notebook18 có20 episode train và, nếu chọn được candidate, thêm20 episode validation.

Đã chạy smoke thực trong simulator và smoke entry script theo cơ chế multiprocessing spawn/overlay của notebook18. Các kiểm thử kiểm tra công thức giữ lưu lượng, reset trạng thái, không sửa observation, gate từ chối smoke/thiếu dữ liệu/suy giảm, receipt hỏng và source/scenario thay đổi. Bản bàn giao lấy reward breakdown từ chính response của `env.step`, tránh tính lại sensor/occupancy chỉ để ghi log; có kiểm tra tái lập smoke sau thay đổi này.

Tại thời điểm bàn giao chưa có score candidate đủ30 ngày. Kết quả Kaggle hoàn tất sau đó được ghi dưới đây; vẫn chưa có Public mới và chưa đạt mục tiêu0,01.

## Kaggle notebook18 v1 hoàn tất — run378309374

Nguồn: [exp_quang_optimize, version1](https://www.kaggle.com/code/soraking2k6/exp-quang-optimize?scriptVersionId=378309374). Runtime **7.768 giây (2h09m28s)**; `MODE="full"`, `WORKERS=4`; hoàn thành20 episode:5 train pairs ×4 controller ×8.640 bước. Đã tải toàn bộ Output, kiểm tra20 receipt và SHA, xác nhận source3 module trùng bản local, tái tính report từ từng episode và đối chiếu tổng comfort/energy/carbon với score.

| Controller | Mean5 train | Thay đổi so champion | Thắng | Gate |
| --- | ---: | ---: | ---: | --- |
| champion | 0.030440097 | — | — | Đối chứng |
| pressure_reset | 0.029934130 | **giảm1,66%** | 4/5,1 hòa | Không đạt mức giảm>=5% |
| lead1 | 0.044767912 | tăng47,07% | 0/5 | Không đạt |
| lead2_margin03 | 0.042045537 | tăng38,13% | 0/5 | Không đạt |

Không có candidate vượt train gate, nên **validation10 không chạy** và **không xuất `efficiency_submission.json`**. Đây là một thí nghiệm hoàn tất với kết quả âm cho hai biến thể lead; không phải lỗi runtime hoặc thiếu bước. **Không chạy notebook19 cho Output này. Không hạ gate để biến kết quả1,66% thành bản đã được xác nhận.**

### Những gì kết quả cho thấy

- Pressure reset gần như giữ nguyên comfort mean (`0.011290290` → `0.011289094`); energy giảm `0.009752451` → `0.009344234`, carbon giảm `0.009397356` → `0.009300802`. Đây là tín hiệu tiết kiệm nhỏ phù hợp mục tiêu của phép biến đổi giữ lưu lượng; chưa đủ để suy ra cải thiện trên hidden/Public.
- Fairbanks1 không thay đổi (`0.082338513` ở cả champion và pressure_reset) và đóng góp khoảng54,1% mean score của panel5. Vì thế giảm riêng công suất quạt không giải quyết được nút thắt lớn nhất trên panel này.
- Cả hai biến thể lead làm comfort mean tăng mạnh (`0.020716122` và `0.019380548`, so với `0.011290290`), đồng thời energy/carbon cũng tăng. Loại chúng khỏi ứng viên tiếp theo. Summary chưa đủ để khẳng định nguyên nhân chi tiết là dao động, quá điều chỉnh hay sai dự báo; cần trajectory nhiệt độ/action nếu điều tra sâu.
- Panel5 và điểm Public0,02122 là hai phép đánh giá khác nhau. Không báo mean train0,029934 như điểm Public mới.

Hướng nghiên cứu tiếp theo cần tối ưu trực tiếp các tham số điều khiển và đánh đổi comfort/energy ở đủ30 ngày, giữ pressure reset không lead làm một đối chứng. Chưa có số liệu cho phép hứa đạt0,01, và không nên chạy lại nguyên grid lead đã thất bại.

Bằng chứng nhỏ đã lưu trong repo: [report.json](evidence/efficiency-378309374/report.json), [per_scenario.csv](evidence/efficiency-378309374/per_scenario.csv), [provenance.json](evidence/efficiency-378309374/provenance.json). Toàn bộ Output nằm tại `artifacts/kaggle/exp-quang-optimize-378309374/` (không theo dõi bằng Git). Giữ submission Public0,02122 hiện tại.

## Nhật ký Quang đã cập nhật và vòng tìm kiếm tiếp theo

Đã cập nhật trực tiếp [thẻ Nhật ký Quang trên Google Docs](https://docs.google.com/document/d/1SCMpxPBIKTViorR_-ry1XxWO6ssqhk10e0wdSNTqZ9w/edit?tab=t.53s2vfun2i8i): Mốc15 ghi nhận Public MLP0,02122; Mốc16 ghi kết quả âm của notebook18; Mốc17 ghi thiết kế, kiểm thử và cách chạy notebook20. Ngày cập nhật được đổi thành05/12/2026 trong đúng thẻ này. Đã xuất lại để đối chiếu nội dung cũ và các mốc mới, xác nhận trạng thái đã lưu vào Drive. Biên nhận local: `artifacts/reward-search-smoke/diary_update_receipt.json`.

Notebook `20_search_full_reward.ipynb` tìm8 cấu hình trên6 tham số Plant, cố định pressure reset và lead0, bằng Latin hypercube. Các khoảng đặt trước: comfort_margin_k0.15–1.0; preheat_blend0.4–1.0; kp_cool0.1–0.45; ki0.002–0.04; reheat_full_k1.3–3.0; water_effort_weight0.5–1.2. Seed tìm kiếm20261205, seed simulator42. Không đổi các tham số khác của champion.

Sàng lọc theo mean+0.15×max trên2 train pairs Fairbanks1/Phoenix5, mọi episode8640 bước; sau đó đo3 ứng viên tốt nhất trên đủ5 train pairs cùng hai đối chứng. Candidate chỉ được chọn theo train gate trước khi vào development10. Mọi bước cuối dùng mean chính thức, không lấy objective sàng lọc thay metric. Không hạ gate5% để lấy pressure_reset1,66% làm bản đã xác nhận.

Tái dùng10 episode champion/pressure từ notebook18 chỉ khi126 hash file simulator/scenario, source,Python/packages,seed và horizon khớp. Cache có khóa tham số,scenario,seed,horizon,môi trường và lưu nguồn gốc của receipt. Khi không khớp sẽ tính lại baseline. Ngân sách mặc định với cache hợp lệ: tối đa25 episode train mới; nếu vượt gate, thêm20 validation. Input cũ gắn vào Kaggle không tự khôi phục Output20 vào working để resume; muốn resume sau session mới phải khôi phục đúng folder và giữ manifest tương thích.

Input cho notebook20: Competition + toàn bộ Output notebook18 V1/run378309374. CPU/None,Internet Off,4 worker. Chạy smoke rồi MODE=full trong session mới, Save & Run All. Chỉ khi có `reward-search-full/efficiency_submission.json` mới dùng notebook19 với Output20 để nộp. Hướng dẫn đầy đủ ở `notebooks/README.md`.

Đã qua62 kiểm thử và smoke entry script bằng simulator thật (4 episode ×288 bước). Các test kiểm tra cache, receipt, lấy mẫu, lựa chọn chỉ trên train, resume và từ chối smoke/bundle chưa đạt gate; không chứng minh khả năng cải thiện score. **Chưa chạy notebook20 full trên Kaggle; chưa có điểm Public mới hoặc bằng chứng đạt0,01.** Không khởi động lượt full local vì người dùng đã chọn chạy full trên Kaggle.

## Notebook20 V1/run378359282 hoàn tất — 05/12/2026

[Output Kaggle](https://www.kaggle.com/code/soraking2k6/exp-quang-reward-search/output?scriptVersionId=378359282)
ghi `complete_full_episodes`,8640 bước,5 train pairs;8 trial được sàng lọc trên2
pairs. Promote pressure_reset,trial_03,trial_05; bảng cuối có hai đối chứng và
hai trial mới trên đủ5 pairs. Runtime theo ảnh người dùng cung cấp1h48m55s.
Report ghi22 episode mới,18 cache hits,evidence_reused=true. Theo thiết kế,
10 episode baseline cũ được nhập; cache hits là số lượt truy cập, không phải
số episode cũ duy nhất.

| Controller | Mean5 train | Thay đổi score vs champion | Thắng | Gate |
| --- | ---: | ---: | ---: | --- |
| champion | 0.030440097 | — | — | Đối chứng |
| pressure_reset | 0.029934130 | -1,66% | 4/5,1 hòa | False |
| trial_03 | 0.030220214 | -0,72% | 3/5 | False |
| trial_05 | 0.034087056 | +11,98% | 2/5 | False |

Trial03 chưa đạt mức giảm5%,số cặp thắng hoặc leave-one-out: worst LOO delta
`+0.00011148247063801206`; worst relative regression3,25%. Nó còn xấu hơn
pressure reset khoảng0,956%. Trial05 worst regression43,57%. `selected=null`,
không có validation10 hoặc bundle; chưa dùng notebook19 và chưa có Public mới.
Giữ Public0,02122 hiện tại; mục tiêu0,01 chưa đạt.

Đã cập nhật trực tiếp **Mốc18 vào Nhật ký Quang** trên Google Docs, đọc lại để
kiểm tra nội dung cũ được giữ nguyên và mốc mới chỉ xuất hiện một lần. Bằng
chứng local: `experiments/evidence/reward-search-378359282/`. Các số được chép
từ JSON preview đã mở đủ các nhánh comparisons trên Kaggle và tính lại tỷ lệ;
chưa tải được archive nên không tuyên bố đã audit từng receipt/SHA của lượt này.
Đây là kết quả âm của tám điểm tìm kiếm, không phải bằng chứng tối ưu toàn cục
hay chứng minh bất khả thi đạt0,01. Cần phân tích trajectory nhiệt độ/action và
reward theo thời gian để đề xuất thay đổi cấu trúc có căn cứ.
