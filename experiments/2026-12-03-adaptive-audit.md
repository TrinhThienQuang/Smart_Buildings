# Sau Public 0.02128: cố định cấu hình và kiểm chứng cơ chế

Theo ảnh kết quả người dùng cung cấp ngày03/12/2026, `exp-quang-submit-adaptive` Version1 đạt Public **0.02128**, đã vượt mục tiêu0.05. Kết quả notebook11 ghi trong repo: `adaptive_optimized` mean validation10 **0.019837**, thắng Ridge10/10; `adaptive_default` **0.027047**, Ridge **0.047448**. Đây là các metric trên hai tập khác nhau, không thay thế cho nhau.

Mục tiêu tiếp theo là xác nhận cấu hình và có bằng chứng cho report trước khi tối ưu thêm. Bản thắng là **AdaptivePlantPolicy, tối ưu tham số theo reward bằng Evolution Strategies**, không dùng MLP. Kết quả MLP residual bất lợi trước đó vẫn là một phần thí nghiệm, không gán điểm0.02128 cho MLP.

## Việc thực hiện trên Kaggle

Giữ nguyên version submission12 đã chấm. Tải lưu toàn bộ Output của version11 đã dùng cho submission đó; file quan trọng gồm `adaptive-opt-full/best_config.json`, `optimization_report.json`, `adaptive-val-full/`, và `adaptive_plant_runtime/`. Chọn đúng version Input cũ, không chạy lại optimizer11 để tạo lại cấu hình. Nếu bản12 có sửa policy thủ công khác notebook11 thì cần đối chiếu trước; notebook13 chỉ xác nhận source/config thuộc artifact11, không tự đọc version submission đã nộp.

Tạo notebook mới, import **`13_audit_frozen_adaptive.ipynb`**. Chỉ cần hai Input:

1. **Smart Buildings Competition**.
2. **Toàn bộ Output đúng version của `exp-quang-adaptive-plant-opt` đã dùng cho bản12**; theo log hiện có là run376954461. Nếu dùng version khác cho bản12 thì chọn đúng version đó, không chọn mới nhất chỉ theo tên.

Chọn CPU/Accelerator None và Internet Off. Không cần Ridge, MLP hoặc rollout dataset.

### Hôm nay: kiểm tra trên panel chưa dùng ở optimizer

Đầu tiên giữ `MODE="smoke"` để kiểm tra2 kịch bản ×4 controller ×288 bước. Sau khi thành công, đổi thành `MODE="generalization"` và Save Version → Save & Run All. Chỉ khởi động một saved run.

Notebook đọc `optimization_report.json`, lấy20 cặp của buildings1/2/4/5 trừ đi panel tối ưu thực tế. Với run11 hiện có8 cặp, còn12 cặp, gồm24 episode đủ8640 bước cho hai controller: cấu hình tối ưu cố định và adaptive mặc định. Dự trù3–4 giờ CPU theo tốc độ các thí nghiệm trước, không phải cam kết runtime.

Panel này chưa dùng trong vòng optimizer được ghi ở artifact11, nhưng không phải building mới hoặc hidden test. Không tuning trên panel này nếu muốn giữ vai trò xác nhận. Không được gọi đây là independent final test của cả quá trình nghiên cứu.

Đọc `audit_report.json` (`status=complete_generalization`), `per_scenario.csv`, `paired_comparison.csv`; xem từng khí hậu và các term comfort/energy/carbon chuẩn hóa. Chưa có kết quả của phép kiểm tra này tại lúc viết. Không suy ra tiết kiệm kWh hoặc kgCO2 từ các term chuẩn hóa.

### Sau đó: ablation phục vụ report

Dùng lần chạy riêng `MODE="ablation"`,10 kịch bản buildings7/8 ×4 controller ×8640 bước, dự trù5–7 giờ CPU:

| Controller | Thay đổi so với cấu hình tối ưu đã cố định |
| --- | --- |
| `frozen_optimized` | Giữ nguyên source và toàn bộ tham số từ artifact11 |
| `no_lookahead` | Cho comfort_soon bằng comfort_now trong bản sao observation; không còn tín hiệu trước giờ làm |
| `no_damping` | Bỏ EMA của supply command và pressure; max_du=2 để bỏ slew limit trên miền[-1,1] |
| `coupled_heat_pressure` | Chỉ bỏ nhánh tách áp suất quạt khi sưởi lạnh; dùng pressure theo effort trong mọi khí hậu |

Ba phép loại bỏ không re-optimize tham số. Delta `variant_minus_frozen` dương nghĩa là tắt cơ chế đó làm loss tăng; âm nghĩa là biến thể tốt hơn trên panel đã đo. Các cơ chế tương tác, không cộng ba delta thành đóng góp tổng. `max_du=2` ở ablation là override để loại bỏ hoàn toàn giới hạn bước nhảy, nằm ngoài miền tìm kiếm optimizer cũ một cách chủ ý.

Không dùng một smoke ngắn để đánh giá comfort hoặc hiệu quả. Không tự submit một ablation chỉ vì nó thắng một khí hậu. Nếu muốn cải thiện thêm sau xác nhận, xây một vòng tìm kiếm nhỏ trên tập phát triển, giữ cấu hình0.02128 làm đối chứng và đánh giá đủ30 ngày; không chỉ tối ưu Fairbanks8 rồi báo mean10 như test độc lập.

## Tính toàn vẹn và đầu ra

Notebook13 bắt buộc file config đầy đủ và source archived của notebook11. Nó đối chiếu hash config với validation manifest, hash bộ source với digest của lần validation, `chosen_config` với optimizer report, và status/gate đầy đủ. Không có fallback sang config mặc định hoặc tự chọn smoke. Nhiều bản best_config phải được phân biệt bằng `CONFIG_PATH` rõ ràng.

Output của mỗi mode có `frozen_artifact/best_config.json`, `adaptive_plant_policy.py`, manifest, receipt từng episode, CSV đầy đủ, time series và chart từ evaluator. Receipt chỉ được dùng lại khi source/config/scenario/môi trường/horizon khớp; sau khi Kaggle xóa session cần khôi phục toàn bộ output vào thư mục working, gắn Input đơn lẻ không tự resume.

Không đổi source/param của bản11 hoặc12 trong bước này. Không tự thao tác Kaggle, không chỉnh nhật ký Google Docs. Sau khi có số liệu, phần report nên trình bày: PID → Ridge → MLP (negative result) → adaptive mặc định → adaptive tối ưu; cùng bảng ablation và giới hạn Public/private/generalization.

## Kiểm tra triển khai

Các test kiểm tra cấu hình tối ưu giữ nguyên từng action, loại bỏ đúng cơ chế,12 cặp tách khỏi panel optimizer8 cặp, từ chối config/source thay đổi so với manifest, resume và từ chối cache bị trộn. Test bằng fixture/smoke chỉ xác nhận pipeline, không phải kết quả hiệu quả mới.
