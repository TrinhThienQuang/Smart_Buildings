# Tiếp tục tối ưu notebook 24 — 11/12/2026

Mục tiêu được người dùng mở lại: chỉ bàn giao bản thay thế khi có bằng chứng
đủ thuyết phục cho khả năng Kaggle dưới 0,0095. Điểm Kaggle 22 là 0,01028;
ước lượng 24 khoảng 0,0096 vẫn chưa đủ. Không thay notebook đang dùng để nộp
trong lúc nghiên cứu. Không tải hay tích hợp solution của người khác.

## Những hướng đã loại trong lượt này

- V96: thử hệ số quên RLS 0,99 và 0,9995 so với 0,998 trên lệnh thực đã lưu
  của ba ca huấn luyện. Không có cải thiện RMSE đủ dùng; không chạy simulator.
- V97: chặn trị riêng covariance trong [1e-8, 1000] và giữ đối xứng. Việc này
  hạn chế lỗi số của hệ số 0,99 nhưng không cải thiện dự báo. Không tích hợp.
- V98: bốn lượt simulator chính thức, đủ 7 ngày/ca, seed 42, so với đúng
  prefix notebook 24 và cùng đầu vào ngoại sinh. Hệ số giá năng lượng 0,5
  làm loss lạnh tăng 0,0109%, nóng tăng 0,0157%. Hệ số 2 làm lạnh tăng 238,72%,
  nóng tăng 0,0403%. Giữ các thất bại và không kéo dài.
- V99: công thức thử N/39 làm loss Singapore tăng 0,2086%. Lý do chuẩn hóa
  ban đầu **thiếu số AHU K**: denominator năng lượng là c*K. Hệ số quy mô
  tương đối đúng là 4*N/(39*K), gần 1 trên các bố cục này. Kết quả chỉ loại
  công thức ngây thơ đã chạy, không loại chuẩn hóa đúng. Biên nhận sửa lý do
  ở `evidence/v99-normalized-effort-20261211/normalization-correction.json`.

## V100: tìm bốn cấu hình kết hợp

Lấy bốn điểm Latin hypercube với seed cố định trên ba tham số: thời gian
phục hồi làm mát 1–5 giờ, mức tích lạnh 0–4 K, giảm sưởi ngoài giờ 5–25 K.
Giữ nguyên mô hình nhiệt, tính reward, tham số còn lại và các lớp bảo vệ.
Không chọn tham số bằng điểm development hoặc suy điểm từ RMSE.

Đo lạnh đủ 14 ngày để có cả hồi nhiệt sau cuối tuần; đo nóng đủ 7 ngày.
Mỗi ca so với prefix cùng thời gian của notebook 24. Chỉ chọn một cấu hình
nếu mean relative gain hai ca >=1%, không ca nào thua quá1%, tăng comfort
component không quá0,0003. Ca lạnh trượt ràng buộc thì bỏ lượt nóng không
cần thiết. Đây là tiêu chí sàng nghiên cứu, không phải cách tính Public.

Cấu hình vượt sàng vẫn cần chạy trực tiếp đủ tháng trên bố cục/thời tiết/seed
khác trước khi ước lượng Kaggle. Không dùng lại tám hàng V78 như thể đã đo
bản mới. Chưa có kết luận dưới0,0095 và chưa tạo notebook thay thế.

Nguồn và kết quả được đóng riêng trong
`evidence/v100-joint-schedule-search-20261211/`. Trạng thái tiếp nối và handle
của các tiến trình ở `evidence/notebook24-optimization-20261211/state.json`;
phải poll handle để xác nhận còn sống, không suy từ chữ “running” trong file.

## Kết quả lạnh đủ 14 ngày của V100

Baseline notebook24:0,04911050330. Joint1:0,04979784871 (+1,400%loss);
joint2:0,04962036278 (+1,038%); joint3:0,04900259571 (giảm0,220%);
joint4:0,04939170781 (+0,573%). Joint1/2 trượt ràng buộc và không chạy nóng.
Joint3/4 đang được đo nóng đủ7ngày; chưa chọn bản mới. Không coi mức giảm
14ngày ở joint3 là mức giảm cả tháng hoặc điểm Public.

## V100 kết thúc; V101 đang chạy

Joint3 nóng:0,01216377064 vs24 0,01219078251, giảm0,2216%. Mean relative
gain hai ca0,22065%, dưới1%gate, không mở fullvalidation. Joint4 nóng giảm
0,0736% nhưng lạnh thua0,5726%, meanrelativegain âm. Không gộp các thời lượng
để suy điểm Public; tất cả các raw và thất bại đều được giữ.

V101 thử riêng hình dạng cooling ramp: power0,5 (dồn lạnh về cuối) và2
(dồn lạnh về đầu), giữ thời gian chuẩn bị/đích nhiệt/storage và mọi phần
khác của notebook24. Hai hottraining7dayrun đã launch. Đây là giả thuyết
điều khiển mới về tích nhiệt tường, không khẳng định saving từ mô hình.

## V102 kết thúc; V103/V104 đang chạy

Làm lạnh đồng bộ0,5/1K làm loss tăng3,374%/6,994%. AHUrunningfraction
đúng bằng baseline0,46180556; không tạo coasting. Không kéo dài nhánh.

V103 dùng gainb dự báo bằng trung bình0,5gainRLS riêng phòng và0,5
median(gain*relativearea)/relativearea. Hệ sốRLS riêng được lưu và khôi phục
trước mỗi lần nhận dạng; theta dùng dự báo/allocate/forecastqueues mới được
shrink. Không sửa covariance hoặc feed lệnh giả. V61 giảm14,8%RMSloggain
error nhưng trượt20%gate và chưa kiểm chứngreward; kết quả đó vẫn được giữ.
V103 là thí nghiệm điều khiển mới, không tuyên bốV61đãqualify. Chạy lạnh14ngày
và nóng7ngày để so loss thực trực tiếp với notebook24.

V104 đo notebook24 gốc đủ30ngày trên building8/Fairbanks8 và building7/Atlanta8,
hai hàng còn dùngproxyV78 trong dự đoán cũ. ControllerAST khớp notebook24
đã chỉnh trình bày; notebook không bị sửa. Mục đích là thay đúng hàngproxy
bằng kết quả đo thật, không coi baseline mới là thuật toán cải tiến.

## V103–V107: kết quả và cập nhật cơ sở dự đoán

V103 chỉ giảm loss0,0172% ở lạnh14ngày và0,0443% ở nóng7ngày; không kéo dài.
V104 đã đo thật notebook24 đủ30ngày: B8/Fairbanks8=0,0200766825140,
B7/Atlanta8=0,0057737726760. Thay hai proxy tương ứng cho projection hỗn hợp
0,0095304 (tỷ lệ trực tiếp),0,0096096 (hiệu chỉnh lịch sử), midpoint0,0095700.
Bảng này có4hàng tháng đo24thật và6proxyV78, không phải khoảng tin cậy hay
điểmKaggle. Chưa đạt mục tiêu.

V105 dùng đích từng phòng trong mẫu số lưu lượng sưởi thay đích nóng nhất
cảAHU. V106 giữ cả phương án cũ và mới, chọn theo physical_solution cost.
Hai bản cho cùng toàn bộ trajectorySHA trên lạnh14ngày:0,04877060080
vs24 0,04911050330, giảm0,6921%. Năng lượng/carbon giảm, comfort tăng nhẹ.
Mỗi bản khớp đủ2016lệnh ca nóng với24, được phép tái dùng đúng rawđó.
Ngưỡng1%screen riêng vẫn trượt; đây là partialimprovement đáng giữ cho
giả thuyết ghép mới, không sửa kết quả gate cũ hay xuất notebook.

V107 chẩn đoán việc tăngSAT khi khítrộn đã thấp hơnSAT để tránh compressor
cuối bước. Creditcực kỳlạcquan cốđịnhtrajectory<0,22% trên6profile; không
chạy policy thực cho nhánh nhỏ này, không gọi đó là saving đạt được.

## V108: một source ghép, đang đánh giá

Ghép V106 với coolingcurvepower0,5, giữ mọi tham số24 khác. Đủ2016lệnh
B1/Phoenix5 khớp rawlatecurveV101, tái dùng score0,01215004488
vs24 0,01219078251 (giảm0,3342%). B2/Singapore1 đã đo đủ7ngày:
0,00433756839 vs24 0,00433229619, thua0,1217%; không giấu hồi quy này.
Ba lượt30ngày B1/Fairbanks1, B8/Fairbanks8, B7/Atlanta8 còn đang chạy
qua handle ghi trongstate.json. Chưa có artifactnotebook mới. Nếu cần sửa
curve sau này, ưu tiên suy công thức theo buffer lạnh hiện có và đích cuối
giờ chuẩn bị, thay vì ngưỡng nhận dạng tên climate hoặc tuning riêngca.


## V108 hoàn tất; V109 bị loại; đo trực tiếp bảng development

V108 đủ tháng: B1/Fairbanks1=0,0417345404112; B8/Fairbanks8=0,0199130223971;
B7/Atlanta8=0,0057352863725. Pooled gain so với24=0,7167%. Projection còn
mượn8hàng của baseline/proxy: trực tiếp0,0095031, hiệu chỉnh0,0095851.
Chưa đủ bằng chứng dưới0,0095.

V109 sưởi dần2giờ thay1giờ với phân phối gió theo phòng: tháng B8/Fairbanks8
loss0,0201432967795, tăng0,3318% so với24 và tăng1,1564% so vớiV108.
Comfort giảm nhưng gas/carbon tăng; không kéo sang caB1. Hot2016lệnh khớp24.

V110 giữ coolingramp thường tuyến tính; chỉ uốn đường tích lạnh khi buffer
đủ để đích của bước5phút cuối vẫn trong uppercomfort thông thường.
Exponent suy từbuffer, chặn[0,5;1], không fit riêngclimate. Đo hot/tropical7ngày.

V111 cố định sourceV108, đo đủ30ngày trên8ca development chưa có kết quả
đúng source, dùng lại2ca đã đoV108. Mục đích loại toàn bộ proxy khỏi dự đoán,
không coi baseline/proxy là đo thực của candidate. Không thêm tham số từpanel.


## V110 bị loại; V111 đang thay toàn bộ proxy bằng điểm tháng thực

V110 hot7ngày=0,0121513660699 (giảm0,3233%vs24), tropical7ngày=0,0043425588827
(tăng0,2369%vs24). Cả hai đều thuaV108; không chọn biến thể này.
V111 đã đoV108 đủ30ngày: Denver5=0,0042657206883, Phoenix3=0,0055679279962;
giảm0,5882% và0,7025% so với proxyV78 từng dùng. So sánh đó không phải
gainvs24 vì hai hàngV78 chưa từng là24.

Sau thay đổi phiên công cụ, handleSingapore6=19161 không còn tồn tại;
progress dừng6048/8640 hơn400giây trong khi hai lượt kia đã hoàn tất.
Giữ nguyên input/progress dở dang và ghi interruption.json; chạy lại cùng
source/seed42 từreset, outputriêngsingapore_6-retry1. Không tính điểm dở dang.

V112 mới chuẩn bị source/protocol, CHƯA chạy: chỉ đổi dạng1h heatingramp
thànhsqrt(r), giữ đíchcuối và bảo vệphục hồi2h cho phòng rủiro. Một ca
lạnh30ngày đầu tiên cần giảm>=0,5%vsV108, comforttăng<=0,0001 mới mởca2.
Không thay source của bảngV111 khi các lượt còn đang chạy.


## V111 hoàn tất: 10/10 tháng đo trực tiếp, không còn proxy

Cùng sourceV108: mean0,00698461109931 vsV22 0,00760056453938, giảm8,1040%.
Cả10ca và cả5nhómthời tiết đều cải thiện so với22. B7/5climategiảm6,7589%;
B8/5climategiảm8,9901%. Dự đoán theoKaggle22=0,01028: tỷlệtrực tiếp
0,00944690380943; hiệu chỉnhlịch sử0,00953458765333. Đây là hai ước lượng
thô, không phải điểmPublic hay khoảngxác suất được hiệu chuẩn. Chúng nằm
hai phía0,0095 nên chưa gọi khả năngcao. Chưa xuấtnotebook.

V112 B1/Fairbanks1 đủ30ngày đang chạyhandle14391. Phải so tổngloss và
comfortcomponent với parentV108đã đo, không suy saving từ dạngramp.


## V112 kết thúc, không mở ca2

B1/Fairbanks1 đủ30ngày:0,0419663453209 vsV108 0,0417345404112,
loss tăng0,5554%. Comfort tăng0,000358697; energy/carbon giảm tổng0,000126892
nhưng không bù lại comfort. Trượt cả gain và comfortgate. Không kéo sang B8,
không thay notebook. Bản tốt nhất vẫnV108 với10ca đo trực tiếp ởV111.


## Bàn giao theo yêu cầu dừng tối ưu của người dùng

Người dùng chấp nhận ước lượng tương đối quanh0,0095, yêu cầu dùng bản tốt
nhất hiện có, cập nhật notebook24 và tự nộpKaggle. Đã cập nhật đúngV108;
không đưaV109/V110/V112hay các hướng bị loại vào bản cuối. Giữ trình bày
tiếngViệt, thêm mục phân phối sưởi theo phòng và sửa mục lục tương ứng.

ExecutableAST của controller trong notebook khớp toàn bộ sourceV108 đã đo
10ca đủtháng. Chạy lại6048lệnh trên lịch sử vật lý đã lưu:4032ca lạnh và2016
ca nóng, tất cả khớp chính xác; reset khớp lệnh đầu. Setup/gatewayKaggle
giữ nguyên, notebook không phụ thuộcmodel/file ngoài. Không nộpKaggle tự động.
Bảncuối: notebooks/24_submit_adaptive_opening.ipynb. Biênnhận và bản24cũ ở
evidence/notebook24-handoff-20261211. Dừng nghiên cứu sau bàn giao này.
