
# Tiếp tục quá trình nghiên cứu và hoàn thiện notebook 23–25

Phần bổ sung ngày 12/12/2026, tiếp sau Mốc 80. Các mã V47–V114 dưới đây là mã thử nghiệm trong quá trình nghiên cứu, khác với số thứ tự notebook đem nộp. Những kết luận chưa đạt ở các mốc trước được giữ nguyên theo thời điểm ghi nhận.

## Mốc 81 (11/12) — Kết quả V47 và các cơ hội tiết kiệm ban đầu

Thử nhắm dải nhiệt ở cuối khoảng điều khiển của V47 đã hoàn tất trên Fairbanks trong 4.608 bước. Điểm local giảm từ 0,04663905 xuống 0,04651161, tương ứng 0,273% so với V32. Có 10 lần chuyển sang giờ làm việc và 9 lần chuyển sang ngoài giờ đúng lịch, không có lần nhận dạng sai. Tuy vậy, mức giảm chưa đạt ngưỡng 1% đã đặt cho thử nghiệm này nên chưa chọn làm bản mới.

V48 xét thay đổi tỷ lệ gió hồi khi vẫn giữ nhiệt độ gió cấp. V51 xét chuyển tiêu thụ sang giờ có giá hoặc phát thải thấp hơn. V53 xét bám sát biên nhiệt độ trong giờ có người. V55 xét đổi đồng thời nhiệt độ cấp và lưu lượng nhưng giữ cùng lượng nhiệt cấp cho phòng. Tiềm năng gộp trên các quỹ đạo đã xem lần lượt chỉ khoảng 0,254%, 0,406%, 0,579% và 0,185%, với giả định riêng của từng phép tính. Các mức này là chẩn đoán trên dữ liệu cũ và không cộng lại thành mức giảm của một bộ điều khiển.

Bằng chứng nằm trong các thư mục v47-meter-transition, v48-mixed-air-opportunity, v51-tariff-shift, v53-occupied-tracking và v55-equivalent-cooling của ngày 11/12.

## Mốc 82 (11/12) — Nhiệt tiêu thụ ở phòng vắng chưa đồng nghĩa với tiết kiệm thực

V49 cho thấy các phòng vắng lâu vẫn chiếm phần đáng kể trong năng lượng đang tiêu thụ. Sau đó V50 thử nới nhiệt riêng cho phòng vắng trong các nhánh mô phỏng có cùng điều kiện ngoại sinh. Mức cải thiện đạt khoảng 0,256% ở Fairbanks và 1,821% ở Phoenix, gộp khoảng 0,628%. Một phần tiết kiệm bị bù lại khi các phòng cần phục hồi nhiệt. Kết quả chưa đạt tiêu chí chọn hướng này.

V52 thử dùng sai số ở những buổi mở cửa trước để hiệu chỉnh buổi kế tiếp. Sai số dự báo gộp chỉ giảm khoảng 2,42% trên dữ liệu xét, chưa đủ để chọn phương án. Điều này dẫn đến việc tách rõ phục hồi sau một đêm ngắn với phục hồi sau cuối tuần, thay vì dùng chung một quy tắc.

## Mốc 83 (11/12) — Giảm sưởi khi còn xa giờ mở và đo cả ngày làm việc sau đó

V54 hạ thêm mức sưởi ngoài giờ khi còn nhiều thời gian trước lần mở cửa tiếp theo, rồi đưa mức nhiệt trở lại trước giai đoạn chuẩn bị. V56 kéo dài phép đo để tính cả những buổi có người sau kỳ nghỉ. Trong 5.184 bước ở ca lạnh đã xét, phương án này đạt 0,05058299 so với V32 là 0,05158151, giảm khoảng 1,936%. So với V22 trên cùng thời lượng, mức giảm khoảng 5,153%.

Phạt tiện nghi vẫn tăng khoảng 0,00037479 so với V32 dù tổng điểm tốt hơn. Vì vậy cần bổ sung hồi nhiệt có chọn lọc cho các phòng mất nhiệt nhiều, đồng thời giữ toàn bộ chi phí sáng hôm sau trong đánh giá. Không chỉ lấy mức giảm năng lượng của cuối tuần làm kết quả.

## Mốc 84 (11/12) — Dùng mặt bằng để chọn phòng cần hồi nhiệt sớm

V57 học dự báo mức thiếu nhiệt trước giờ mở từ lịch sử vận hành. V58 chỉ sưởi sớm một số phòng có rủi ro cao nhưng chưa tốt hơn V54 và còn tăng phạt tiện nghi. V59 bổ sung đặc trưng mặt bằng, như diện tích tương đối và mức tiếp xúc với bên ngoài. Khi kết hợp với thời gian vắng dài trong V60, ca lạnh 5.184 bước đạt 0,05006379, cải thiện 2,942% so với V32 và 1,026% so với V54.

V63 đo đủ tháng trên năm cặp huấn luyện. Điểm trung bình giảm từ 0,01473697 của V22 xuống 0,01399422, tương ứng 5,040%, thắng cả năm cặp. V65 mở rộng sang các ca thay đổi điều kiện và hai tòa nhà dùng để đánh giá phát triển. Mức giảm trên 10 ca phát triển là 6,287%, thắng 8/10, vẫn chưa đạt ngưỡng 10% của kế hoạch lúc đó.

V64 đối chiếu thêm với quy tắc đơn giản dựa trên mức thiếu nhiệt quan sát được. Ở ca lạnh đầu tiên, quy tắc đơn giản tạo cùng hành động với mô hình học. Vì vậy chưa thể quy toàn bộ lợi ích cho độ phức tạp của mô hình cây. Việc dùng mô hình vẫn cần được đánh giá bằng lệnh thực và tổng điểm trên nhiều mặt bằng.

## Mốc 85 (11/12) — Các hướng tích nhiệt, tích lạnh chưa tạo lợi ích đủ lớn

V61 thử suy hệ số đáp ứng nhiệt từ đặc trưng mặt bằng, giảm khoảng 14,79% sai số của đại lượng đang xét nhưng chưa đạt ngưỡng dự báo đã đặt. V62 thử tìm thời điểm dùng khí trời để tích lạnh, cơ hội quan sát được còn nhỏ. V66 xét khả năng chuyển tải sang lúc nhiệt độ ngoài trời thuận lợi hơn và cho tiềm năng lý thuyết khoảng 2,70%, nhưng còn giả định giữ nguyên tải và trạng thái phòng.

V67 đưa thêm giới hạn lượng lạnh có thể nạp và sử dụng, sau khi trừ chi phí nạp thì lợi ích ở ca Phoenix còn rất nhỏ. V70 thử tích nhiệt đồng bộ theo nhóm AHU để sau đó có thể nghỉ cả cụm, tiềm năng ròng trong chẩn đoán chỉ khoảng 0,104% điểm ca lạnh. Những kết quả này giúp loại các phương án có chi phí nạp lớn hoặc ít cơ hội sử dụng lượng nhiệt đã tích.

V71 cũng cho thấy không thể mặc định tắt sớm 30–60 phút cuối buổi. Nhiều phòng đang ở sát biên tiện nghi và trôi nhiệt nhanh khi ngừng cấp khí. Tham số end_coast cũ không tác động tới dải riêng của phòng khi cảm biến setpoint hợp lệ, nên chỉ tăng tham số này cũng chưa thực hiện được một chính sách nghỉ cuối buổi.

## Mốc 86 (11/12) — Dự báo chính xác hơn chưa đủ để thay bộ điều khiển

V68–V69 thử hiệu chỉnh trạng thái trễ và dùng sai số vừa quan sát để bù dự báo. V72–V74 xét tương tác giữa các phòng, đáp ứng có nhớ của nguồn nhiệt và ảnh hưởng của các lệnh trước. V76 bổ sung nguồn nhiệt từ phòng lân cận, V77 đưa chuỗi lệnh dự kiến vào dự báo nhiều bước. Các mô hình có cải thiện ở một số cách chấm nhưng chưa thỏa đồng thời các yêu cầu ở đoạn chuyển chế độ và dữ liệu kiểm tra. Chưa chọn các mô hình này cho suy luận của notebook.

V75 rà lại đơn vị và hệ số của hàm chi phí phân phối tải. Đối chiếu đủ 43.200 lệnh cho thấy không có lỗi chuẩn hóa lớn đủ giải thích khoảng cách điểm còn thiếu. Số trường hợp có thể bỏ sưởi chỉ nhờ sửa cách định giá cận biên quá ít. Chuyển trọng tâm sang cách vận hành đầu buổi và lượng nhiệt chuẩn bị, thay vì tiếp tục đổi hệ số giá năng lượng nhỏ lẻ.

## Mốc 87 (11/12) — Giữ dải làm mát trong lúc cảm biến đầu giờ chưa ghi nhận người

Hai ca hồi quy trong bộ phát triển có liên quan đến việc chuyển sang dải nhiệt rộng quá sớm khi số người quan sát được còn bằng 0. V78 bổ sung bảo vệ làm mát đầu buổi để hạn chế tình trạng này.

Sau khi đo và kiểm tra dữ liệu, mức giảm của V78 so với V22 là 5,023% trên tập huấn luyện, 6,171% trên nhóm thay đổi điều kiện và 6,743% trên 10 ca phát triển, thắng cả 10 ca phát triển. Ngưỡng phát triển 10% ban đầu vẫn chưa đạt. Kết quả này được giữ làm nền cho các thử nghiệm tiếp theo, chưa tự nó chứng minh điểm Kaggle dưới 0,0095.

## Mốc 88 (11/12) — Mô hình học sai số có tiến bộ ở dự báo nhưng tác động điều khiển nhỏ

V79 học phần sai số dự báo có xét lệnh điều khiển. Trên dữ liệu phát triển thông thường đã lưu, RMSE gộp giảm khoảng 30,85%. V80 kiểm tra tám thay đổi lệnh ở hai ca ấm, sai số dự báo đáp ứng giảm khoảng 15,12%. Đây là tiến bộ của mô hình dự báo trong phạm vi đã xét.

Khi dùng mô hình để chọn lệnh, V81 không tạo thêm cải thiện trên phép thử phản hồi 10 ngày. V83 hiệu chỉnh nhiệt độ đích chỉ giảm khoảng 0,030% tổng điểm, V85 tập trung vào giai đoạn chuyển chế độ giảm khoảng 0,085%, đều dưới ngưỡng 0,5% đã đặt cho lượt sàng này. V84 dùng để phân tích sai số theo giai đoạn, không tạo điểm điều khiển mới.

V82 cho thấy cửa sổ đưa nhiệt ngoài giờ trở lại mức cũ chỉ có tiềm năng nhỏ trên dữ liệu lạnh. V86 sửa dải nhiệt khi vắng ngắn nhưng khớp toàn bộ lệnh và điểm của phương án nền trên năm ca tháng, nên không có lợi ích thực từ thay đổi đó. V87 thử dự đoán nhu cầu tiện nghi theo phòng nhưng chưa vượt mô hình đối chứng đủ tốt. Không đưa các mô hình này vào bản nộp.

## Mốc 89 (11/12) — Bảo vệ sưởi đầu giờ và bù tải theo phản hồi đã đến

V88 phân tích phạt tiện nghi đầu buổi. V89 thử thêm bảo vệ sưởi khi cảm biến chưa ghi nhận người, giúp hai ca phát triển nhưng làm Fairbanks 1 xấu đi khoảng 0,166%. V91 yêu cầu tòa nhà từng có người trước đó để giới hạn bảo vệ, giảm hồi quy ở ca này xuống khoảng 0,109%. Ngưỡng chọn trên cả năm ca huấn luyện của từng phương án vẫn chưa đạt.

V90 tìm cơ hội giảm hai bước chờ sau khi mọi người rời đi nhưng không có lần kích hoạt phù hợp trên dữ liệu đang xét. V92 phân tích điểm theo giai đoạn và chỉ ra các khoản phạt đầu buổi đáng xem tiếp. V93 thử hoàn tất chuẩn bị sớm hơn một bước, mức giảm gộp ba ca tháng khoảng 0,073%, dưới ngưỡng 0,5%.

V94 học bù tải ở hai bước đầu từ sai số nhiệt độ đã đến sau độ trễ cảm biến. Ba ca tháng đều cải thiện, gộp khoảng 0,297%, vẫn dưới ngưỡng của thử nghiệm riêng. V95 mở rộng ý tưởng sang giai đoạn chuẩn bị. Đây là cơ sở để xây dựng phần bù theo từng giai đoạn cho notebook sau. Không cộng các tỷ lệ cải thiện riêng lẻ để suy ra hiệu quả của bản ghép.

## Mốc 90 (11/12) — Ghép và bàn giao notebook 23

Theo yêu cầu chọn một ứng viên có cơ sở để nộp sớm, notebook 23 ghép nền V78, phần bù tải đầu giờ V94 và bảo vệ sưởi có điều kiện V91. Trước khi bàn giao đã kiểm tra cấu trúc notebook, mã độc lập, kích thước lệnh, khởi tạo lại và lớp kết nối bộ chấm. Khi đó chưa đo đủ toàn bộ tập ca cho chính bản ghép, nên không coi các kết quả của từng thành phần là điểm của notebook 23.

Tệp được bàn giao là notebooks/23_candidate_startup_load.ipynb, nộp trên Kaggle với tên exp-quang-thermal-v23-startup-guard. Phần lời dẫn và chú thích được sửa cho rõ cách vận hành. Quang tự thực hiện nộp. Điểm Kaggle của bản này sau đó được xác nhận là 0,00965.

## Mốc 91 (11/12) — Từ notebook 23 sang bản 24 ban đầu

Thử thêm bù tải theo từng thời điểm chuẩn bị và đầu buổi. Mỗi dự báo chỉ được chấm khi phản hồi nhiệt độ tương ứng đã đến, lấy trung vị các buổi trước và giảm mức bù nếu các mẫu phân tán. Khi mới chỉ thêm phần này, hai ca đủ tháng so với notebook 23 chỉ cải thiện gộp khoảng 0,069%, nên chưa phải thay đổi lớn.

Một phương án điều khiển làm mát nhìn trước hai bước được thử trên lịch sử 7 ngày, có 185 lần xét nhưng không chọn lệnh mới lần nào, nên dừng. Sau đó bổ sung dự trữ lạnh cho vài buổi đầu chưa có đủ mẫu và học khoảng chờ đến khi cảm biến ghi nhận người. Bản kết hợp ban đầu cho cải thiện ở các ca đã so với notebook 23, với thời lượng riêng từ 7 đến 30 ngày.

Các tên submission24, submission25, submission27 và submission28 trong thư mục nghiên cứu là các nhánh ứng viên của quá trình này. Chúng không đồng nghĩa với các notebook 24 và 25 cuối cùng được chọn để nộp.

## Mốc 92 (11/12) — Tạo môi trường local và chỉnh cách trình bày notebook

Tạo môi trường .venv-final24 trên laptop với Python 3.12.14, NumPy 2.0.2, SciPy 1.16.3, Numba 0.60.0, pandas 2.3.3 và Gymnasium 1.2.0. Chạy mô phỏng gốc, giữ một luồng cho các thư viện tính toán và đối chiếu cùng seed, cùng trạng thái đầu và các tín hiệu ngoại sinh. Các lượt tháng có 8.640 bước.

Notebook được chia thành các mục về dữ liệu đầu vào, mô hình nhiệt, lịch vận hành, hồi nhiệt và kết nối Kaggle. Chú thích tiếng Việt giải thích lý do của từng phần. Việc chỉnh trình bày được đối chiếu với logic đang dùng, tránh làm thay đổi hành vi trong lúc sửa câu chữ.

Ở bước này, local V22 là đúng bộ điều khiển của notebook 22 dùng làm đối chứng. Điểm Kaggle 0,01028 của notebook 22 chỉ dùng làm mốc tham khảo để quy đổi, không thay thế điểm local của từng kịch bản.

## Mốc 93 (11/12) — Rà thêm các hướng V96–V107 trước khi chốt 24

V96 đổi tốc độ quên của mô hình cập nhật trực tuyến và V97 ổn định ma trận hiệp phương sai nhưng chưa cải thiện dự báo đủ dùng. V98 thay trọng số năng lượng làm tổng điểm xấu hơn. V99 thử chuẩn hóa theo quy mô, sau đó phát hiện cần tính cả số AHU; công thức đơn giản ban đầu bị loại, không suy rằng mọi cách chuẩn hóa đều sai.

V100 thử bốn cấu hình phối hợp thời gian chuẩn bị, lượng tích lạnh và mức giảm sưởi ngoài giờ. Cấu hình tốt nhất ở hai ca sàng chỉ cải thiện trung bình tương đối khoảng 0,221%, nên không chọn. V102 tăng làm mát đồng bộ 0,5 K và 1 K làm tổng điểm tăng khoảng 3,37% và 6,99%. V103 kết hợp hệ số nhiệt học theo diện tích với hệ số đang học riêng từng phòng chỉ cải thiện rất nhỏ. V104 đo lại các ca còn dùng kết quả của bản trước để thay bằng số đo đúng nguồn.

Hai hướng hữu ích hơn là V101 đổi hình dạng quỹ đạo làm mát để dồn phần lớn việc làm mát về cuối giai đoạn chuẩn bị, và V105–V106 tính lưu lượng sưởi theo ngưỡng riêng của mỗi phòng. V106 giữ cả phương án cũ và mới rồi chọn bằng cùng cách tính đáp ứng vật lý. V107 tiếp tục ước tính cơ hội khi nới lựa chọn nhiệt độ gió cấp trên các quỹ đạo đã lưu; chưa có bằng chứng lợi ích đủ lớn để đưa thành một thay đổi điều khiển mới.

## Mốc 94 (11/12) — Chọn V108 làm notebook 24 final

V108 kết hợp phân phối sưởi theo phòng của V106 với quỹ đạo làm mát của V101. Trên 10 ca phát triển đủ tháng với đúng cùng mã nguồn, điểm local trung bình là 0,00698461, so với V22 là 0,00760056, cải thiện 8,104%. Cả 10 ca và cả năm nhóm thời tiết đều tốt hơn V22. Đây là kết quả trên bộ phát triển đã dùng nhiều lần trong nghiên cứu.

Các hướng chạy sau không thay bản được chọn. V109 kéo dài sưởi dần từ một lên hai giờ làm ca lạnh xấu hơn. V110 điều chỉnh quỹ đạo làm mát theo lượng lạnh dự trữ còn lại thua V108 ở các ca nóng và nhiệt đới đã xét. V112 đổi đường sưởi một giờ sang dạng căn bậc hai làm Fairbanks 1 tăng tổng điểm khoảng 0,555%. V113 kiểm tra thêm tín hiệu lịch nhưng không có cơ hội kích hoạt phù hợp. V111 là lượt đo V108 đủ tháng để thay hết các hàng còn lấy từ bản khác.

Theo yêu cầu dừng tối ưu và lấy bản tốt nhất đang có, đã đưa đúng V108 vào notebooks/24_submit_adaptive_opening.ipynb. Mã thực thi khớp bản đã đo, 6.048 lệnh trên lịch sử lạnh và nóng khớp sau đóng gói, phần thiết lập và kết nối bộ chấm giữ nguyên. Quang tự nộp notebook 24.

## Mốc 95 (11–12/12) — Dùng điểm thật để hiệu chỉnh dự đoán

| Notebook | Điểm Public đã xác nhận |
| --- | --- |
| 22 | 0,01028 |
| 23 | 0,00965 |
| 24 final | 0,00958 |

Khi chưa có điểm 23, dự đoán bản 24 dựa vào điểm 22 và mức giảm trên bộ phát triển từng nghiêng về khoảng 0,00949. Sau khi có điểm thật 23 là 0,00965, các so sánh gần hơn cho dự đoán khoảng 0,00957–0,00958. Kết quả Kaggle 24 sau đó là 0,00958. Dự đoán cũ từ mốc 22 đã hơi lạc quan; mốc 23 gần bản đang xét hơn nên giúp hiệu chỉnh sát hơn.

Các con số local được so trên cùng ca và cùng thời lượng. Khi có cả ca 7, 14 và 30 ngày, không trộn các điểm thô thành một điểm mô phỏng chung. Điểm Public được ghi riêng, là kết quả thật của lần nộp trên Kaggle.

## Mốc 96 (12/12) — Mở lại tối ưu và nghiên cứu nước nóng cùng thời điểm đóng cửa

Sau khi có điểm 0,00958, yêu cầu mới là tìm bản cuối tốt nhất trong các hướng có cơ sở, không còn lấy 0,0095 làm điều kiện bắt buộc. Ban đầu chỉ nghiên cứu để bàn giao, sau đó tiếp tục triển khai và chạy trực tiếp trên laptop theo yêu cầu.

V114 rà lại 10 quỹ đạo của V108 và phát hiện một số ca giữ nước ở 350 K rất lâu dù nhu cầu sưởi thấp. Ở Phoenix 3, bơm không bật lần nào suốt tháng nhưng mục tiêu nước vẫn ở 350 K. Hạ nước khi tải thấp có thể giảm thất thoát qua bình, còn khi tải cao phải giữ đủ nhiệt để tránh tăng điện bơm hoặc thiếu công suất sưởi.

Cơ hội thứ hai là ngừng AHU và bơm đúng bước kết thúc giờ làm việc. Cờ lịch nhìn trước một giờ cùng nhịp lấy mẫu 5 phút cho phép nhận biết bước này. Cách này chỉ bỏ một bước ở ranh giới đóng cửa, khác với tắt sớm cả 30–60 phút đã xem trước đó. Mọi ảnh hưởng đến phục hồi ngày kế tiếp vẫn phải được tính trong lượt chạy đủ tháng.

## Mốc 97 (12/12) — Kết quả chạy thực và hoàn thiện ba thay đổi cho notebook 25

Bản trung gian điều chỉnh nước theo tải và nghỉ đúng bước đóng cửa đã chạy đủ 30 ngày trên 10 ca. Điểm trung bình giảm từ 0,00698461 xuống 0,00692413, cải thiện 0,866%, cả 10 ca đều tốt hơn notebook 24.

Bổ sung điều chỉnh tỷ lệ gió ngoài khi gió ngoài mát hơn gió hồi và phần điện máy nén giảm đủ bù điện quạt thải tăng thêm. Ở Denver 6, phép chạy đủ tháng đạt 0,00300847 so với notebook 24 là 0,00319481, giảm 5,833%. Riêng thêm điều chỉnh gió ngoài giảm tiếp 1,437% so với bản trung gian, trong khi toàn bộ nhiệt độ phòng giữa hai bản khớp nhau.

Rà cuối kỳ cho thấy môi trường có thể cần một lệnh ở ranh giới kết thúc. Bản cuối giữ nhiệt dự phòng khi áp suất bơm cao, thay vì hạ nước cứng ở mọi ca. Fairbanks 8 vì vậy giảm 0,206% so với bản 24, thấp hơn mức 0,326% của bản trung gian nhưng giữ đủ nhiệt trong bình khi đang có tải sưởi cao.

## Mốc 98 (12/12) — Kết quả bản 25, giới hạn dự đoán và bàn giao

| Thời tiết | Local bản 24 | Local bản 25 | Mức giảm | Cơ sở kết quả 25 |
| --- | --- | --- | --- | --- |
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

Tệp bàn giao là notebooks/25_submit_thermal_control.ipynb, gồm 26 ô. Đã dọn các nhánh mã không dùng, gộp phần phân phối tải trùng nhau, sửa lời dẫn và mục lục tiếng Việt. Các ô điều khiển khớp mã thử nghiệm. Giao diện Policy đã được kiểm tra với 3.600 lệnh trên sáu mặt bằng và kiểm tra khởi tạo lại. Thiết lập nộp dùng dữ liệu Smart Buildings Competition, CPU và Internet tắt. Trên ảnh editor Quang gửi, notebook có tên exp-quang-thermal-control và các thiết lập này đã đúng.

Quang tự lưu phiên bản bằng Save & Run All và nộp Kaggle. Tại thời điểm cập nhật nhật ký chưa nhận được điểm Public của notebook 25. Khi chia sẻ bài cho thầy, hướng dẫn giữ notebook riêng tư và thêm đúng tài khoản thầy với quyền xem. Chưa có xác nhận rằng đã cấp quyền hoặc hoàn tất chấm bản 25.

Bằng chứng cho phần cuối nằm trong experiments/evidence/notebook25-20261212, gồm các lượt balanced, air, final, selection.json, report.json và contract.json. Báo cáo dễ đọc ở experiments/2026-12-12-notebook25-final.md. Nhật ký giữ nguyên các kết quả bị loại và các dự đoán trước đây để phản ánh đúng diễn biến nghiên cứu.
