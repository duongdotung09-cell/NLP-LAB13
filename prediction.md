# Prediction

Các dự đoán dưới đây được ghi trước khi chạy thực nghiệm. Hệ thống: agent với Qwen2.5-1.5B-Instruct (greedy), 3 tools chính calculator, retrieve (Dense retrieval của LAB 12), lookup; test set 80 task.

## Prediction 1 - Agent có luôn chọn đúng tool không?

Không. Với câu hỏi rõ ràng (phép tính thuần, câu có "according to the course documents", câu có document id) agent sẽ chọn đúng ở phần lớn trường hợp, dự đoán tool selection accuracy của từng loại single-tool khoảng 0.85-0.95. Lỗi sẽ tập trung ở multi-step: agent dừng sau tool đầu tiên (thiếu tool), hoặc bỏ qua tool và tự tính nhẩm hay tự trả lời từ trí nhớ với câu kiến thức phổ biến. Model 1.5B nhỏ nên dự đoán tool selection accuracy của nhóm multi-step chỉ khoảng 0.5-0.7.

## Prediction 2 - Hai tool có mô tả gần giống nhau

LLM chỉ biết tool qua name và description, nên khi hai description gần giống nhau nó không còn căn cứ để phân biệt. Agent sẽ chọn gần như ngẫu nhiên hoặc theo thói quen (thường là tool đứng trước hay có tên quen hơn). Ví dụ retrieve và search, hoặc retrieve và define đều "tìm thông tin": agent có thể gọi search (chỉ trả về tiêu đề) thay cho retrieve, nhận observation thiếu nội dung, rồi phải gọi thêm tool (tăng số bước) hoặc trả lời sai.

## Prediction 3 - Quá nhiều tools

Có. Mỗi tool thêm vào làm prompt dài hơn và tăng số lựa chọn gây nhiễu, nên tool selection accuracy sẽ giảm khi đi từ 3 lên 5 và 8 tools. Dự đoán mức giảm vừa phải (khoảng 5-15 điểm phần trăm), chủ yếu do các tool trùng chức năng (python và calculator, search/define và retrieve). Latency mỗi bước cũng tăng vì prompt dài hơn. Riêng cấu hình 2 tools sẽ có task success thấp hơn vì không có lookup, dù prompt ngắn nhất.

## Prediction 4 - Agent có luôn cần nhiều bước không?

Không. Task single-tool chỉ cần 2 bước (gọi tool rồi final). Một số câu kiến thức phổ biến agent còn có thể trả lời ngay ở bước 1 mà không gọi tool. Chỉ các task multi-step mới cần 3-4 bước. Dự đoán số bước trung bình của agent chính khoảng 2.3-2.8.

## Prediction 5 - Tool trả kết quả sai

Phần lớn không phát hiện được. Agent coi observation là sự thật và không có tool thứ hai để đối chiếu. Model 1.5B sẽ chép lại kết quả của tool vào câu trả lời. Agent chỉ phát hiện được lỗi rõ ràng, tức tool trả về error hoặc kết quả trái hẳn với câu hỏi, ví dụ retrieve trả về passage của một chủ đề khác. Khi đó agent có thể gọi lại tool với query khác, nhưng cũng có thể vẫn trả lời dựa trên passage sai.

## Prediction 6 - Gọi tool không giới hạn

Agent có thể rơi vào vòng lặp: gọi lại cùng một tool với cùng hoặc gần cùng arguments (retrieve -> retrieve -> retrieve) khi observation không chứa câu trả lời, và không bao giờ tới final answer. Hậu quả là latency, số token và chi phí tăng không giới hạn, tạo ra hành động dư thừa. Nếu tool có tác dụng phụ thì có thể gây hại. Vì vậy cần max_steps. Dự đoán khi tăng max_steps từ 5 lên 10, task success gần như không tăng nhưng latency của các task thất bại tăng gần gấp đôi.

## Kiểm chứng sau thực nghiệm

Phần này được bổ sung sau khi có kết quả (results.csv, evaluation.ipynb).

Prediction 1 - đúng một phần. Agent không luôn chọn đúng tool: tool selection accuracy là 0.80 ở calculator, 0.90 ở retrieval, 0.65 ở lookup và 0.20 ở multi-step. Dự đoán 0.5-0.7 cho multi-step là quá lạc quan. Hai lỗi đã dự đoán đều xuất hiện: dừng sau tool đầu tiên, và tự tính nhẩm thay vì gọi calculator (12/13 task retrieve + calculator không gọi calculator). Có một lỗi không dự đoán trước: mọi câu hỏi word count có document id đều bị gửi sang retrieve (7/7).

Prediction 2 - đúng. Với 8 tools, agent gọi search 17 lần và define 11 lần cho các câu hỏi lẽ ra phải dùng retrieve. Search chỉ trả về doc_id, define báo lỗi "not in glossary", nên agent kết luận "the course documents do not provide ..." (R09, R11, R17). Experiment 3 cũng xác nhận vai trò của description: với description A ("A tool for retrieval", "A tool for lookup"), tool selection accuracy của nhóm retrieval giảm từ 0.90 xuống 0.15 vì agent gọi lookup với document id tự bịa.

Prediction 3 - đúng về xu hướng, sai về mức độ và latency. Từ 3 lên 8 tools, tool selection accuracy giảm từ 0.625 xuống 0.475 (giảm 15 điểm phần trăm, ở cận trên của dự đoán) và tool error rate tăng từ 0 lên 0.196. Riêng 5 tools lại tốt hơn 3 tools (success 0.800 so với 0.700), nên quan hệ không đơn điệu. Latency không tăng (4.1-4.5 s) dù input token tăng 14%, vì latency chủ yếu do số token sinh ra, không do độ dài prompt. Cấu hình 2 tools có success thấp hơn (0.575) như dự đoán.

Prediction 4 - đúng. Số bước trung bình là 2.33, ở cận dưới của khoảng dự đoán 2.3-2.8. 6 task được trả lời ngay ở bước 1 mà không gọi tool, 54 task dùng đúng 2 bước, 20 task dùng 3-5 bước (16 trong số đó là multi-step).

Prediction 5 - đúng. Agent không phát hiện kết quả sai khi sai sót đến từ chính argument của nó: C18 tính 350000000 / 7000000 = 50 rồi trả lời 50 (đúng là 500). Agent chỉ nhận ra khi observation rõ ràng không liên quan (L11-L16: "the observation seems unrelated"). Khi observation thiếu đáp án nhưng cùng chủ đề, agent bịa (R02) hoặc diễn giải sai con số (R16).

Prediction 6 - đúng. Loop xuất hiện: M13 gọi retrieve 10 lần với cùng hai query khi max_steps = 10, desc_A / R02 gọi lookup("unknown_document") 4 lần liên tiếp. Từ max_steps = 5 lên 10, task success không đổi (0.700), latency trung bình tăng 19%, input token tăng 55%. Thêm một rủi ro không dự đoán trước: không chỉ số lần gọi tool mà cả chi phí của một lần gọi cũng phải giới hạn. Agent + Calculator gọi factorial(6455594) và chiếm 265 s cho một task.
