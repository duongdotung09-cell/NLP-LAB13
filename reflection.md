# Reflection

Số liệu lấy từ results.csv, agent chính là 3 tools, max_steps = 5, description B, trên 80 task.

## Q1. RAG và Agent khác nhau về mặt kiến trúc như thế nào?

RAG là pipeline cố định: Question -> Retrieve -> Generate. Luồng điều khiển do lập trình viên viết sẵn, luôn đúng 2 bước, retrieval luôn chạy với chính câu hỏi làm query, LLM chỉ sinh câu trả lời cuối.

Agent là vòng lặp: State -> LLM decision -> Action -> Tool -> Observation -> State update -> LLM decision ... LLM quyết định luồng điều khiển: có gọi tool không, gọi tool nào, với argument gì, và khi nào dừng. Observation của bước trước trở thành input của bước sau.

Trong LAB này retrieval vừa là toàn bộ hệ thống RAG, vừa chỉ là một trong ba tool của agent. Hệ quả đo được: RAG giải 0/20 task lookup, agent giải 13/20. Ngược lại RAG đạt 0.95 ở retrieval, agent chỉ 0.75, vì agent có thể chọn sai, chọn k = 1, hoặc không gọi tool.

## Q2. Một task nào trong LAB 13 không cần Agent?

R03 "According to the course documents, what values are usually chosen for the BM25 parameters k1 and b?" Chỉ cần một lần retrieve với chính câu hỏi rồi sinh câu trả lời. Fixed pipeline đã đủ: RAG trả lời đúng 19/20 câu retrieval, trong 1.1 s, so với 0.75 và 3.9 s của agent.

Các task calculator đơn giản như C01 "What is 125 * 37?" cũng không cần agent: chỉ cần gọi thẳng calculator. LLM only đã đúng 16/20 câu calculator.

## Q3. Một task nào thực sự cần multi-step tool use?

M14 "How many words does document doc17 contain, and what is that number multiplied by 3?" Argument của calculator (366 * 3) chỉ có sau khi lookup trả về n_words = 366, nên phải thực hiện tuần tự lookup -> calculator. Không có pipeline cố định nào trong bài làm được: RAG và LLM only đều sai. Agent làm đúng trong 3 bước.

Task ở Phần T (định nghĩa TF-IDF + tính ln(5000/50)) cũng cần hai tool khác chức năng. Agent của bài chưa làm tốt task này (M07, M01 thất bại).

## Q4. Agent failure thường xảy ra ở đâu?

Theo error analysis của 25 task thất bại:
- Tool selection (10/25): câu hỏi có document id nhưng hỏi word count bị gửi sang retrieve (L11-L17, M15, M18).
- Retrieval và observation (6/25): agent tự chọn k = 1 nên passage thiếu đáp án, sau đó diễn giải sai (R16) hoặc bịa (R02).
- Premature stop (5/25): dừng khi chưa trả lời phần tính toán (M12), hoặc viết kế hoạch bằng văn bản và bị coi là final (R04, M01).
- Format, loop, planning (4/25): JSON hỏng lặp lại (M04, M05), lặp cùng query (M13), sai thứ tự (M20).

Theo loại task: lỗi tập trung ở multi-step (success 0.50, tool selection accuracy 0.20) và lookup (0.65). Calculator (0.85) và retrieval (0.75) ít lỗi hơn.

## Q5. Tăng số lượng tools có lợi và bất lợi gì?

Kết quả trên task set cố định 40 task:

| Số tools | Task success | Tool selection acc | Tool error rate | Input tokens / task |
|---|---|---|---|---|
| 2 | 0.575 | 0.425 | 0.000 | 1250 |
| 3 | 0.700 | 0.625 | 0.000 | 1582 |
| 5 | 0.800 | 0.675 | 0.039 | 1524 |
| 8 | 0.625 | 0.475 | 0.196 | 1809 |

Lợi ích: có tool phù hợp thì giải được loại task mới. Từ 2 lên 3 tools (thêm lookup), success tăng từ 0.575 lên 0.700.

Bất lợi: tool trùng chức năng gây nhiễu. Với 8 tools, agent gọi search 17 lần, define 11 lần, word_count 3 lần (đều là tool không cần cho task nào), còn bịa ra tool "calculate" 2 lần. Tool selection accuracy giảm còn 0.475, tool error rate tăng lên 0.196. Số input token mỗi task tăng khoảng 14% so với 3 tools.

Mức 5 tools cho kết quả tốt nhất (0.800) nhưng chênh lệch so với 3 tools chỉ là 4 task trên 40, nên chưa đủ để kết luận 5 tools tốt hơn.

## Q6. Tăng max_steps có luôn làm hệ thống tốt hơn không?

Không. Kết quả trên 40 task:

| max_steps | Task success | Số bước TB | Latency (s) | Input tokens / task |
|---|---|---|---|---|
| 1 | 0.075 | 1.00 | 2.47 | 410 |
| 3 | 0.675 | 2.20 | 4.15 | 1311 |
| 5 | 0.700 | 2.40 | 4.53 | 1582 |
| 10 | 0.700 | 2.78 | 5.38 | 2447 |

max_steps = 1 gần như vô dụng vì agent cần ít nhất 2 bước (gọi tool rồi final). Từ 3 lên 5 chỉ thêm 1 task đúng. Từ 5 lên 10, task success không đổi nhưng latency tăng 19% và input token tăng 55%. Các bước thêm chỉ rơi vào những task đang loop (M13 gọi retrieve 10 lần với cùng hai query). max_steps cần đủ lớn cho số bước thật sự cần (ở đây là 3-4), lớn hơn nữa chỉ tăng chi phí.

## Q7. Agent chọn sai tool nhưng vẫn trả lời đúng, có nên xem là success không?

Nên tính là task success nhưng phải ghi riêng là tool selection failure, không gộp hai metric làm một. Agent chính có 10 task như vậy. Ví dụ M02: gọi tool tên "tool" (không tồn tại) rồi tự nhân 25 × 16. Hay M10: retrieve hai lần rồi tự tính 4 × 2048.

Lý do không nên coi là thành công trọn vẹn:
- Câu trả lời đúng nhờ may mắn hoặc nhờ phép tính dễ, không nhờ hệ thống. Cùng hành vi đó với số lớn hơn sẽ sai: C18 tính 3.5 billion / 7 million ra 50.
- Mục tiêu của agent là kết quả kiểm chứng được qua trace. Một câu trả lời đúng mà trace không giải thích được thì không tin cậy được, không kiểm toán được.
- Nếu chỉ đo task success, ta sẽ không thấy agent gần như không dùng calculator trong các task retrieve + calculator (1/13 task).

## Q8. Agent dùng 8 bước cho task mà fixed pipeline chỉ cần 2 bước, điều đó nói gì?

Hệ thống đang dùng sai kiến trúc cho task đó, hoặc agent đang hoạt động kém. Có thể vì planning kém (thử nhiều tool không cần thiết), loop (lặp cùng action như M13), hoặc observation không giúp agent hội tụ. Với task đó agent tốn gấp 4 lần số lời gọi LLM, latency và token mà không đem lại thêm thông tin. Trong bài, RAG mất 1.1 s cho một câu retrieval, agent mất 3.9 s và đúng ít hơn.

Điều này không có nghĩa agent luôn tệ hơn. Nó cho thấy nên route task: task một bước thì dùng pipeline cố định, chỉ dùng agent khi task cần nhiều tool hoặc bước sau phụ thuộc kết quả bước trước. Ngoài ra cần giới hạn max_steps và phát hiện action lặp lại.

## Individual Learning Check

1. Agent khác RAG ở điểm nào?
RAG có luồng cố định (retrieve rồi generate). Agent để LLM tự quyết định bước tiếp theo (gọi tool nào, khi nào dừng) dựa trên observation của bước trước.

2. Tool là gì?
Một hàm bên ngoài LLM mà agent gọi được để lấy thông tin hoặc tính toán (calculator, retrieve, lookup), có input và output xác định.

3. Tool schema có vai trò gì?
Là interface giữa LLM và phần mềm: tên, mô tả và tham số của tool. LLM chỉ biết tool qua schema, nên schema quyết định khả năng chọn đúng tool và truyền đúng argument (description A làm tool selection accuracy giảm từ 0.638 xuống 0.462).

4. Observation là gì?
Kết quả tool trả về (hoặc thông báo lỗi), được đưa lại vào state để LLM dùng ở bước quyết định tiếp theo.

5. Vì sao agent cần loop?
Vì nhiều task cần nhiều bước, và bước sau phụ thuộc kết quả bước trước (lookup n_words rồi mới tính được). Loop cho phép quyết định -> hành động -> quan sát lặp lại đến khi đủ thông tin.

6. max_steps dùng để làm gì?
Giới hạn số vòng lặp để agent không chạy vô hạn khi loop, kiểm soát latency và chi phí.

7. Tool selection failure là gì?
Agent chọn tool không phù hợp với task, ví dụ dùng retrieve cho câu hỏi word count của doc06 thay vì lookup.

8. Tool execution failure là gì?
Tool được gọi nhưng chạy lỗi hoặc trả về output không hợp lệ, ví dụ KeyError khi define một term không có trong glossary, hoặc factorial(6455594) quá lớn.

9. Agent có luôn cần nhiều bước không?
Không. Task single-tool chỉ cần 2 bước. Agent chính trung bình 2.3 bước, chỉ task multi-step mới cần 3 bước trở lên.

10. Tại sao nhiều tools có thể làm tool selection khó hơn?
Nhiều lựa chọn hơn, các tool trùng chức năng (search, define gần với retrieve) và prompt dài hơn làm LLM dễ nhầm. Với 8 tools, tool selection accuracy giảm từ 0.625 xuống 0.475.

11. RAG có thể trở thành tool của agent như thế nào?
Đóng gói retriever thành một hàm retrieve(query, k) có schema. Agent tự tạo query và gọi nó khi cần, có thể kết hợp với tool khác.

12. Khi nào fixed pipeline phù hợp hơn agent?
Khi task luôn có cùng một quy trình, ví dụ hỏi đáp từ tài liệu một bước. Khi đó pipeline nhanh hơn, rẻ hơn và ổn định hơn (RAG đạt 0.95 so với 0.75 ở câu retrieval, latency 1.1 s so với 3.9 s).

13. Agent loop có thể thất bại theo những cách nào?
Chọn sai tool, truyền sai argument, tool lỗi, diễn giải sai observation, sai thứ tự (planning), lặp vô hạn (loop), dừng sớm, và sinh output sai định dạng không parse được.

14. Vì sao cần lưu agent trace?
Để kiểm tra agent đã làm gì để ra câu trả lời, phân loại lỗi, phát hiện trường hợp đúng nhờ may mắn (chọn sai tool nhưng trả lời đúng), và debug mà không phải đọc code.

15. Tại sao task success không đủ để đánh giá agent?
Vì nó không cho biết agent đúng bằng cách nào, tốn bao nhiêu bước, latency hay chi phí. Agent chính có 10 task đúng nhưng chọn sai tool, nên cần thêm tool selection accuracy, số bước, failure rate, tool error rate và latency.
