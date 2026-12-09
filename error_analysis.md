# Error Analysis

Phân tích trên agent chính (3 tools, max_steps = 5, description B, 80 task) và một số case từ các cấu hình khác. Trace đầy đủ nằm trong traces.jsonl (lọc theo config và task_id) và output của evaluation.ipynb.

## Tổng quan

Agent chính: 55/80 task thành công, 25 task thất bại. Phân loại tự động (cột failure_type trong results.csv) của 25 task thất bại:

| failure_type | Số task | Task |
|---|---|---|
| tool_selection | 10 | C12, L11-L17, M15, M18 |
| observation | 6 | C13, C18, R02, R14, R15, R16 |
| premature_stop | 5 | R04, M01, M07, M09, M12 |
| format | 2 | M04, M05 |
| loop | 1 | M13 |
| planning | 1 | M20 |

Khi kiểm tra lại từng trace bằng tay, một số nhãn tự động cần sửa:
- C18 được gán observation, thực chất là tool argument failure: agent viết 3.5 billion thành 350000000.
- R02, R14, R15 được gán observation, nguyên nhân gốc là agent tự chọn k = 1 cho retrieve (tham số không tối ưu), passage duy nhất không chứa đáp án. R16 mới là observation failure đúng nghĩa.
- M07 được gán premature_stop, thực chất là reasoning failure: agent tính đúng ln(100) = 4.605 nhưng lại tự nhân thêm factorial(50).
- M20 được gán planning, thực chất là tool selection failure (dùng retrieve cho document id) kèm loop.

Hai quan sát chung:
- Với 13 task multi-step cần retrieve + calculator (M01-M13), agent không gọi calculator lần nào trong 12/13 task. Nó retrieve rồi tự tính nhẩm. 6/13 task vẫn đúng vì phép tính đơn giản (25 × 16, 4 × 2048, 2026 - 2001). Ngược lại, 4/4 task multi-step bắt đầu bằng lookup đúng (M14, M16, M17, M19) đều gọi đủ và đúng thứ tự cả hai tool.
- Mọi câu hỏi word count dạng "How many words does document docXX contain?" đều bị gửi sang retrieve (7/7). Trong khi đó, 13 câu hỏi về title, article và URL của document (L01-L10, L18-L20) đều dùng đúng lookup. Agent nhận ra khi nào cần lookup qua các từ như "title", "URL", chứ không qua bản thân document id.

## Successful cases

### S1 - C01, single-step calculator

Question: "What is 125 * 37?"

Trace: calculator("125 * 37") -> {"result": 4625} -> final "The result of 125 multiplied by 37 is 4625."

Đúng tool, đúng argument, 2 bước, 2.5 s. Final answer viết bằng văn bản thường (không theo JSON), được agent nhận là final answer theo quy ước của function calling.

### S2 - L01, single-step lookup

Question: "What is the title of document doc04?"

Trace: lookup("doc04") -> {"title": "Vector space model", ...} -> final "The title of document doc04 is 'Vector space model'."

Agent nhận ra document id và chọn lookup thay vì retrieve, đọc đúng trường title của observation.

### S3 - R03, single-step retrieve

Question: "According to the course documents, what values are usually chosen for the BM25 parameters k1 and b?"

Trace: retrieve("BM25 parameters k1 and b", k = 3) -> passage doc02 chứa "k1 ∈ [1.2, 2.0] and b = 0.75" -> final "k1 ∈ [1.2, 2.0] and b = 0.75."

Query ngắn gọn, tự rút từ câu hỏi, k = 3 đủ để evidence nằm trong observation.

### S4 - M14, multi-step có phụ thuộc (lookup -> calculator)

Question: "How many words does document doc17 contain, and what is that number multiplied by 3?"

Trace: lookup("doc17") -> n_words = 366 -> calculator("366 * 3") -> 1098 -> final "Document doc17 contains 366 words. Multiplying that by 3 gives us 1098."

Đây là đúng mẫu Action1 -> Observation1 -> Action2 -> Observation2 -> Answer. Argument của bước 2 lấy từ observation của bước 1, điều mà fixed pipeline không làm được (RAG đạt 0 ở task này).

### S5 - M19, multi-step hai tool khác loại (lookup -> retrieve)

Question: "What is the title of document doc58, and in which year was it invented according to the course documents?"

Trace: lookup("doc58") -> title "BLEU" -> retrieve("invention year BLEU", k = 1) -> doc58_chunk00 -> final "The title of document doc58 is 'BLEU'. According to the course documents, BLEU was invented in 2001."

Query của bước 2 dùng title vừa tra được ("BLEU") chứ không dùng "doc58", nên retrieve tìm đúng document.

### S6 - M02, thành công nhưng tool selection sai

Question: "... what does BM stand for in Okapi BM25, and what is 25 × 16?"

Trace: retrieve("BM in Okapi BM25") -> "best matching" -> tool("calculator", "25 * 16") -> ERROR Unknown tool 'tool' -> final "BM stands for Best Matching. 25 multiplied by 16 equals 400."

Task success = 1 nhưng tool selection = 0. Agent viết sai cấu trúc action (tên tool là "tool"), executor trả về lỗi thay vì crash, rồi agent tự tính 25 × 16. Câu trả lời đúng nhờ phép tính dễ, không nhờ tool.

## Failed cases

### F1 - L11 (và L12-L17), Error 1: Tool Selection Failure

Question: "How many words does document doc06 contain?" (expected 1703)

Trace: retrieve("doc06", k = 1) -> passage doc44 về hallucination (không liên quan) -> final "The observation seems unrelated ... I cannot provide the requested information."

Phân loại: tool selection failure. Lookup là tool duy nhất trả về n_words. Dense retrieval với query "doc06" không có nghĩa ngữ nghĩa nên trả về passage ngẫu nhiên. Điểm tốt là agent nhận ra observation không liên quan và không bịa số (trừ L17, nơi agent lặp retrieve("doc70") 5 lần đến max_steps).

Cách sửa: description của lookup nên nêu rõ "word count / n_words"; thêm few-shot cho câu hỏi có document id.

### F2 - C18, Error 2: Tool Argument Failure

Question: "What is 3.5 billion divided by 7 million?" (expected 500)

Trace: calculator("350000000 / 7000000") -> 50 -> final "The result of dividing 3.5 billion by 7 million is 50."

Phân loại: argument failure (bộ phân loại tự động gán nhầm là observation). Chọn đúng tool, tool chạy đúng, nhưng argument sai: 3.5 billion bị viết thành 350,000,000 (thiếu một số 0). Agent tin kết quả của tool nên không phát hiện sai.

Case khác cùng loại: tools_8 / C15 gọi define() không có argument -> "missing required argument(s) ['term']".

### F3 - R09 (cấu hình 8 tools và Agent + Calculator), Error 3: Tool Execution Failure

Cấu hình 8 tools, question: "At which company was Word2Vec developed?"

Trace: search("Word2Vec") -> [{"doc_id": "doc19"}] -> define("Word2Vec") -> ERROR KeyError: term 'Word2Vec' not in glossary -> final "The course documents do not provide specific details ..."

Cấu hình Agent + Calculator, cùng task: calculator("sqrt(5369)") -> calculator("log10(73.27346)") -> calculator("exp(1.864947)") -> calculator("factorial(6455594)") -> tool chạy 265 s trên Colab, trả về số quá lớn -> ERROR "tool output is not JSON-serializable".

Phân loại: tool execution failure, nguyên nhân gốc là chọn sai tool (define, calculator không trả lời được câu hỏi sự kiện). Executor bắt được lỗi nên agent không crash, nhưng case factorial cho thấy executor còn thiếu một kiểm tra: giới hạn thời gian và kích thước tính toán. Một lời gọi tool vô nghĩa đã chiếm 265 s, gấp khoảng 60 lần latency trung bình của cả task.

### F4 - R16, Error 4: Observation Failure

Question: "... what percentage of tokens is selected for prediction in BERT's masked language modeling?" (expected 15%)

Trace: retrieve(..., k = 1) -> doc35_chunk06: "[MASK] token with probability 80%, replaced with a random word token with probability 10%, ..." -> final "approximately 80% of the tokens are selected for prediction."

Phân loại: observation failure. Tool đúng, passage đúng chủ đề, nhưng agent diễn giải con số 80% (xác suất thay bằng [MASK] trong số token đã được chọn) thành tỉ lệ token được chọn. Con số 15% nằm ở chunk khác, không có trong observation vì k = 1.

Case liên quan: R02 retrieve với k = 1, passage không chứa tên người nên agent bịa "Alan E. Heckerman in 1996" (đáp án đúng: Karen Spärck Jones, 1972). Tool không sai, agent sinh kết luận sai khi observation thiếu thông tin.

### F5 - M20, Error 5: Planning Failure

Question: "What is the title of document doc22, and who first described it according to the course documents?"

Trace: retrieve("doc22") -> retrieve("first described doc22") -> lặp lại cùng query 3 lần -> max_steps.

Phân loại: planning failure. Kế hoạch đúng là lookup("doc22") trước để biết title "Byte-pair encoding", sau đó mới retrieve theo title. Agent đảo thứ tự: dùng retrieve với id ngay từ đầu, nên bước 2 không có thông tin để tạo query tốt. So sánh với M19 (S5): cùng dạng câu hỏi, agent lookup trước và thành công.

Case planning khác: M07, agent gọi calculator trước và không bao giờ retrieve định nghĩa TF-IDF; phần định nghĩa trong câu trả lời lấy từ trí nhớ của model.

### F6 - M13, Error 6: Loop

Question: "... how many parameters does BERT-LARGE have? How many times larger is that than 110 million?"

Trace: retrieve("BERT-LARGE parameters", k = 1) -> doc35_chunk00 -> retrieve("BERT-LARGE size", k = 1) -> doc35_chunk00 -> lặp xen kẽ hai query đến max_steps = 5. Ở max_steps = 10, agent gọi retrieve đủ 10 lần với đúng hai query này (trace steps_10 / M13).

Phân loại: loop. Observation luôn là cùng một chunk không chứa "340 million", agent không đổi chiến lược (tăng k, đổi query) và không dừng. Tăng max_steps chỉ làm loop dài hơn, không cải thiện kết quả.

Case cùng loại: description A / R02, agent gọi lookup("unknown_document") 4 lần liên tiếp dù lần nào cũng nhận cùng một error.

### F7 - M12 và M01, Error 7: Premature Stop

M12: "... in which year was the Viterbi algorithm proposed? How many years later was the transformer paper published in 2017?" (expected 1967; 50)

Trace: retrieve("Viterbi algorithm") -> retrieve("Transformer paper 2017") -> final "the Viterbi algorithm was proposed in 1967. The transformer paper was published in 2017."

Agent có đủ dữ kiện nhưng dừng trước khi tính hiệu 2017 - 1967. Phần thứ hai của câu hỏi không được trả lời.

M01 (cũng là ví dụ ở Phần I trong agent.ipynb): "... what is TF-IDF, and calculate 0.5 × 128?" -> agent trả lời ngay ở bước 1 bằng văn bản, không gọi tool nào, giải thích TF-IDF và quên phép tính. Đây là mặt trái của quy ước "văn bản thường = final answer": khi model viết kế hoạch bằng văn bản thay vì JSON action (R04: "I will first search the course documents using the retrieve tool ..."), agent kết thúc luôn.

### F8 - M04, Format Failure (final-answer failure)

Question: "... what are the three gates of an LSTM unit, and what is the square root of 144?"

Trace: retrieve("three gates of lstm unit") -> retrieve("square root of 144") -> 3 lần liên tiếp model sinh {"type": "final", "answer": "... forget gate, input gate, and output gate." The square root of 144 is 12.} (đóng ngoặc kép sớm nên JSON hỏng) -> max_steps.

Phân loại: final-answer failure do sai định dạng. Nội dung câu trả lời đã đúng, nhưng parser không đọc được, và vì greedy decoding nên model sinh lại y hệt sau mỗi thông báo lỗi. Cách sửa: constrained decoding (JSON schema) hoặc parser chịu lỗi (lấy phần text sau "answer").

## Kết luận

- Phần lớn lỗi (10/25) là tool selection, tập trung ở câu hỏi có document id nhưng không có chữ "title". Đây là lỗi của interface (description, ví dụ), không phải của tool.
- Lỗi nguy hiểm nhất là các lỗi im lặng: argument sai (C18), diễn giải sai observation (R16) hoặc bịa khi observation thiếu (R02). Agent trả lời tự tin và không có tín hiệu lỗi nào trong trace ngoài việc so với đáp án.
- Executor xử lý tốt lỗi rõ ràng (unknown tool, argument thiếu, KeyError), nhưng cần thêm giới hạn tài nguyên cho tool (case factorial 265 s).
- Agent hay dừng sớm hoặc tự tính thay vì gọi calculator. Task success vì vậy cao hơn tool selection accuracy (0.688 so với 0.638): 10 task đúng nhưng chọn tool sai.
