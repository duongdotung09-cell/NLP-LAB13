# LAB 13 - LLM Agents and Tool Use

Agent tối thiểu không dùng framework agent, với vòng lặp State -> LLM decision -> Action -> Tool -> Observation -> State update. Agent có 3 tool chính calculator, retrieve (Dense retrieval của LAB 12 trên corpus 72 bài Wikipedia về NLP/IR/ML) và lookup. Hệ thống được đánh giá trên 80 task và so sánh với LLM only, RAG (fixed pipeline) và các ablation.

## Cấu trúc

| File                        | Nội dung                                                                                                             |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| calculations.md             | Phần A (agent state S0, A0, O1, S1, A1) và Phần B (chọn tool, có giải thích)                                   |
| prediction.md               | 6 prediction của Phần C, ghi trước thực nghiệm, cuối file có mục kiểm chứng                                |
| tools/calculator.py         | calculator(expression): parse AST an toàn, hỗ trợ sqrt, log, log10, exp, factorial...                              |
| tools/retriever.py          | retrieve(query, k=3): chunk 256 token, bge-small-en-v1.5, FAISS IndexFlatIP (giống LAB 12)                           |
| tools/lookup.py             | lookup(document_id): title, url, n_words và đoạn mở đầu của document doc01 ... doc72                           |
| tools/extra.py              | Tool phụ cho Experiment 1: python, search, define, word_count, unit_convert                                          |
| tool_schemas.py             | Schema (name, description, parameters, required), description A và B, các tập tool 2/3/5/8                         |
| tool_executor.py            | Kiểm tra tool tồn tại, argument hợp lệ, lỗi khi chạy, output hợp lệ, lỗi trả về thành observation        |
| agent.py                    | LLM client, llm_decide, vòng lặp agent(question, tools, max_steps), System A llm_only, System B rag                 |
| agent_trace.py              | Ghi trace từng bước, in trace theo mẫu Phần P, đọc/ghi traces.jsonl                                            |
| agent.ipynb                 | Chạy từng phần: tool, schema, executor (Phần F), Phần A, H, I, T, S, V                                           |
| evaluation.ipynb            | Toàn bộ thí nghiệm Phần J, K, L, M, N, O, Q, R, U và 3 hình                                                    |
| tasks.csv                   | 80 task: 20 calculator, 20 retrieval, 20 lookup, 20 multi-step (cột bắt buộc + category, answer_keywords, ordered) |
| traces.jsonl                | 720 trace (mọi lần chạy của mọi cấu hình), mỗi dòng có task_id, config, steps, final_answer, metrics        |
| results.csv                 | 720 dòng, mỗi dòng là một (task, config): success, tool selection, số bước, token, latency, failure_type      |
| tool_selection_analysis.png | Tool selection theo loại task, theo số tools, description A/B, ma trận tool đầu tiên                            |
| step_analysis.png           | Task success, tỉ lệ dừng do max_steps, loop và số bước theo max_steps; phân bố số bước                    |
| latency_analysis.png        | Latency = T_LLM + T_tool + T_other theo hệ thống, theo số tools và max_steps, theo số bước                     |
| error_analysis.md           | 6 case thành công, 8 nhóm case thất bại theo 7 loại lỗi của Phần O                                           |
| reflection.md               | Q1-Q8 của mục 33 và 15 câu Individual Learning Check                                                              |

Ngoài cây thư mục của đề có thêm data/ (corpus documents.jsonl và metadata.json của LAB 12, dùng chung cho retrieve và lookup) và `tools/__init__.py`. Thư mục cache/ sinh ra khi chạy: cache/emb (embedding của corpus), cache/llm_cache.jsonl (mọi lời gọi LLM kèm latency và số token).

## Cách chạy

```
pip install sentence-transformers faiss-cpu transformers torch pandas matplotlib jupyter
python agent.py "According to the course documents, what is TF-IDF, and calculate 0.5 * 128?"
python tool_executor.py
jupyter nbconvert --to notebook --execute --inplace agent.ipynb evaluation.ipynb
```

LLM có hai backend chọn bằng LAB13_BACKEND: hf (transformers, mặc định khi có GPU) và llamacpp (llama-server với GGUF Q8_0, mặc định khi không có GPU). LAB13_BACKEND=cache chỉ phát lại cache/llm_cache.jsonl, không gọi LLM.

Kết quả trong bài được sinh bằng backend hf trên GPU T4 của Google Colab. Sau đó evaluation.ipynb được chạy lại bằng LAB13_BACKEND=cache: câu trả lời, số token và T_LLM lấy từ lần chạy trên T4, còn T_tool và T_other đo trên CPU ở lần chạy lại.

## Thiết lập

```
LLM: Qwen/Qwen2.5-1.5B-Instruct, float16, greedy, max_new_tokens = 200
Action format: JSON {"type": "tool", "tool", "arguments"} hoặc {"type": "final", "answer"};
  văn bản thường không chứa JSON action được coi là final answer (giống quy ước function calling)
Retriever: chunk 256 token (overlap 32), BAAI/bge-small-en-v1.5, FAISS IndexFlatIP, k mặc định 3 (agent tự chọn k)
Agent chính: 3 tools, max_steps = 5, description B
RAG: retrieve(question, k = 3) -> generate (luôn 2 bước)
Experiment 1, 2 dùng task set cố định 40 task (task số lẻ), các thí nghiệm khác dùng đủ 80 task
```

## Cách chấm

- Task success: answer_keywords gồm các nhóm cách nhau bởi dấu ; (phải đúng tất cả), trong mỗi nhóm các phương án cách nhau bởi | (đúng một là đủ). Phương án là số thì so với mọi số trong câu trả lời, sai số tương đối 0.5%. Phương án là chữ thì so khớp chuỗi con.
- Tool selection đúng: tập tool đã gọi bằng đúng required_tools. Tool đầu tiên đúng: tool đầu nằm trong required_tools (task ordered thì phải là tool đầu của required_tools).
- failure_type gán tự động theo thứ tự ưu tiên format, tool_selection, tool_argument, tool_execution, planning, loop/max_steps, premature_stop, observation. Các nhãn đã được kiểm tra lại bằng tay trong error_analysis.md.

## Kết quả chính

Agent chính (80 task):

| Loại task | Task success | Tool selection acc | Số bước TB | Latency (s) |
| ---------- | ------------ | ------------------ | ------------- | ----------- |
| calculator | 0.85         | 0.80               | 1.90          | 2.5         |
| retrieval  | 0.75         | 0.90               | 2.00          | 3.9         |
| lookup     | 0.65         | 0.65               | 2.15          | 2.4         |
| multi_step | 0.50         | 0.20               | 3.25          | 7.8         |
| tất cả   | 0.688        | 0.638              | 2.33          | 4.1         |

Failure rate 0.312, tỉ lệ dừng do max_steps 0.062, tool error rate 0.010. Latency 4.14 s, gần như toàn bộ là T_LLM (4.09 s).

So sánh hệ thống (80 task):

| Hệ thống           | Task success | Steps | Latency (s)             | Token / task |
| -------------------- | ------------ | ----- | ----------------------- | ------------ |
| LLM only             | 0.412        | 1.00  | 1.40                    | 83           |
| RAG (fixed pipeline) | 0.525        | 2.00  | 1.14                    | 868          |
| Agent + Calculator   | 0.288        | 2.55  | 9.66 (3.5 nếu bỏ R09) | 922          |
| Agent + Retriever    | 0.488        | 2.03  | 3.84                    | 1340         |
| Agent (đủ 3 tools) | 0.688        | 2.33  | 4.14                    | 1569         |
| Agent, description A | 0.525        | 2.84  | 3.87                    | 1637         |

Số tools (40 task): success 0.575 / 0.700 / 0.800 / 0.625 và tool selection accuracy 0.425 / 0.625 / 0.675 / 0.475 cho 2 / 3 / 5 / 8 tools.

max_steps (40 task): success 0.075 / 0.675 / 0.700 / 0.700 và latency 2.5 / 4.1 / 4.5 / 5.4 s cho max_steps 1 / 3 / 5 / 10.

Agent tốt hơn RAG nhờ giải được task lookup (0.65 so với 0) và task lookup + calculator. RAG tốt hơn agent ở câu retrieval một bước (0.95 so với 0.75) và nhanh hơn 3.6 lần. Phân tích chi tiết ở evaluation.ipynb, error_analysis.md và reflection.md.

## AI Usage

- AI-assisted code: Claude Code
- What was generated:
  - agent.py: LLM client (backend hf, llamacpp, khởi động llama-server, cache llm_cache.jsonl kèm latency và số token) và CLI.
  - agent_trace.py: class AgentTrace, in trace theo mẫu Phần P, đọc/ghi traces.jsonl.
  - tools/retriever.py (dùng lại chunking, embedding, FAISS của LAB 12) và khung 5 tool phụ trong tools/extra.py.
  - Vòng lặp chạy các cấu hình, ghi results.csv và traces.jsonl; code vẽ 3 hình; định dạng bảng trong các file .md (nội dung không do AI viết).
  - colab_run.ipynb để chạy LLM trên T4 và tải cache về (không nộp).
- What was modified:
  - Vòng lặp agent(question, tools, max_steps), build_messages, parse_action (văn bản thường = final, JSON hỏng = invalid), đưa lỗi của tool thành observation. AI chỉ giải thích lỗi khi debug.
  - calculator (parse AST an toàn), lookup, ToolExecutor (kiểm tra tool, argument, lỗi khi chạy, output), schema các tool và hai bản description A, B.
  - System prompt, llm_only và rag (System A, B).
  - Thiết kế experiment: 80 task (required_tools, answer_keywords, ordered), tập 40 task cho Experiment 1, 2, tập tool 2 / 3 / 5 / 8, max_steps 1 / 3 / 5 / 10, cấu hình (Qwen2.5-1.5B-Instruct vì chạy được trên T4, greedy, k = 3).
  - Bộ chấm (is_success, tool selection, tool đầu tiên) và quy tắc gán failure_type; sửa nhãn C18, R02, R14, R15, M07, M20 sau khi đọc lại trace.
  - calculations.md, prediction.md, error_analysis.md, reflection.md (số liệu lấy theo notebook). Prediction viết trước khi chạy, phần kiểm chứng viết sau.
- What was verified:
  - Tính tay Phần A, B rồi chạy lại bằng agent.ipynb; thử calculator và ToolExecutor với input sai (tool không tồn tại, sai kiểu argument, biểu thức lỗi, chia cho 0).
  - Thử bộ chấm trên vài câu trả lời tính tay (số có sai số, nhiều nhóm ; và |).
  - Mọi cấu hình dùng cùng task set, cùng LLM, cùng tham số sinh; chạy lại bằng LAB13_BACKEND=cache ra cùng câu trả lời với lần chạy trên T4.
  - Đọc lại trace từng case trong error_analysis.md, so với nhãn code gán.
  - Chạy lại agent.py và hai notebook, đối chiếu số liệu trong các file .md với notebook và results.csv.
- Giải thích agent loop: Question -> State (question + history rỗng) -> LLM decision (llm_decide gửi system prompt có schema tool, question và các cặp action/observation trước đó, parse output thành action) -> Action (JSON tool + arguments, hoặc final) -> Tool (ToolExecutor kiểm tra rồi gọi hàm) -> Observation (output hoặc lỗi, đều trả lại cho LLM) -> State update (thêm action, observation vào history) -> Next decision (lặp đến khi có final hoặc hết max_steps).
  - Ví dụ M14: S0 = "How many words does document doc17 contain, and what is that number multiplied by 3?". A1 = lookup("doc17"), O1 có n_words = 366. S1 = S0 + (A1, O1). A2 = calculator("366 * 3"), argument lấy từ O1, O2 = 1098. S2 = S1 + (A2, O2). A3 = final "Document doc17 contains 366 words ... 1098".
  - Ví dụ thất bại M01 (F7): bước đầu model trả lời bằng văn bản thay vì JSON nên parse_action coi là final. Agent dừng sau 1 bước, không gọi retrieve hay calculator, bỏ sót phép tính 0.5 * 128.
