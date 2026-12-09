# Calculations

## Phần A - A1. Agent state

Question q = "What is 125 * 37?", tool: calculator(expression).

S0 = {q}

A0 = calculator("125 * 37")

O1 = 4625

S1 = S0 ∪ {A0, O1} = {q, calculator("125 * 37"), 4625}

A1 = STOP

Final answer: 4625

Kiểm tra: 125 * 37 = 125 * 40 - 125 * 3 = 5000 - 375 = 4625.

## Phần B - Tool selection

Q1 "What is 125 × 37?" -> calculator. Đây là phép tính số học thuần túy, không cần thông tin từ tài liệu nào. Calculator cho kết quả chính xác, còn LLM tự nhân có thể sai.

Q2 "What is the definition of TF-IDF according to the course documents?" -> retrieve. Câu hỏi yêu cầu định nghĩa lấy từ "course documents", tức một corpus cố định của môn học. Retrieve tìm passage liên quan trong corpus này để câu trả lời bám vào tài liệu môn học. Search lấy thông tin từ nguồn bên ngoài nên không bảo đảm khớp với tài liệu môn học.

Q3 "Find recent information about a topic." -> search. Thông tin "recent" có thể chưa có trong corpus cố định (đã index từ trước) và cũng không có trong trọng số của LLM (bị giới hạn bởi training cutoff). Chỉ search, tức tìm kiếm trên nguồn được cập nhật, mới lấy được thông tin mới. Calculator không liên quan, còn retrieve chỉ trả về nội dung cũ đã có trong index.
