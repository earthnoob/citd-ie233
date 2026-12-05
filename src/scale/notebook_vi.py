"""Nhãn tiếng Việt dùng khi trình bày số liệu trong ba sổ tay."""
MODELS = {
    "Majority": "Theo tần suất", "B0_name": "B0 · Tên", "B0_doc": "B0 · Tên và mô tả",
    "B1_syntax": "B1 · Cú pháp", "B2_semantic": "B2 · Ngữ nghĩa",
}
GROUPS = {
    "B2_only": "Chỉ B2 đúng", "B0_only": "Chỉ B0 theo tên đúng", "int_float": "Nhầm giữa int và float",
    "doc_retained": "Có giữ mô tả hàm", "scope": "Phạm vi khai báo",
    "target_name_all_oov": "Mọi thành tố tên đều ngoài bộ từ vựng",
    "target_read_occurrences": "Có đọc tham số đích", "method": "Phương thức", "module": "Cấp mô-đun",
    "False": "Không", "True": "Có", False: "Không", True: "Có",
}
COLUMNS = {
    "sample_id":"Mã mẫu", "repo_id":"Kho mã nguồn", "function":"Hàm", "target":"Tham số đích",
    "label":"Nhãn", "source":"Đỉnh đầu", "type":"Quan hệ", "id":"Mã đỉnh", "kind":"Loại đỉnh",
    "syntax_type":"Cấu trúc cú pháp", "name":"Tên", "token":"Đơn vị từ vựng",
    "nodes":"Số đỉnh", "edges":"Số cạnh", "num_nodes":"Số đỉnh", "num_edges":"Số cạnh",
    "weak_components":"Số thành phần liên thông yếu", "target_read_occurrences":"Số lần đọc tham số đích",
    "count":"Số lượng", "graphs_with_type":"Số đồ thị chứa quan hệ", "train":"Huấn luyện",
    "val":"Xác thực", "test":"Kiểm tra", "model":"Mô hình", "epoch":"Vòng huấn luyện",
    "epochs_run":"Số vòng đã chạy", "best_epoch":"Vòng tốt nhất",
    "top1":"Đúng ở hạng nhất", "top3":"Đúng trong ba hạng đầu", "top5":"Đúng trong năm hạng đầu",
    "macro_f1":"F1 trung bình theo lớp", "correct":"Số dự đoán đúng", "n":"Số mẫu", "f1":"F1",
    "precision":"Độ chuẩn xác", "recall":"Độ thu hồi", "support":"Số mẫu thực tế",
    "int_to_float":"Số int nhầm thành float", "float_to_int":"Số float nhầm thành int",
    "int_to_float_rate":"Tỷ lệ int nhầm thành float", "float_to_int_rate":"Tỷ lệ float nhầm thành int",
    "int_support":"Số mẫu int", "float_support":"Số mẫu float", "left":"Mô hình trái",
    "right":"Mô hình phải", "both_correct":"Cả hai đúng", "both_wrong":"Cả hai sai",
    "left_only":"Chỉ bên trái đúng", "right_only":"Chỉ bên phải đúng",
    "right_minus_left_top1":"Chênh lệch tỷ lệ đúng hạng nhất (phải trừ trái)",
    "ci_low":"Cận dưới", "ci_high":"Cận trên", "bootstrap_repos":"Số kho mã lấy mẫu lại",
    "replicates":"Số lượt lấy mẫu lại", "feature":"Đặc điểm", "group":"Nhóm", "wrong":"Số dự đoán sai",
    "high_score_errors":"Số dự đoán sai có điểm cao", "softmax_score":"Xác suất dự đoán",
}
KINDS = dict(function="Hàm", parameter="Tham số", variable="Biến", occurrence="Vị trí xuất hiện",
             identifier="Định danh", syntax="Cú pháp", expression="Biểu thức")
EDGES = dict(SYNTAX_CHILD="Có nút con cú pháp", DECLARES="Khai báo tại", PARAM_OF="Là tham số của",
             USED_AT="Đọc tại", WRITTEN_AT="Ghi tại", ASSIGNED_FROM="Cung cấp giá trị cho")
SYNTAX = {
    "Name":"Tên", "Arg":"Đối số", "Attribute":"Thuộc tính", "SimpleStatementLine":"Dòng lệnh đơn",
    "Symbol":"Ký hiệu", "Call":"Gọi hàm", "Param":"Khai báo tham số", "SimpleString":"Hằng chuỗi",
    "AssignTarget":"Đích gán", "Assign":"Phép gán", "Expr":"Câu lệnh biểu thức", "Element":"Phần tử",
    "Integer":"Hằng số nguyên", "If":"Rẽ nhánh", "FunctionDef":"Định nghĩa hàm",
    "SubscriptElement":"Phần tử chỉ mục", "Subscript":"Truy cập theo chỉ mục", "Index":"Chỉ mục",
    "ComparisonTarget":"Vế so sánh", "Comparison":"So sánh", "Return":"Trả về",
    "BinaryOperation":"Phép toán hai ngôi", "DictElement":"Cặp khóa và giá trị", "Tuple":"Bộ giá trị",
    "FormattedString":"Chuỗi định dạng", "UnaryOperation":"Phép toán một ngôi", "List":"Danh sách",
    "Raise":"Phát sinh ngoại lệ", "BooleanOperation":"Phép toán lôgic", "Dict":"Từ điển",
    "Else":"Nhánh còn lại", "For":"Lặp theo phần tử", "AnnAssign":"Gán có chú thích kiểu",
    "ExceptHandler":"Xử lý ngoại lệ", "Try":"Khối thử", "CompFor":"Duyệt phần tử khi tạo tập hợp",
    "Slice":"Lát cắt", "AugAssign":"Gán kết hợp", "Float":"Hằng số thực", "WithItem":"Mục ngữ cảnh",
    "Assert":"Kiểm tra điều kiện", "With":"Quản lý ngữ cảnh", "Await":"Chờ tác vụ",
    "ConcatenatedString":"Nối chuỗi", "ListComp":"Tạo danh sách bằng biểu thức",
    "IfExp":"Biểu thức điều kiện", "Yield":"Sinh giá trị", "While":"Lặp theo điều kiện",
    "Continue":"Tiếp tục vòng lặp", "CompIf":"Điều kiện lọc", "GeneratorExp":"Biểu thức sinh",
    "Pass":"Lệnh rỗng", "Break":"Thoát vòng lặp", "ImportFrom":"Nhập từ mô-đun", "Del":"Xóa",
    "DictComp":"Tạo từ điển bằng biểu thức", "StarredDictElement":"Giải nén cặp khóa và giá trị",
    "Ellipsis":"Dấu ba chấm", "Set":"Tập hợp", "Finally":"Khối xử lý cuối", "Import":"Nhập mô-đun",
    "Imaginary":"Hằng số ảo", "StarredElement":"Giải nén phần tử", "Global":"Biến toàn cục",
    "SetComp":"Tạo tập hợp bằng biểu thức", "NamedExpr":"Biểu thức gán", "Nonlocal":"Biến ở phạm vi bao ngoài",
}
OPERATORS = {
    "Add":"+", "Subtract":"-", "Multiply":"x", "Divide":"/", "FloorDivide":"//", "Modulo":"%",
    "Power":"**", "MatrixMultiply":"@", "BitAnd":"&", "BitOr":"|", "BitXor":"^",
    "LeftShift":"<<", "RightShift":">>", "And":"Và", "Or":"Hoặc", "Not":"Phủ định",
    "Plus":"Dấu cộng", "Minus":"Dấu trừ", "BitInvert":"Đảo bit",
}
OPERATORS.update({key + "Assign": value + "=" for key, value in OPERATORS.copy().items()})


def node_labels(node):
    syntax = SYNTAX.get(node["syntax_type"], node["syntax_type"])
    token = node["name"] or OPERATORS.get(node["token"], node["token"])
    return KINDS[node["kind"]], syntax, token


def table(frame):
    frame = frame.copy()
    for key, labels in (("model", MODELS), ("left", MODELS), ("right", MODELS),
                        ("feature", GROUPS), ("group", GROUPS), ("kind", KINDS), ("type", EDGES)):
        if key in frame:
            frame[key] = frame[key].map(lambda value: labels.get(value, value))
    if frame.index.name == "model":
        frame = frame.rename(index=MODELS).rename_axis("Mô hình")
    return frame.rename(columns=COLUMNS)
