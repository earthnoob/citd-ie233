# IE233 · Dự đoán kiểu tham số Python bằng GGNN

Ba notebook dùng đồ thị chương trình để phân loại tham số hàm thành sáu kiểu `bool`, `bytes`, `dict`, `float`, `int` và `str`. Nhánh này đi kèm ba đồ thị thật thuộc tập train, mô hình B2 Semantic và số liệu chính thức của lần chạy `full_seed42`. Sau khi cài thư viện, toàn bộ phần demo chạy trên CPU và dùng dữ liệu có sẵn trong Git.

## Chạy thử trên máy mới

Các lệnh dưới dùng **Python 3.12**, Linux hoặc WSL2 và được chạy trong cùng một terminal. Ví dụ mặc định có thể chạy trong vài giây sau khi cài đặt.

```bash
git clone --branch feat/large-scale-standalone --single-branch https://github.com/earthnoob/citd-ie233.git
cd citd-ie233
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.11.0+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-notebook.txt
python -m src.scale.demo
```

Ví dụ dự đoán kiểu của `value` trong `return value.strip().lower()`. Kết quả mong đợi là **str**, xác suất khoảng **0,910956**. Để thử mã của bạn, đặt một hàm cấp module trong tệp Python, bỏ annotation của tham số đích rồi gọi `python -m src.scale.demo --source my_code.py --function ten_ham --target ten_tham_so`. Công cụ phân tích cú pháp của hàm.

## Chạy notebook và kiểm tra

```bash
python -m unittest discover -s tests -v
python -m jupyterlab
```

Mở lần lượt ba notebook trong `src/`, chọn kernel của môi trường vừa tạo và dùng **Run All Cells**. Chế độ mặc định `sample` chỉ đọc tệp đóng gói, dựng đồ thị và chạy inference. Graphviz là tùy chọn để hiển thị hình SVG, bảng đỉnh/cạnh và biểu diễn DOT có sẵn khi máy chưa cài Graphviz.

| Notebook | Nội dung trong chế độ mẫu |
|---|---|
| [01 · Dữ liệu và đồ thị](src/01_large_data_graph.ipynb) | Quy mô toàn bộ corpus, ba mẫu train có nguồn, mã đã che kiểu, bảng đỉnh/cạnh và đồ thị của một mẫu. |
| [02 · Mô hình và huấn luyện](src/02_large_model_training.ipynb) | Nạp checkpoint, xem kiến trúc B2, số tham số, đường huấn luyện và bảng validation đã lưu. |
| [03 · Đánh giá và demo](src/03_large_evaluation.ipynb) | So sánh các mô hình, confusion matrix, lỗi int/float và dự đoán mới bằng B2. |

## Dữ liệu và kết quả

Corpus chính thức có **94.653 graph**, từ **2.880 repository**. Số mẫu train/validation/test lần lượt là **66.447 / 14.164 / 14.042**. Trên test, B2 Semantic đạt Top-1 **83,47%**, Top-5 **99,73%** và Macro-F1 **69,40%**. Ba mẫu minh họa trong Git có nhãn `str`, `str`, `int`. Chúng dùng để lần theo cách mã nguồn trở thành đồ thị. Các chỉ số đánh giá được tính trên toàn bộ tập test của lần chạy chính thức. [Bảng kết quả gốc](data/sample/results/test_metrics.csv) · [Danh sách mẫu và nguồn](data/sample/samples.json)

Để phân tích lại corpus đầy đủ đã có trên máy, chạy một lần huấn luyện mới, hoặc tự thu thập dữ liệu từ archive, xem [hướng dẫn large-scale](src/LARGE_SCALE_GUIDE.md). Corpus đầy đủ và dữ liệu sinh trong quá trình chạy nằm ngoài Git.
