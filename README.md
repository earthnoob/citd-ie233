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

Mở lần lượt ba notebook trong `src/`, chọn môi trường vừa cài và chạy tất cả các ô. Chế độ `report` xuất hình **PNG và SVG** vào `outputs/large_scale/v2/`. Cài **Graphviz** trên hệ điều hành (Ubuntu/WSL: `sudo apt install graphviz`) và kiểm tra bằng `dot -V`. Để xuất hình, đặt `IE233_MODE=report` và `IE233_V1_DIR` đến thư mục chứa ba gói kết quả v1 hoặc thư mục kết quả v1 đã giải nén. Nếu có dữ liệu SQLite, dùng cách đọc trực tiếp ở mục 1 của hướng dẫn. Bản sao mới chưa có dữ liệu v1 vẫn chạy được ở chế độ minh họa.

| Notebook | Dữ liệu sử dụng và kết quả xuất |
|---|---|
| [01 · Dữ liệu và đồ thị](src/01_large_data_graph.ipynb) | Chương 2 và 4. Đọc bảng của toàn bộ 94.653 đồ thị, đếm theo nhãn và tập, so sánh kích thước, loại đỉnh/cạnh, vẽ đồ thị hai phía và một đồ thị chương trình thật. Có thể đặt `IE233_RUN_DIR` để đọc trực tiếp toàn bộ đồ thị trong SQLite chính thức. |
| [02 · Mô hình và huấn luyện](src/02_large_model_training.ipynb) | Đọc trọng số, số tham số và lịch sử huấn luyện chính thức, xuất hai đường diễn biến cho chương 5. |
| [03 · Đánh giá và dự đoán](src/03_large_evaluation.ipynb) | Chương 5. Xuất so sánh năm mô hình trên 14.042 mẫu kiểm thử, F1 từng kiểu, ma trận nhầm lẫn và chạy dự đoán từ trọng số B2. |

Chế độ `sample` vẫn dùng được để xem nhanh ba đồ thị huấn luyện. Chế độ `full` dùng cho một lần huấn luyện và đánh giá riêng. [Dữ liệu đầu vào, nguồn số liệu làm sạch và danh mục hình](src/LARGE_SCALE_GUIDE.md)

## Dữ liệu và kết quả

Corpus chính thức có **94.653 graph**, từ **2.880 repository**. Số mẫu train/validation/test lần lượt là **66.447 / 14.164 / 14.042**. Trên test, B2 Semantic đạt Top-1 **83,47%**, Top-5 **99,73%** và Macro-F1 **69,40%**. Ba mẫu minh họa trong Git có nhãn `str`, `str`, `int`. Chúng dùng để lần theo cách mã nguồn trở thành đồ thị. Các chỉ số đánh giá được tính trên toàn bộ tập test của lần chạy chính thức. [Bảng kết quả gốc](data/sample/results/test_metrics.csv) · [Danh sách mẫu và nguồn](data/sample/samples.json)

Để phân tích lại corpus đầy đủ đã có trên máy, chạy một lần huấn luyện mới, hoặc tự thu thập dữ liệu từ archive, xem [hướng dẫn large-scale](src/LARGE_SCALE_GUIDE.md). Corpus đầy đủ và dữ liệu sinh trong quá trình chạy nằm ngoài Git.
