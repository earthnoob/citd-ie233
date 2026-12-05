# Hướng dẫn chạy thí nghiệm large-scale

Cài môi trường theo [README](../README.md) và chạy các lệnh dưới từ thư mục gốc của repo. Python 3.12, PyTorch 2.11.0 và PyG 2.8.1 là cấu hình CPU dùng cho demo. Lần huấn luyện gốc dùng PyTorch 2.11.0+cu128. Nếu có GPU NVIDIA và driver tương thích, thay bước cài PyTorch CPU bằng lệnh dưới rồi cài cùng `requirements-notebook.txt`. Bộ thu thập dùng khóa tệp POSIX và hỗ trợ Linux/WSL2.

```bash
python -m pip install "torch==2.11.0+cu128" --extra-index-url https://download.pytorch.org/whl/cu128
```

## 1. Xuất hình cho báo cáo từ thực nghiệm chính thức

Cài môi trường và Graphviz theo README, rồi chọn một trong hai nguồn sau. Chạy sổ tay 01 → 02 → 03 trong cùng môi trường.

**Dùng kết quả v1 đã có.** Nếu đã có thư mục `outputs/large_scale/v1/` đầy đủ, chương trình tự tìm ở đó. Nếu còn các gói nén, đặt `v1.zip`, `outputs(3).zip` và `evaluation_results.zip` cạnh nhau trong một thư mục rồi trỏ `IE233_V1_DIR` đến thư mục đó. Có thể dùng thư mục v1 đã giải nén có cả `data_graph/`, `experiments/full_seed42/` và `evaluation/full_seed42/`. Ví dụ chạy trên Linux hoặc WSL:

```bash
export IE233_MODE=report
unset IE233_RUN_DIR
export IE233_V1_DIR="/duong/dan/den/thu_muc_chua_ba_zip"
python -m jupyterlab
```

Sổ tay 01 đọc một hàng cho mỗi đồ thị từ `data_graph/graph_metrics.csv`, ghép mã mẫu huấn luyện và xác thực từ `packed_train/ids.json`, `packed_val/ids.json` và mã mẫu kiểm thử từ `test_predictions.csv`. Sau khi sắp xếp, SHA-256 của bảng khôi phục phải trùng với `split.csv` chính thức. Các loại đỉnh và cạnh lấy từ `data_graph/graph_summary.json`. Đồ thị minh họa có cùng mã mẫu, mã băm đồ thị và nhãn với một hàng của tập huấn luyện. Tệp `chuong_4/nguon.json` ghi nguồn đã dùng.

**Đọc trực tiếp dữ liệu sạch.** Giữ `IE233_MODE=report` và đặt `IE233_RUN_DIR` tới thư mục chứa `corpus.sqlite`, `split.csv` và `frozen.json` chính thức như mô tả ở mục 2. Sổ tay 01 kiểm tra mã băm, đọc từng đồ thị đã nén, kiểm tra kích thước và đếm lại loại đỉnh/cạnh. Số liệu trước và sau làm sạch lấy từ `preflight.json` và `collection_summary.json` trong cùng thư mục dữ liệu sạch, hoặc từ `IE233_V1_DIR` khi hai nhật ký ở nơi khác. Khởi động lại Jupyter sau khi đổi biến môi trường.

Hai cách đều xuất vào `outputs/large_scale/v2/`. Chế độ báo cáo báo lỗi nếu thiếu đầu vào, không tự chuyển sang ba đồ thị mẫu. Sổ tay 02 và 03 đọc kết quả chính thức và trọng số B2 mà không huấn luyện lại.

| Phần | Đầu ra chính | Cách đọc |
|---|---|---|
| Chương 2 · Dữ liệu và khám phá | `chuong_2/lam_sach`, `phan_bo_nhan`, các bảng CSV | Bắt đầu bằng ManyTypes4Py v0.7 và đơn vị một tham số đích. Sau bước đối chiếu và làm sạch, trình bày cách chia tập, số lượng sáu nhãn và tỷ lệ từng kiểu trong mỗi tập. |
| Chương 4 · Biểu diễn đồ thị | `chuong_4/dac_diem_tung_tap.csv`, `kich_thuoc_do_thi`, `loai_dinh_canh`, `hai_phia_pham_vi_nhan`, `do_thi_chuong_trinh`, `do_thi_con` | Đối chiếu ba tập, giải thích đỉnh/cạnh, dùng bảng đỉnh/cạnh và mã Python đã che kiểu cho cùng ví dụ. Đồ thị hai phía tổng hợp số tham số theo phạm vi khai báo và kiểu. GGNN học trên đồ thị chương trình của từng tham số. |
| Chương 5 · Thực nghiệm và đánh giá | `chuong_5/qua_trinh_huan_luyen`, `so_sanh_mo_hinh`, `f1_tung_kieu`, `ma_tran_nham_lan_B2`, `du_doan_vi_du` | Đọc hạng nhất, năm hạng đầu và F1 trung bình trên cùng tập kiểm thử. Minh họa bằng dự đoán mới và một trường hợp sai đã lưu, rồi phân tích lỗi hai chiều giữa `int` và `float`. |

**Đối chiếu số liệu làm sạch.** Nhật ký `preflight.json` cho số lượt ghi nhãn kiểu không rỗng, số cách ghi kiểu và cận trên số ứng viên thuộc sáu kiểu. Từ `collection_summary.json`, lấy số tham số đã khớp, trừ số mẫu lỗi khi trích xuất và số mẫu trùng rồi đối chiếu với tổng đồ thị trong `frozen_summary.json`. Sổ tay 01 hiển thị các số liệu đọc được và lưu bảng vào `chuong_2/lam_sach.csv`. Chênh lệch từ số ứng viên đến số đã khớp gồm nhiều nguyên nhân như khả năng lấy đúng tệp và khớp chữ ký hàm. Các bộ đếm lỗi theo tệp, hàm và tham số dùng đơn vị khác nhau. Số liệu này thuộc lần thu thập lịch sử. Tự thu thập lại theo mục 3 có thể cho số khác.

**Gợi ý đọc kết quả.** Tỷ lệ mẫu `str` trong toàn bộ dữ liệu là 61,87%, so với 2,77% của `bytes`. Mọi tập đều có đủ sáu nhãn. B2 có tỷ lệ đúng hạng nhất cao hơn B0 theo tên 6,30 điểm phần trăm, nhưng F1 trung bình theo lớp chỉ đạt 69,40%. Khi mô tả lỗi `int` và `float`, dùng số mẫu thật của từng kiểu làm mẫu số. Các hình và bảng từ ba chương dùng số thứ tự, chú thích, nguồn và tham chiếu trong lời văn của báo cáo.

### Minh họa nhanh với ba mẫu


`python -m src.scale.demo` chạy B2 trên CPU. Để giới hạn phần minh họa vào ba ví dụ, đặt `export IE233_MODE=sample` trước khi mở Jupyter. Notebook 01 đọc dữ liệu mẫu, Notebook 02 mở checkpoint và lịch sử huấn luyện, Notebook 03 đọc kết quả test đã lưu và dự đoán một hàm mới. Dữ liệu mẫu nằm tại `data/sample/`.

| Thành phần | Xuất xứ và cách kiểm tra |
|---|---|
| `samples.json`, `graphs/` | Ba graph và đoạn mã đã che kiểu do pipeline xuất từ tập train. Mỗi bản ghi giữ sample ID, repo, tên hàm đầy đủ, tham số đích, nhãn và hash. Tên hàm trong snippet chỉ chứa phần định nghĩa của hàm hoặc method. |
| `model/B2_semantic.pt`, `model/vocab.json`, `model/run_config.json` | Trọng số B2, bộ mã hóa fit trên train và cấu hình gốc của `full_seed42`. Checkpoint là state dict được nạp trên CPU với `weights_only=True`. |
| `results/` | Bản sao số liệu chính thức, đường huấn luyện, validation, lỗi theo lớp, ví dụ định tính và dự đoán tham chiếu. Khi dùng mẫu, các notebook chỉ đọc thư mục này. |
| `sha256.json` | Checksum của từng tệp mẫu. Bộ test còn dựng lại ba graph từ mã đã che kiểu và so sánh sáu xác suất của demo với đầu ra tham chiếu ở sai số tuyệt đối 0,00001. |

Có thể thực thi cả ba notebook từ terminal và lưu bản đã chạy vào thư mục riêng.

```bash
mkdir -p outputs/notebook-check
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=python3 \
  --ExecutePreprocessor.timeout=300 --output-dir="$PWD/outputs/notebook-check" \
  src/01_large_data_graph.ipynb src/02_large_model_training.ipynb src/03_large_evaluation.ipynb
```

## 2. Dùng corpus đã đóng băng, bỏ qua toàn bộ fetch

Chép một snapshot nhất quán của `corpus.sqlite`, `frozen.json` và `split.csv` vào **cùng thư mục**. Sao lưu sau khi collector đã dừng và DB đã đóng, hoặc dùng chức năng backup của SQLite để gộp cả các giao dịch trong WAL. Riêng `frozen_summary.json`, các bảng metrics hoặc các tensor `packed_train/` chưa đủ để khôi phục đồ thị của toàn bộ corpus.

Đối với corpus chính thức, fingerprint nội dung là `5ee072ca02a431f655cf4f0be3071c2cbc87f05ae1f07d2a6f4f3dd78d8e0b23` và SHA-256 của `split.csv` là `05bbaed828f6b19adb7004b911156e83a2a345f032ee77a12b284116bc731a7e`. Hàm `load_frozen` kiểm tra lại cả hai và đọc DB ở chế độ chỉ đọc.

```bash
export IE233_MODE=full
export IE233_RUN_DIR="$PWD/data/large_scale/official"
export IE233_OUTPUT_DIR="$PWD/outputs/large_scale/standalone"
python -c 'import os; from src.scale.dataset import load_frozen; f,_=load_frozen(os.environ["IE233_RUN_DIR"]); print(f["counts"], f["corpus_sha256"])'
python -m jupyterlab
```

1. **Notebook 01** đọc split và các graph đã lưu. Bảng thống kê và graph minh họa được xuất vào `$IE233_OUTPUT_DIR/data_graph/`.
2. **Notebook 02** huấn luyện bốn mô hình và tính Majority baseline trên cùng corpus, seed 42. Kết quả mới ở `experiments/full_seed42/` bên trong thư mục output. Có thể tiếp tục lần huấn luyện bị dừng với cùng môi trường, mã, dữ liệu và cấu hình. Dùng thư mục kết quả mới cho thí nghiệm mới. Code kiểm tra hash của các tệp liên quan khi khôi phục.
3. **Notebook 03** đọc kết quả đánh giá trong thư mục output. Với một lần huấn luyện mới đã chốt, đóng JupyterLab rồi khởi động lại bằng lệnh dưới để cho phép đánh giá test. Biến này phải có trong môi trường của kernel. Mở lại Notebook 03 với kernel mới. Kết quả đi vào `evaluation/full_seed42/`. Lần sau có thể đọc lại các bảng mà không bật biến này. Để xem điểm công bố ban đầu và xuất hình, dùng chế độ báo cáo.

```bash
IE233_EVALUATE_TEST=1 python -m jupyterlab
```

Các bản ghi huấn luyện cũ có hash mã của commit gốc. Nhánh này lưu snapshot kết quả và hỗ trợ đọc corpus đã đóng băng, còn checkpoint resume của một lần huấn luyện mới đi cùng phiên bản mã của lần đó. Để quay về chế độ báo cáo, chạy `unset IE233_MODE IE233_RUN_DIR IE233_OUTPUT_DIR IE233_EVALUATE_TEST` và khởi động kernel/JupyterLab mới.

## 3. Tự xây một corpus large-scale mới

Bước này chỉ cần khi bạn muốn thu thập corpus riêng. Lấy archive v0.7 đầy đủ và tệp `ManyTypes4PyDataset.spec` của cùng bản phát hành. Collector quét `processed_projects_complete` trong archive, ghép nhãn với annotation của tham số đúng vị trí trong source ở commit chỉ định và che annotation trước khi dựng graph. Đường dẫn mặc định là `data/raw/ManyTypes4PyDataset-v0.7.tar.gz` và `data/raw/ManyTypes4PyDataset-v0.7/ManyTypes4PyDataset.spec`. Có thể truyền đường dẫn khác bằng `--archive` và `--spec` ở lệnh preflight. [ManyTypes4Py v0.7 trên Zenodo](https://zenodo.org/records/5244636) · [ManyTypes4Py và tệp spec](https://github.com/saltudelft/many-types-4-py-dataset)

```bash
export IE233_MODE=full
export IE233_RUN_DIR="$PWD/data/large_scale/standalone"
export IE233_OUTPUT_DIR="$PWD/outputs/large_scale/new-corpus"
python -m src.scale.collect preflight --run "$IE233_RUN_DIR"
python -m src.scale.collect collect --run "$IE233_RUN_DIR" --goal 60000 --workers 4 --max-jobs 300
python -m src.scale.collect summary --run "$IE233_RUN_DIR"
```

Kiểm tra số ứng viên, số graph hợp lệ và lỗi tải, rồi tiếp tục vào cùng thư mục. Source được cache theo repo/commit. Với lỗi mạng tạm thời, có thể thêm `--retry` sau khi dịch vụ hoạt động trở lại. Giai đoạn đóng băng yêu cầu tối thiểu 50.001 mẫu, đủ sáu nhãn và ít nhất 20 mẫu mỗi lớp trong validation/test. Số mục tiêu 60.000 điều khiển collector, số graph thực thu phụ thuộc nguồn truy cập được.

```bash
python -m src.scale.collect collect --run "$IE233_RUN_DIR" --goal 60000 --workers 4
python -m src.scale.collect freeze --run "$IE233_RUN_DIR"
python -m jupyterlab
```

Chạy tiếp ba notebook theo mục 2. Quy trình thu thập của nhánh này dùng toàn bộ repo đủ điều kiện trong archive. Corpus mới do đó có thể khác corpus lịch sử, vốn đã loại một số repo/hash từ giai đoạn khảo sát trước đó. Một snapshot có đúng hai hash ở mục 2 mới xác định được bộ dữ liệu chính thức. Các thư mục `data/raw/`, `data/large_scale/`, `outputs/` và checkpoint huấn luyện mới được Git bỏ qua.
