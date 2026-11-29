# IE233 — Large-scale type prediction (v1)

## 1. Mục tiêu và quyết định thiết kế

Đây là **bộ mở rộng**, không thay thế các notebook/module pilot. Giữ `src/model/train.py::TypeClassifier`, `src/model/prepare.py::{words,pad_tokens,edge_pairs,grouped_split,safe_docstring}`, `src/model/evaluate.py::{restore_model,summarize_predictions,paired_outcomes,demo_predict}`, phần tạo node/edge `ProgramGraphBuilder`. Mở rộng selector sang method trực tiếp trong class (kể cả class lồng theo đường dẫn chính xác). Không phân tích nested function, dynamic dispatch hay interprocedural flow. Không đổi embedding, hidden dimension, số bước message passing, dropout, weighted loss hay optimizer. Cả sáu loại edge và bảy nhóm node giữ nguyên. GatedGraphConv không học trọng số riêng theo loại edge; B1 và B2 khác tập kết nối.

**Dataset:** ManyTypes4Py v0.7 `processed_projects_complete` duy nhất, sáu lớp cố định `bool, bytes, dict, float, int, str`. Không trộn clean/complete. Nhãn phải là annotation tường minh trên source gốc tại đúng commit, khớp đầy đủ signature và raw identifier. Không sử dụng annotation suy ra từ source khác, không gộp generic hay tự sinh mẫu. Complete không có bảo đảm type-checked như clean. Một mẫu = một tham số đích, không phải một file/hàm/repository duy nhất. Loại trùng chính xác theo (hash source, qualified function, target). Giới hạn 512 KiB/file, 2.000 node/graph; giữ log trường hợp bị loại. Graph JSON không chứa nhãn; docstring đã lọc bằng hàm cũ, không chứng minh tuyệt đối chống leakage.

**Mục tiêu 60.000 graph hợp lệ**; tối thiểu 50.001 mới được phép chuyển sang huấn luyện large-scale. Chưa xác nhận được số ứng viên thực tế của complete: phải chạy preflight và smoke. Nếu không đạt, dừng và báo số liệu; không nhân bản mẫu để đạt ngưỡng. Tùy số lượng thu hồi, có thể thiết kế protocol riêng với nhãn mở rộng, nhưng không trộn kết quả với fixed-six protocol.

Loại toàn bộ repo và hash source từng xuất hiện trong pilot 500 khỏi corpus mới; giữ nguyên pilot. Chia repository/hash thành train/val/test xấp xỉ 70/15/15; tất cả lớp ở mọi split; val và test mỗi lớp >=20. Không bảo đảm near-clone hoàn toàn độc lập. Split cố định cho mọi budget. 60k tổng tương đương khoảng 42k train / 9k val / 9k test, không phải 60k train. Muốn >50k **train** cần khoảng 75k tổng và điều chỉnh GOAL trước khi freeze.

## 2. Cài đặt

Tại repository `citd-ie233`, giữ nguyên dữ liệu và outputs hiện có. Có thể dùng một branch mới:

```bash
git status --short
git switch -c feat/large-scale-experiment
unzip -n ~/Downloads/IE233_Large_Scale_Experiment.zip
source .venv/bin/activate
python -m unittest discover -s tests -p 'test_large_scale.py' -v
```

Bundle bổ sung `src/scale`, ba notebook `*_large_*`, test và tài liệu này; **cần có các module cũ** từ ba bundle trước. Không cần cài package mới nếu Notebook 01–03 đã chạy với CUDA. Graphviz tùy chọn (chỉ để xuất PNG, DOT vẫn có khi không cài). Chạy notebook bằng kernel venv đã dùng. Không commit `data/large_scale/`, `outputs/large_scale/`, raw source/cache, file tensor và checkpoint dung lượng lớn. Có thể thêm hai đường dẫn này vào `.gitignore` nếu chưa được ignore.

## 3. Notebook 01: thu thập theo từng chặng

1. Lần đầu giữ `RUN_COLLECTION=False`, chạy all để chạy tests và preflight. Preflight đọc archive và tạo `data/large_scale/v1/corpus.sqlite`, không tải source. Xem `candidate_labels_upper_bound`, `candidate_repos`, `scope_counts`, `examples`. Số upper bound là ứng viên metadata trước đối chiếu, không phải graph. Nếu <50.001, chính sách này không đủ: dừng trước full collection và gửi output.
2. Đặt `RUN_COLLECTION=True`, `MAX_JOBS=300`, `GOAL=60000`, `WORKERS=4`, `FREEZE_DATA=False`; chạy cell thu thập. Xem `collection_summary.json`, bảng lỗi, `last_session.valid_samples_per_second`. Đánh giá tỷ lệ thu hồi, nguồn/method và kích thước ổ đĩa bằng `du -sh data/large_scale/v1 data/raw/recovered_sources`. Chỉ tăng worker sau khi đo thực tế. Các request GitHub raw được giới hạn theo số worker; 403/429 dừng sau batch. Không lách giới hạn. Lỗi tạm thời được lưu `retry`/`blocked`; chỉ bật `RETRY_TRANSIENT=True` sau khi xác nhận có thể tiếp tục.
3. Nếu smoke ổn, `MAX_JOBS=0` và chạy cell thu thập đến mục tiêu hoặc hết ứng viên. Được phép dừng và chạy tiếp cùng `RUN`; SQLite commit theo file, source cache theo commit. Nếu dừng đột ngột, batch chưa commit sẽ được xử lý lại. Không chạy hai collector đồng thời. Nếu muốn chạy qua terminal, lệnh tương đương:

```bash
python -m src.scale.collect preflight
python -m src.scale.collect collect --goal 60000 --workers 4 --max-jobs 300
python -m src.scale.collect collect --goal 60000 --workers 4
python -m src.scale.collect summary
```

4. Sau khi đạt >=50.001 và đủ support, `RUN_COLLECTION=False`, `FREEZE_DATA=True`, `RUN_GRAPH_EDA=True`; chạy cell freeze và phân tích. Sau freeze, không collect thêm vào run này. Khi cần thay đổi corpus, dùng run mới và cùng protocol hoặc ghi rõ protocol mới. `EXPORT_JSONL=True` là tùy chọn, xuất toàn bộ graph JSONL.gz và labels.csv riêng để nộp/kiểm tra. Không cần export để train.

Đường dẫn archive/spec/pilot mặc định tương ứng pipeline đã chạy:

```
data/raw/ManyTypes4PyDataset-v0.7.tar.gz
data/raw/ManyTypes4PyDataset-v0.7/ManyTypes4PyDataset.spec
data/interim/masking/input_manifest.jsonl
```

Preflight đóng băng hash archive/spec/pilot. Giữ nguyên các file này. Các data đã chạy thành công ở 500 mẫu không bị ghi đè. Corpus SQLite chứa graph JSON nén, doc đã lọc, snippet đã mask phục vụ phân tích (không dùng snippet làm feature), label và metadata. Giữ DB + backup sau khi dừng collector. Không copy riêng DB đang có writer/WAL đang chạy. Không chia sẻ raw source bên ngoài khi chưa xem điều khoản/license của dự án nguồn.

## 4. Notebook 02: thực nghiệm

Mặc định kế hoạch được khóa trước khi test:

| Run | Số mẫu train | Seed | Vai trò |
|---|---:|---:|---|
| 500_seed42 | 500 | 42 | Mức dữ liệu nhỏ trên corpus mới |
| 5000_seed42 | 5.000 | 42 | Mức trung gian |
| 20000_seed42 | 20.000 | 42 | Mức lớn |
| full_seed42 | Toàn bộ train | 42 | Thí nghiệm chính |
| full_seed43 | Toàn bộ train | 43 | Độ biến thiên khi huấn luyện |
| full_seed44 | Toàn bộ train | 44 | Độ biến thiên khi huấn luyện |

4 neural models + Majority trên mỗi run, tối đa 24 neural trainings theo kế hoạch mặc định. Nếu muốn giảm thời gian, chọn plan nhỏ hơn **trước lần chạy Notebook 02 đầu tiên**, giữ full_seed42, và giữ test chưa mở. Mặc định `RUN_COUNT=1` chỉ chạy run đầu để đo thời gian và xác nhận; tăng dần đến `len(PLAN)` khi ổn định. `RUN_COUNT` không làm đổi plan. Không đổi hyperparameter sau khi đã xem test. Thay plan cần protocol/output mới (giữ freeze nếu chưa test), không âm thầm ghi đè kết quả.

Cùng validation/test cho tất cả budget. Tập train lồng nhau theo lớp; vocab fit chỉ trên train của từng budget, không train vocab trên validation/test. Đường learning curve phản ánh đồng thời lượng dữ liệu, độ phong phú vocab và số update trên mỗi epoch; không phải một thí nghiệm cố định số update. So sánh B0/B1/B2 trong cùng budget/seed mới là đối chứng chính. So sánh pilot 500 với full chỉ là tham khảo vì khác subset, scope và split.

Mỗi experiment giữ `packed_train`, `packed_val` (memory-mapped arrays, không giữ toàn bộ graph objects RAM). Vocab name/kind/syntax/doc giống quy tắc cũ, tensor IDs lưu uint16/int32 trên đĩa rồi đổi sang torch.long khi batch. Cả bốn model dùng chung encoding. `batch_size=32, hidden=96, steps=4, lr=.002, epochs=30, patience=7`. Giữ weighted CE (inverse sqrt train class counts), AdamW, gradient clip và selection bằng validation Macro-F1. Checkpoint resume lưu mỗi epoch gồm optimizer, RNG và best state; chạy lại cùng seed/config/device để tiếp tục. Đổi device/config/code thì dùng experiment mới. GPU seed không bảo đảm bitwise deterministic. Validation reproduction gate kiểm tra sai khác metric; nếu không khớp, kiểm tra môi trường và checkpoint trước test.

## 5. Notebook 03: mở test đúng một giai đoạn

Chỉ bật `RUN_TEST=True` sau khi mọi experiment trong `plan.json` đã hoàn thành. Notebook ghi marker `test_started.json`, kiểm tra frozen corpus, plan, checkpoint/vocab SHA, validation metrics rồi đánh giá. Không dùng test để chọn checkpoint/model/hyperparameter. Nếu lỗi khi đánh giá, sửa lỗi kỹ thuật (không thay mô hình), giữ marker và chạy lại. Nếu muốn làm thí nghiệm cải tiến sau khi đã nhìn test, dành test set mới độc lập.

Kết quả: Top-1/3/5, Macro-F1, per-class P/R/F1, confusion, int/float, paired outcomes, bootstrap chênh lệch Top-1 theo repository, context OOV/doc/usage/module-method, overconfidence, case study, demo. Learning curve cùng test set; mean/std theo ba seed full (không phải 3 test độc lập). Top-5 vẫn ít phân biệt vì chỉ 6 lớp. Không suy diễn nguyên nhân causal từ ví dụ hay chỉ số subgroup. Bootstrap theo repo là CI mô tả; không loại trừ mọi quan hệ giữa repo.

## 6. Cấu trúc và kết quả cần gửi

```
notebooks/01_large_data_graph.ipynb
notebooks/02_large_model_training.ipynb
notebooks/03_large_evaluation.ipynb
src/scale/collect.py        # index + download + alignment + SQLite resume
src/scale/qualified.py      # mask & qualified selector; reuse ProgramGraphBuilder
src/scale/dataset.py        # freeze, split, nested samples, stream vocab, memmap
src/scale/training.py       # original model, training resume
src/scale/analysis.py       # streaming graph report + held-out eval
tests/test_large_scale.py
data/large_scale/v1/      # corpus, frozen split, optional JSON export
outputs/large_scale/v1/   # metrics, experiments, evaluation
```

Ở bước đầu gửi `outputs/large_scale/v1/preflight.json` và `collection_summary.json` (sau smoke), kèm vài dòng lỗi nếu có. Khi hoàn tất, gửi các CSV/JSON/PNG từ output; không gửi `packed_*`, `.pt`, DB hay toàn bộ source. Có thể nén nhẹ bằng:

```bash
zip -r large_scale_metrics.zip outputs/large_scale/v1 \
  -x '*/packed_*/*' '*.pt' '*.pt.part' '*.bin' '*.npy'
```

## 7. Những gì cần đưa vào báo cáo

- Bảng tất cả 7 node kinds (`function`, `parameter`, `variable`, `occurrence`, `identifier`, `syntax`, `expression`), 6 edge types (`SYNTAX_CHILD`, `DECLARES`, `PARAM_OF`, `USED_AT`, `WRITTEN_AT`, `ASSIGNED_FROM`), và thống kê mọi syntax type thực tế.
- Long-tail nhãn thô complete (trên function containers nhận diện được), histogram lớp sau lọc, tỷ lệ loại trừ, size graph, connectivity, ví dụ graph lấy từ train.
- Mô tả nguồn dữ liệu, version, class policy, alignment, single-target masking, exact dedup, grouped split, train-only features.
- Giữ phương pháp pilot, trình bày learning curves và kết quả đối chứng theo budget/seed, confusion matrix đặc biệt int/float, phân tích ngữ cảnh sử dụng.
- Hạn chế: complete chưa bảo đảm type-checked, only six classes, scope hạn chế, file/node caps, nguồn không recover được, near-duplicate chưa kiểm soát hoàn toàn, GatedGraphConv không phân biệt relation weights, embedding học từ đầu.

Nguồn dataset: https://zenodo.org/records/5244636 ; https://github.com/saltudelft/many-types-4-py-dataset .

## 8. Trạng thái kiểm thử của bundle

Đã kiểm tra cú pháp module/cell và schema ba notebook. Test mô phỏng: index, alignment, dedup, split, vocab, storage và checksum. Chưa chạy ManyTypes4Py complete thật, LibCST/PyG tests và huấn luyện CUDA trong container do thiếu archive và dependency. Cần chạy đầy đủ 9 test trên máy bạn; nếu schema complete hoặc CST method khác kỳ vọng, preflight/smoke phải được xem trước full collection. Không có số liệu >50k hoặc kết quả model mới được điền sẵn.
