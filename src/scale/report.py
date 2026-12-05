"""Số liệu và hình cho báo cáo chính thức, độc lập với thư mục huấn luyện."""
from collections import Counter
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import Path as ZipPath, ZipFile

import matplotlib.pyplot as plt
import pandas as pd

from src.graph.visualize_graph import neighborhood, to_dot
from .demo import SAMPLE, verify_sample
from .notebook_vi import EDGES, KINDS, node_labels

OUTPUT = SAMPLE.parents[1] / "outputs/large_scale/v2"
PARTS = {"train": "Huấn luyện", "val": "Xác thực", "test": "Kiểm thử"}


def save_chart(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(directory / f"{name}.{ext}", dpi=220, bbox_inches="tight", facecolor="white")


@contextmanager
def historical_files(directory):
    """Đọc bảng v1 từ một thư mục đã giải nén hoặc các gói ZIP đặt cạnh nhau."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Thiếu thư mục {directory}. Đặt IE233_V1_DIR theo mục 1 của hướng dẫn.")
    with ExitStack() as stack:
        roots = [directory]
        # Mỗi ZIP giữ nguyên cấu trúc v1/ hoặc outputs/large_scale/v1/ của lần chạy.
        for pattern in ("v1*.zip", "outputs*.zip", "evaluation_results*.zip"):
            for path in sorted(directory.glob(pattern)):
                archive = stack.enter_context(ZipFile(path))
                base = ZipPath(archive)
                roots.extend([base / "v1", base / "outputs" / "large_scale" / "v1"])

        def locate(name):
            for root in roots:
                candidate = root / name
                if candidate.is_file():
                    return candidate
            raise FileNotFoundError(f"Thiếu {name} trong {directory}. Xem mục 1 của LARGE_SCALE_GUIDE.md.")
        yield locate


def archived_split(locate, frozen):
    """Khôi phục và kiểm tra từng hàng của split.csv từ chỉ mục và kết quả v1."""
    exp = "experiments/full_seed42/"
    with locate("data_graph/graph_metrics.csv").open("rb") as source:
        frame = pd.read_csv(source, keep_default_na=False)
    ids = {}
    for part in ("train", "val"):
        ids[part] = json.loads(locate(exp + f"packed_{part}/ids.json").read_bytes())
    with locate("evaluation/full_seed42/test_predictions.csv").open("rb") as source:
        pred = pd.read_csv(source, usecols=["model", "sample_id"])
    ids["test"] = pred.loc[pred.model == "B2_semantic", "sample_id"].tolist()
    frame["split"] = frame.sample_id.map({sid: part for part, group in ids.items() for sid in group})
    with locate(exp + "train_manifest.csv").open("rb") as source:
        columns = pd.read_csv(source, nrows=0).columns
    frame = frame[columns].sort_values(["split", "sample_id"])
    raw = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != frozen["split_sha256"]:
        raise ValueError("Không khôi phục được đúng bảng chia tập chính thức từ các tệp v1.")
    return frame


def official_data(run=None, v1=None):
    """Ưu tiên đọc toàn bộ đồ thị trong SQLite khi người chạy chỉ định đường dẫn."""
    sample = verify_sample()[0]
    frozen = json.loads((SAMPLE / "results/frozen_summary.json").read_text())
    if run is None:
        with historical_files(v1 or OUTPUT.parent / "v1") as locate:
            saved = json.loads(locate("frozen_summary.json").read_bytes())
            frame = archived_split(locate, frozen)
            audit = {k: json.loads(locate(name).read_bytes()) for k, name in (
                ("preflight", "preflight.json"), ("collection", "collection_summary.json"),
                ("graph", "data_graph/graph_summary.json"))}
        graph = json.loads((SAMPLE / sample["graph"]).read_text())
        snippet = (SAMPLE / sample["source"]).read_text()
        origin = "Bảng từng đồ thị, chỉ mục chia tập và thống kê đỉnh/cạnh chính thức của v1"
    else:
        from .dataset import graph_for, load_frozen, readonly
        saved, frame = load_frozen(run)
        if saved["corpus_sha256"] != frozen["corpus_sha256"] or saved["split_sha256"] != frozen["split_sha256"]:
            raise ValueError("Dữ liệu hoặc cách chia tập khác lần chạy chính thức.")
        with historical_files(v1 or run) as locate:
            audit = {k: json.loads(locate(name).read_bytes()) for k, name in (
                ("preflight", "preflight.json"), ("collection", "collection_summary.json"))}
        kinds, edges = Counter(), Counter()
        with readonly(run) as db:
            for row in frame.itertuples(index=False):
                g, _, _ = graph_for(db, row.sample_id)
                if len(g["nodes"]) != row.num_nodes or len(g["edges"]) != row.num_edges:
                    raise ValueError(f"Kích thước đồ thị sai: {row.sample_id}")
                kinds.update(n["kind"] for n in g["nodes"])
                edges.update(e["type"] for e in g["edges"])
            graph, _, snippet = graph_for(db, sample["sample_id"])
        audit["graph"] = {"node_kinds": kinds, "edges": edges}
        origin = "Toàn bộ đồ thị đọc trực tiếp từ corpus.sqlite đã kiểm tra mã băm"

    for key in ("corpus_sha256", "split_sha256"):
        if saved[key] != frozen[key]:
            raise ValueError("Nhật ký và bảng chia tập không cùng lần chạy.")
        audit[key] = saved[key]
    example = frame.loc[frame.sample_id == sample["sample_id"]].iloc[0].to_dict()
    for key in ("repo_id", "split", "function", "target", "label", "graph_sha256"):
        if example[key] != sample[key]:
            raise ValueError("Ví dụ minh họa khác bản ghi của tập huấn luyện.")
    counts = pd.crosstab(frame.label, frame.split)
    expected = pd.DataFrame(frozen["class_counts"]).sort_index().sort_index(axis=1)
    if not counts.equals(expected) or len(frame) != audit["collection"]["samples"]:
        raise ValueError("Phân bố nhãn khác dữ liệu chính thức.")
    if (frame.repo_id.nunique() != audit["collection"]["repositories"]
            or int(frame.num_nodes.sum()) != sum(audit["graph"]["node_kinds"].values())
            or int(frame.num_edges.sum()) != sum(audit["graph"]["edges"].values())):
        raise ValueError("Tổng số kho, đỉnh hoặc cạnh khác dữ liệu chính thức.")
    return frame, audit, example, graph, snippet, origin


def data_figures(frame, audit, directory):
    directory.mkdir(parents=True, exist_ok=True)
    pre, collected = audit["preflight"], audit["collection"]
    stages = pd.Series({
        "Lượt ghi nhãn kiểu khác rỗng": pre["raw_parameter_labels_recognized"],
        "Ứng viên thuộc sáu kiểu (cận trên)": pre["candidate_labels_upper_bound"],
        "Tham số đã đối chiếu": collected["extraction_counts"]["aligned"],
        "Đồ thị hợp lệ sau loại trùng": collected["samples"],
    }, name="Số lượng").rename_axis("Giai đoạn")
    stages.to_csv(directory / "lam_sach.csv")
    fig, ax = plt.subplots(figsize=(8.2, 3))
    stages.plot.barh(color="#377486", ax=ax)
    ax.invert_yaxis()
    ax.set(xlabel="Số lượt ghi nhãn / tham số", ylabel="", title="Từ nhãn kiểu đến đồ thị hợp lệ")
    ax.bar_label(ax.containers[0], padding=3)
    ax.margins(x=.16)
    save_chart(ax.figure, directory, "lam_sach")
    plt.close(fig)

    counts = pd.crosstab(frame.label, frame.split)[list(PARTS)].rename(columns=PARTS)
    counts["Toàn bộ"] = counts.sum(axis=1)
    counts = counts.sort_values("Toàn bộ", ascending=False).rename_axis("Kiểu tham số")
    rates = counts.div(counts.sum(axis=0), axis=1).mul(100)
    split = counts[list(PARTS.values())].sum().rename("Số mẫu").to_frame()
    split.index.name = "Tập"
    split["Tỷ lệ toàn bộ (%)"] = 100 * split["Số mẫu"] / len(frame)
    split.to_csv(directory / "chia_tap.csv")
    counts.to_csv(directory / "so_luong_theo_nhan.csv")
    rates.to_csv(directory / "ty_le_trong_tung_tap.csv", float_format="%.4f")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    counts["Toàn bộ"].plot.bar(ax=axes[0], color="#377486", rot=0)
    axes[0].set(title="(a) Toàn bộ dữ liệu", ylabel="Số mẫu", xlabel="Kiểu tham số")
    axes[0].bar_label(axes[0].containers[0], fontsize=8)
    rates[list(PARTS.values())].plot.bar(ax=axes[1], rot=0, color=["#377486", "#E0A03E", "#71588C"])
    axes[1].set(title="(b) Phân bố trong từng tập", ylabel="Tỷ lệ mẫu trong tập (%)", xlabel="Kiểu tham số")
    axes[1].legend(title=None)
    save_chart(fig, directory, "phan_bo_nhan")
    plt.close(fig)
    return stages, split, counts, rates


def render_dot(content, directory, name):
    dot = directory / f"{name}.dot"
    dot.write_text(content, encoding="utf-8")
    if not shutil.which("dot"):
        raise FileNotFoundError("Cần cài Graphviz và thêm dot vào PATH để xuất hình đồ thị.")
    for ext in ("png", "svg"):
        subprocess.run(["dot", f"-T{ext}", str(dot), "-o", str(dot.with_suffix(f".{ext}"))], check=True)


def graph_figures(frame, audit, example, graph, snippet, origin, directory):
    directory.mkdir(parents=True, exist_ok=True)
    parts = frame.groupby("split").agg(samples=("label", "size"), repos=("repo_id", "nunique"),
                                       nodes=("num_nodes", "sum"), edges=("num_edges", "sum"))
    parts = parts.loc[list(PARTS)].rename(index=PARTS, columns={
        "samples": "Số mẫu", "repos": "Số kho", "nodes": "Số đỉnh", "edges": "Số cạnh"})
    parts["Tỷ lệ mẫu (%)"] = parts["Số mẫu"] / len(frame) * 100
    parts.to_csv(directory / "dac_diem_tung_tap.csv", index_label="Tập")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, col, label in zip(axes, ["num_nodes", "num_edges"], ["đỉnh", "cạnh"]):
        # Đường bậc thang dùng từng kích thước quan sát được (không chọn khoảng tùy ý).
        for key, name in PARTS.items():
            sizes = frame.loc[frame.split == key, col].value_counts().sort_index()
            ax.step(sizes.index, sizes.cumsum() / sizes.sum() * 100, where="post", label=name)
        ax.set(xlabel=f"Số {label} trên một đồ thị (thang lôgarit)", ylabel="Tỷ lệ đồ thị tích lũy (%)",
               xscale="log", ylim=(0, 102))
        ax.legend()
    save_chart(fig, directory, "kich_thuoc_do_thi")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), constrained_layout=True)
    for ax, key, names, title in zip(axes, ["node_kinds", "edges"], [KINDS, EDGES],
                                      ["(a) Loại đỉnh", "(b) Loại cạnh có hướng"]):
        counts = pd.Series(audit["graph"][key]).rename(index=names).sort_values()
        counts.rename("Số lượng").to_csv(directory / f"{key}.csv", index_label="Loại")
        counts.plot.barh(ax=ax, color="#377486")
        ax.set(xlabel="Số lượng", title=title)
        ax.ticklabel_format(style="plain", axis="x")
        ax.tick_params(axis="x", labelrotation=20)
    save_chart(fig, directory, "loai_dinh_canh")
    plt.close(fig)

    scopes = pd.crosstab(frame.scope, frame.label)
    scopes.to_csv(directory / "pham_vi_va_nhan.csv")
    lines = ['graph G {', 'rankdir=LR; bgcolor=white; nodesep=0.45; ranksep=1.1;',
             'node [shape=box, style="rounded,filled", fontname="sans-serif", fillcolor="#e9f1f3"];',
             'edge [fontname="sans-serif", fontsize=10];',
             'label="Số tham số theo phạm vi khai báo và kiểu dữ liệu"; labelloc=t;',
             '{rank=same; method; module;}', '{rank=same; ' + ';'.join(scopes.columns) + ';}']
    for scope, label, color in [("module", "Hàm cấp mô-đun", "#377486"), ("method", "Phương thức", "#805383")]:
        lines.append(f'{scope} [label="{label}"];')
        for kind, count in scopes.loc[scope].items():
            if count:
                lines.append(f'{scope} -- {kind} [label="{count:,}", color="{color}", fontcolor="{color}"];')
    render_dot("\n".join([*lines, "}"]), directory, "hai_phia_pham_vi_nhan")
    render_dot(to_dot(graph, example["function"]), directory, "do_thi_chuong_trinh")
    # Ưu tiên liên hệ với thân hàm khi chọn đỉnh, sau đó vẽ mọi cạnh gốc giữa chúng.
    semantic = {**graph, "edges": [e for e in graph["edges"] if e["type"] not in {"SYNTAX_CHILD", "DECLARES"}]}
    selected = neighborhood(semantic, 5)
    render_dot(to_dot(graph, example["function"], selected=selected), directory, "do_thi_con")
    (directory / "ma_da_che_kieu.py.txt").write_text(snippet, encoding="utf-8")
    nodes = pd.DataFrame(graph["nodes"])
    nodes[["loai", "cu_phap", "don_vi_tu_vung"]] = [node_labels(n) for n in graph["nodes"]]
    nodes.to_csv(directory / "dinh_vi_du.csv", index=False)
    pd.DataFrame(graph["edges"]).to_csv(directory / "canh_vi_du.csv", index=False)
    info = {k: audit[k] for k in ("corpus_sha256", "split_sha256")}
    info.update(source=origin, graphs=len(frame), example=example["sample_id"], example_split=example["split"])
    (directory / "nguon.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return parts
