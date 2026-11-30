"""
CH-SIMS 数据集熟悉脚本（只读，不训练）。

用法：
    python explore_chsims.py --root /path/to/CH-SIMS
目录约定（与 Google Drive 上的 CH-SIMS 文件夹一致）：
    CH-SIMS/
      label.csv
      Processed/unaligned_39.pkl
      Raw/<video_id>/<clip_id>.mp4      (可选，解压 Raw.zip 后得到)

输出：在 --out 目录（默认 ./chsims_report）下生成 summary.md 和若干 png 图。
依赖：pandas numpy matplotlib tabulate（不需要 torch）。
"""
import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_SHA256 = "c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f"  # MMSA README
FIVE = [(-1.01, -0.7, "NEG"), (-0.7, -0.1, "WNEG"), (-0.1, 0.1, "NEU"), (0.1, 0.7, "WPOS"), (0.7, 1.01, "POS")]


def five_class(x: float) -> str:
    for lo, hi, name in FIVE:
        if lo <= x < hi:
            return name
    return "NA"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_report(df: pd.DataFrame, out: Path, lines: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines.append("## label.csv\n")
    lines.append(f"- 行数：{len(df)}；列：{list(df.columns)}")
    lines.append(f"- 视频数：{df['video_id'].nunique()}；每个视频平均片段数：{len(df) / df['video_id'].nunique():.1f}")
    lens = df["text"].astype(str).str.len()
    lines.append(f"- 文本长度（字符）：均值 {lens.mean():.1f}，中位数 {lens.median():.0f}，最大 {lens.max()}，"
                 f"超过 37 字（BERT 39 token 截断风险）的比例 {(lens > 37).mean():.1%}")

    df = df.copy()
    df["cls5"] = df["label"].apply(five_class)
    tab = pd.crosstab(df["mode"], df["cls5"]).reindex(columns=[c for _, _, c in FIVE], fill_value=0)
    tab["total"] = tab.sum(axis=1)
    lines.append("\n### 切分 × 五分类计数（应与论文 Table 3 对照）\n")
    lines.append(tab.to_markdown())
    lines.append("\n### annotation 列取值\n")
    lines.append(df["annotation"].value_counts().to_markdown())

    # 单模态与多模态标签的一致性
    lines.append("\n### 单模态标签 vs 多模态标签\n")
    rows = []
    for m in ["T", "A", "V"]:
        col = f"label_{m}"
        same_sign = (np.sign(df[col]) == np.sign(df["label"])).mean()
        rows.append({"模态": m, "均方差 D(m,M)": ((df[col] - df["label"]) ** 2).mean(),
                     "极性一致率": same_sign, "Pearson r": df[col].corr(df["label"])})
    lines.append(pd.DataFrame(rows).round(3).to_markdown(index=False))
    pair = {f"{a}-{b}": ((df[f"label_{a}"] - df[f"label_{b}"]) ** 2).mean() for a, b in [("T", "A"), ("T", "V"), ("A", "V")]}
    lines.append("\n单模态两两均方差：" + "，".join(f"{k} {v:.3f}" for k, v in pair.items()))
    conflict = ((np.sign(df["label_T"]) * np.sign(df["label_V"])) < 0).mean()
    lines.append(f"\n文本与视觉极性相反（一正一负）的样本比例：{conflict:.1%}（这些样本最需要跨模态信息）")

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.2), sharey=True)
    bins = np.arange(-1.1, 1.2, 0.2)
    for ax, col in zip(axes, ["label", "label_T", "label_A", "label_V"]):
        ax.hist(df[col], bins=bins, color="#ff4f00" if col == "label" else "#555")
        ax.set_title(col)
    fig.tight_layout()
    fig.savefig(out / "label_hist.png", dpi=150)
    plt.close(fig)
    lines.append("\n![](label_hist.png)")


def pkl_report(pkl: Path, out: Path, lines: list, check_hash: bool) -> None:
    lines.append("\n## Processed/unaligned_39.pkl\n")
    if check_hash:
        digest = sha256(pkl)
        ok = digest == EXPECTED_SHA256
        lines.append(f"- SHA-256：`{digest}` → {'与 MMSA README 一致' if ok else '**不一致，先别加载！**'}")
        if not ok:
            return
    # pickle 加载会执行文件里的代码：只加载校验通过的官方文件
    with open(pkl, "rb") as f:
        data = pickle.load(f)
    for split in ["train", "valid", "test"]:
        d = data[split]
        lines.append(f"\n### {split}\n")
        for k, v in d.items():
            arr = np.asarray(v) if not isinstance(v, np.ndarray) else v
            info = f"shape={arr.shape}, dtype={arr.dtype}"
            if arr.dtype.kind == "f" and arr.size:
                finite = np.isfinite(arr)
                info += f", 非有限值比例={1 - finite.mean():.4f}"
            lines.append(f"- `{k}`: {info}")
        for k in ["audio_lengths", "vision_lengths"]:
            if k in d:
                L = np.asarray(d[k])
                lines.append(f"- {k}: 均值 {L.mean():.1f}，最小 {L.min()}，最大 {L.max()}，"
                             f"达到上限（被截断）的比例 {(L >= L.max()).mean():.1%}")


def raw_report(raw: Path, df: pd.DataFrame, lines: list) -> None:
    lines.append("\n## Raw 视频\n")
    files = list(raw.glob("*/*.mp4"))
    lines.append(f"- mp4 文件数：{len(files)}（label.csv 行数 {len(df)}）")
    have = {f"{p.parent.name}/{p.name}" for p in files}
    # clip_id 可能是 "1" 也可能是 "0001"，两种都试
    exp_raw = {f"{v}/{c}.mp4" for v, c in zip(df["video_id"], df["clip_id"])}
    exp_pad = {f"{v}/{int(c):04d}.mp4" for v, c in zip(df["video_id"], df["clip_id"])}
    expect = max([exp_raw, exp_pad], key=lambda e: len(e & have))
    if have and not (expect & have):
        lines.append("- 文件名既不是 `<video_id>/<clip_id>.mp4` 也不是补零格式，请手动检查命名")
    else:
        lines.append(f"- label.csv 中有、磁盘上没有的片段：{len(expect - have)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", default=Path("chsims_report"), type=Path)
    ap.add_argument("--skip-hash", action="store_true", help="跳过 pkl 的 SHA-256 校验（不建议）")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    lines = ["# CH-SIMS 数据自检报告\n"]
    cols = ["video_id", "clip_id", "text", "label", "label_T", "label_A", "label_V", "annotation", "mode"]
    first = (args.root / "label.csv").open(encoding="utf-8").readline()
    has_header = first.startswith("video_id")  # Drive 上 2022 版的 label.csv 没有表头
    df = pd.read_csv(args.root / "label.csv", header=0 if has_header else None,
                     names=None if has_header else cols, dtype={0: str, 1: str} if not has_header else
                     {"video_id": str, "clip_id": str, "text": str})
    df.columns = cols
    if not has_header:
        lines.append("> 注意：label.csv 没有表头行，已按 MMSA-FET 的列顺序补上列名。\n")
    label_report(df, args.out, lines)

    pkl = args.root / "Processed" / "unaligned_39.pkl"
    if pkl.exists():
        pkl_report(pkl, args.out, lines, check_hash=not args.skip_hash)
    else:
        lines.append("\n（未找到 Processed/unaligned_39.pkl，跳过特征检查）")

    raw = args.root / "Raw"
    if raw.exists():
        raw_report(raw, df, lines)

    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"完成：{args.out / 'summary.md'}")


if __name__ == "__main__":
    main()
