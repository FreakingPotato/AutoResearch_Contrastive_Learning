"""Verify and render the completed 1800-step validation-only diagnostic."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha1
from io import StringIO
import json
from math import fsum, isclose, isfinite
from pathlib import Path

from panel_common import HERE, atomic_json, load_json, load_panel, sha
from plot_performance import plt
from plot_training_diagnostics import save_figure
import probe_sensitivity_1800 as run
from report import write_temporary
from report_probe_sensitivity import GRID, METRICS, PAIRS, unit_key


NAME = "probe-sensitivity-1800"
REPORT_SOURCE = Path(__file__).resolve()
MATCHED_FIELDS = (
    "task", "group", "split", "feature_sha256", "data_sha256", "split_sha256", "checkpoint_sha256",
    "reference_validation_mean", "reference_validation_std", "reference_validation_models",
    "n_train", "n_validation",
)


def close(actual, expected):
    return isclose(actual, expected, rel_tol=0, abs_tol=1e-12)


def parse_comparisons(text):
    return [
        {**row,
         **{key: float(row[key]) for key in ("fast_delta", "five_fold_delta", "delta_shift")},
         "direction_reversed": {"True": True, "False": False}[row["direction_reversed"]]}
        for row in csv.DictReader(StringIO(text, newline=""))
    ]


def averages(buckets):
    return {key: fsum(values) / len(values) for key, values in buckets.items()}


def aggregate(rows):
    """Independently calculate the published probe's dataset/source/split means."""
    z_by_dataset = defaultdict(list)
    raw_by_dataset = defaultdict(list)
    for row in rows:
        z_by_dataset[row["seed"], row["group"], row["dataset"]].append(row["z"])
        raw_by_dataset[row["dataset"]].append(row["score"])
    z_by_source = defaultdict(list)
    dataset_means = defaultdict(list)
    for (seed, group, dataset), score in averages(z_by_dataset).items():
        z_by_source[seed, group].append(score)
        dataset_means[dataset].append(score)
    z_by_seed = defaultdict(list)
    source_means = defaultdict(list)
    for (seed, group), score in averages(z_by_source).items():
        z_by_seed[str(seed)].append(score)
        source_means[group].append(score)
    by_seed = averages(z_by_seed)
    return {
        "validation_z": fsum(by_seed.values()) / len(by_seed),
        "validation_z_by_seed": by_seed,
        "validation_z_by_source": averages(source_means),
        "validation_z_by_dataset": averages(dataset_means),
        "raw_metric_by_dataset": averages(raw_by_dataset),
    }


def audit_comparisons(comparisons, expected, seeds, specs, arms, fast, cv):
    units = {("overall", "validation_z", "all")}
    units.update(("seed", "validation_z", str(seed)) for seed in seeds)
    units.update(("source", "validation_z", spec["group"]) for spec in specs.values())
    units.update(("dataset", "validation_z", name) for name in specs)
    units.update(("dataset", METRICS[spec["task"]], name) for name, spec in specs.items())
    units.update(("target_seed", METRICS[specs[name]["task"]], f"{name}/{target}/{seed}")
                 for name, target, seed in expected)
    keys = ("pair", "scope", "metric", "unit")
    run.require(len(comparisons) == 531
                and {tuple(row[k] for k in keys) for row in comparisons} == {(pair, *unit) for pair in PAIRS for unit in units},
                "Comparison coverage differs from the fixed panel.")
    for row in comparisons:
        left, right = row["pair"].split("-")
        scope, unit = row["scope"], row["unit"]
        for method, inputs, column in (("fast", fast, "fast_delta"), ("five_fold", cv, "five_fold_delta")):
            if scope == "target_seed":
                dataset, target, seed = unit.rsplit("/", 2)
                key = dataset, target, int(seed)
                a, b = inputs[left][key]["score"], inputs[right][key]["score"]
            else:
                a, b = (arms[arm][method] for arm in (left, right))
                if scope == "overall":
                    a, b = a["validation_z"], b["validation_z"]
                else:
                    field = f"validation_z_by_{scope}" if row["metric"] == "validation_z" else "raw_metric_by_dataset"
                    a, b = a[field][unit], b[field][unit]
            run.require(close(row[column], a - b),
                        f"Paired comparison differs for {row['pair']}/{scope}/{unit}.")
        run.require(row["delta_shift"] == row["five_fold_delta"] - row["fast_delta"]
                    and row["direction_reversed"] == (row["five_fold_delta"] * row["fast_delta"] < 0),
                    f"Shift or reversal differs for {row['pair']}/{scope}/{unit}.")


def audit_arm(arm, expected, lock, summary, frozen):
    weight = lock["weights"][arm]
    original = run.verified_file(frozen["arms"][arm]["scores"])
    direct_path = run.OUTPUT / f"{arm}-validation-144.json"
    direct = load_json(direct_path)
    scores = summary["arms"][arm]
    run.require(
        sha(original) == weight["score_sha256"] and direct["identity"] == weight
        and all(direct[field] == value for field, value in scores.items()),
        f"Unexpected weights or score receipt for {arm}.",
    )
    original_rows = load_json(original)["results"]
    fast = {unit_key(row): row for row in original_rows}
    cv = {unit_key(row): row for row in direct["results"]}
    run.require(
        len(original_rows) == len(direct["results"]) == len(expected) == 144
        and fast.keys() == cv.keys() == expected,
        f"Incomplete validation coverage for {arm}.",
    )
    histograms = {task: Counter() for task in ("classification", "multilabel")}
    counts = Counter()
    label_seconds = 0.0
    for key, row in cv.items():
        before = fast[key]
        run.require(
            row["cut"] == before["cut"] == "validation" and before["phase"] == "exploration"
            and all(row[field] == before[field] for field in MATCHED_FIELDS)
            and row["checkpoint_sha256"] == weight["checkpoint_sha256"],
            f"Validation evidence changed for {arm}/{key}.",
        )
        if row["task"] == "regression":
            run.require(row == before, f"Reused regression changed for {arm}/{key}.")
            counts["regression"] += 1
            continue

        z = (row["score"] - before["reference_validation_mean"]) / before["reference_validation_std"]
        run.require(
            row["arm"] == arm and row["source_fast_score_sha256"] == weight["score_sha256"]
            and all(row[field] == lock[field] for field in (
                "protocol_sha256", "panel_sha256", "sensitivity_source_sha256", "sklearn",
            ))
            and 0 <= row["score"] <= 1 and close(row["z"], z)
            and isfinite(row["training_centered_rms"]) and row["training_centered_rms"] >= 0
            and isfinite(row["seconds"]) and row["seconds"] > 0 and row["labels"],
            f"Invalid fit receipt for {arm}/{key}.",
        )
        counts["refit"] += 1
        flags = 0
        for index, label in enumerate(row["labels"]):
            c = format(label["selected_c"], ".0e")
            run.require(
                label["label_index"] == index and c in GRID
                and isclose(label["selected_c"], float(c), rel_tol=1e-12, abs_tol=0)
                and type(label["iter_limit_reached"]) is bool
                and isfinite(label["fit_seconds"]) and label["fit_seconds"] > 0,
                f"Invalid selected C or label receipt for {arm}/{key}.",
            )
            histograms[row["task"]][c] += 1
            flags += label["iter_limit_reached"]
            label_seconds += label["fit_seconds"]
        run.require(flags == row["iteration_limit_count"], f"Iteration-limit count differs for {arm}/{key}.")
        counts["limits"] += flags

    run.require(
        counts["refit"] == scores["refitted_units"] == 132
        and counts["regression"] == scores["reused_regression_units"] == 12
        and counts["limits"] == scores["iteration_limit_count"]
        and sum(histograms["classification"].values()) == 126
        and sum(histograms["multilabel"].values()) == 30,
        f"Unexpected aggregate or label counts for {arm}.",
    )
    for method, inputs in (("fast", fast), ("five_fold", cv)):
        calculated = aggregate(inputs.values())
        for field, values in calculated.items():
            expected_values = scores[method][field]
            if isinstance(values, dict):
                run.require(values.keys() == expected_values.keys()
                            and all(close(value, expected_values[key]) for key, value in values.items()),
                            f"{arm} {method} aggregation differs for {field}.")
            else:
                run.require(close(values, expected_values), f"{arm} {method} aggregate differs.")

    return fast, cv, {
        "selected_c_counts": {task: {c: counts[c] for c in GRID} for task, counts in histograms.items()},
        "sum_label_fit_wall_seconds_across_parallel_tasks": label_seconds,
        "model_validation_receipt_sha256": sha(direct_path),
    }


def checks():
    frozen = run.locked_inputs()
    panel = load_panel()
    expected = {(dataset, target, seed) for dataset, spec in panel["datasets"].items()
                for target in spec["targets"] for seed in run.SEEDS}
    status = load_json(run.OUTPUT / "status.json")
    summary = load_json(run.OUTPUT / "summary.json")
    lock = load_json(run.OUTPUT / "input-lock.json")
    receipt_path = run.OUTPUT / "completion.json"
    receipt = load_json(receipt_path)
    run.require(
        status["status"] == "complete" and status["input_links_released"] is True
        and status["completed_refits"] == {arm: 132 for arm in run.RUNS}
        and not (run.OUTPUT / "inputs").exists() and sha(receipt_path) == status["completion_sha256"]
        and receipt["complete"] is True and receipt["refitted_units"] == 396
        and receipt["reused_regression_units"] == 36 and receipt["label_level_cv_fits"] == 468
        and run.result_hashes() == receipt["result_sha256"]
        and summary["analysis"] == "post_hoc_validation_only"
        and summary["cut"] == "validation" and summary["checkpoint_step"] == 1800
        and summary["training_seed"] == 0 and summary["split_seeds"] == run.SEEDS
        and summary["sensitivity_source_sha256"] == sha(run.SOURCE)
        and summary["reused_900_source_sha256"] == sha(HERE / "probe_sensitivity.py")
        and summary["protocol_sha256"] == run.PROTOCOL_SHA256
        and summary["evidence_manifest_sha256"] == run.EVIDENCE_SHA256
        and summary["panel_sha256"] == run.PANEL_SHA256
        and isfinite(summary["fitting_wall_seconds_this_attempt"])
        and summary["fitting_wall_seconds_this_attempt"] > 0,
        "The completed diagnostic, source locks, or temporary-link cleanup does not verify.",
    )
    fast, cv, fit_details = {}, {}, {}
    for arm in run.RUNS:
        fast[arm], cv[arm], fit_details[arm] = audit_arm(arm, expected, lock, summary, frozen)

    csv_path = run.OUTPUT / "comparisons.csv"
    csv_text = csv_path.read_bytes().decode("utf-8")
    comparisons = parse_comparisons(csv_text)
    expected_summary = [row for row in comparisons if row["scope"] != "target_seed"]
    run.require(len(expected_summary) == 99 and expected_summary == summary["comparisons"],
                "The comparison summary differs from the export.")
    audit_comparisons(comparisons, expected, run.SEEDS, panel["datasets"], summary["arms"], fast, cv)

    utr5 = load_json(run.OUTPUT / "utr5-contribution.json")
    overall, = (row for row in comparisons if row["pair"] == "B-B0" and row["scope"] == "overall")
    source, = (row for row in comparisons if row["pair"] == "B-B0" and row["scope"] == "source"
               and row["unit"] == "utr-vep")
    run.require(utr5["pair"] == "B-B0" and utr5["source"] == "utr-vep" and utr5["source_count"] == 9,
                "Unexpected UTR5 contribution identity.")
    for method, field in (("fast", "fast_delta"), ("five_fold", "five_fold_delta")):
        expected_contribution = source[field] / 9
        item = utr5[method]
        expected_share = expected_contribution / overall[field] if overall[field] else None
        run.require(close(item["source_delta_z"], source[field]) and close(item["contribution_z"], expected_contribution)
                    and close(item["overall_delta_z"], overall[field])
                    and item["share_of_overall_delta"] == expected_share,
                    f"UTR5 contribution differs for {method}.")

    report = {
        **summary,
        "fit_details": fit_details,
        "utr5_contribution": utr5,
        "refitted_units": 396,
        "reused_regression_units": 36,
        "label_level_cv_fits": 468,
        "comparison_count": len(comparisons),
        "input_lock_sha256": sha(run.OUTPUT / "input-lock.json"),
        "summary_source_sha256": sha(run.OUTPUT / "summary.json"),
        "completion_sha256": sha(receipt_path),
        "comparisons_csv_sha256": sha(csv_path),
        "report_source_sha256": sha(REPORT_SOURCE),
        "temporary_links": {
            "removed": True,
            "feature_matrices": 30,
            "feature_metadata_files": 30,
            "matrix_logical_bytes": frozen["feature_matrix_bytes"],
        },
    }
    run.require("/home/" not in json.dumps(report) and "/home/" not in csv_text,
                "Public report contains a local home-directory path.")
    return report, csv_text, comparisons


def pair_table(comparisons, scope, units, metric):
    label = {"seed": "划分种子", "source": "来源组", "dataset": "数据集指标"}[scope]
    lines = [
        f"| {label} | B − B0 | A − B0 | B − A |",
        "|---|---:|---:|---:|",
    ]
    indexed = {(row["unit"], row["metric"], row["pair"]): row for row in comparisons if row["scope"] == scope}
    for unit, label in units:
        cells = []
        metric_value = metric[unit] if isinstance(metric, dict) else metric
        for pair in PAIRS:
            row = indexed[unit, metric_value, pair]
            cell = f"{row['fast_delta']:+.4f} → {row['five_fold_delta']:+.4f}"
            cells.append(f"**{cell}**" if row["direction_reversed"] else cell)
        lines.append(f"| {label} | {' | '.join(cells)} |")
    return lines


def note(summary, comparisons):
    arms = summary["arms"]
    overall = {row["pair"]: row for row in comparisons if row["scope"] == "overall"}
    utr5 = summary["utr5_contribution"]
    lines = [
        "# 1,800 步探针敏感性诊断",
        "",
        "这项诊断在看到 1,800 步快速探针结果后提出。范围限于训练种子 0 及探索划分 2541、2547、413。"
        "两种探针使用同一批冻结特征。训练集内五折通过负对数损失选择分类 C，验证分区用于评分。"
        "测试集及七个留出划分均未参与拟合、评分或决策。2,700 步双种子主排名沿用既定规则。",
        "",
        "| 训练臂 | 固定 C=1 验证 z | 五折选择 C 验证 z |",
        "|---|---:|---:|",
    ]
    for arm in run.RUNS:
        scores = arms[arm]
        lines.append(f"| {arm} | {scores['fast']['validation_z']:+.6f} | {scores['five_fold']['validation_z']:+.6f} |")
    lines.extend(["", "| 配对验证 z 差 | 固定 C=1 | 五折选择 C | 差值变化 |", "|---|---:|---:|---:|"])
    for pair in PAIRS:
        row = overall[pair]
        lines.append(f"| {pair.replace('-', ' − ')} | {row['fast_delta']:+.6f} | "
                     f"{row['five_fold_delta']:+.6f} | {row['delta_shift']:+.6f} |")
    lines.extend([
        "",
        "下表每格为固定 C=1 → 五折选择 C，加粗表示严格方向反转。划分和来源使用标准化验证 z 差，"
        "数据集表直接使用各任务的原始 AP、micro AP 或 Pearson r 差。",
        "",
    ])
    seed_units = [(str(seed), str(seed)) for seed in run.SEEDS]
    lines.extend(pair_table(comparisons, "seed", seed_units, "validation_z"))
    lines.append("")
    sources = [(source, source) for source in arms["B0"]["fast"]["validation_z_by_source"]]
    lines.extend(pair_table(comparisons, "source", sources, "validation_z"))
    lines.append("")
    task_metrics = {name: METRICS[spec["task"]] for name, spec in load_panel()["datasets"].items()}
    display_metrics = {"auprc": "AP", "micro_auprc": "micro AP", "pearson_r": "Pearson r"}
    datasets = [(name, f"{name} · {display_metrics[metric]}") for name, metric in task_metrics.items()]
    lines.extend(pair_table(comparisons, "dataset", datasets, task_metrics))
    lines.extend(["", "## UTR5 对 B − B0 的贡献", "",
                  "| 分类探针 | 来源 z 差 | 在总差中的贡献（来源差 ÷ 9） | 占配对总差 |",
                  "|---|---:|---:|---:|"])
    for method, display in (("fast", "固定 C=1"), ("five_fold", "五折选择 C")):
        item = utr5[method]
        share = item["share_of_overall_delta"]
        share_text = "总差为零" if share is None else f"{share:.1%}"
        lines.append(f"| {display} | {item['source_delta_z']:+.6f} | {item['contribution_z']:+.6f} | {share_text} |")
    headers = " | ".join(f"{float(c):g}" for c in GRID)
    lines.extend(["", "## 训练内选中的 C", "", f"| 训练臂与任务 | {headers} | 迭代触限（每臂） |",
                  "|---|" + "---:|" * (len(GRID) + 1)])
    for arm in run.RUNS:
        hist = summary["fit_details"][arm]["selected_c_counts"]
        for task, display in (("classification", "分类（126 标签拟合）"), ("multilabel", "多标签（30 标签拟合）")):
            counts = " | ".join(str(hist[task][c]) for c in GRID)
            cap = str(arms[arm]["iteration_limit_count"]) if task == "classification" else "见上一行"
            lines.append(f"| {arm} {display} | {counts} | {cap} |")
    seconds = summary["fitting_wall_seconds_this_attempt"]
    minutes, seconds = divmod(seconds, 60)
    lines.extend([
        "",
        f"396 项分类及多标签指标重拟合，合计 468 次逐标签交叉验证。36 项 RidgeCV 回归原样复用。"
        f"8 个 CPU worker 的实测墙钟为 {int(minutes)} 分 {seconds:.1f} 秒，包含本次进程的输入核验。"
        "完成校验后释放 30 个矩阵及 30 个元数据的临时硬链接，矩阵逻辑大小共 560,969,472 字节。"
        "来源文件、结果及核验收据均保留。",
        "",
        f"[公开摘要]({NAME}-summary.json) · [531 行配对明细]({NAME}-comparisons-531.csv) · "
        f"[比较图]({NAME}-comparison.svg) · [发布校验清单]({NAME}-manifest.json)",
    ])
    return "\n".join(lines) + "\n"


def figure(comparisons, output):
    overall = {row["pair"]: row for row in comparisons if row["scope"] == "overall"}
    sources = {row["unit"]: row for row in comparisons if row["pair"] == "B-B0" and row["scope"] == "source"}
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.4), width_ratios=(1, 1.35))
    fig.suptitle("Orthrus probe sensitivity at 1,800 steps", x=.10, y=.97, ha="left", fontsize=17, weight="bold")
    fig.text(.10, .88, "Training seed 0 · three exploration splits · validation only", fontsize=10, color="#465a70")
    labels = [[pair.replace("-", " − ") for pair in PAIRS], list(sources)]
    panels = [[overall[pair] for pair in PAIRS], list(sources.values())]
    for ax, rows, names, title in zip(axes, panels, labels, ("Overall pairs", "B − B0 by source"), strict=True):
        for index, row in enumerate(rows):
            fast, fold = row["fast_delta"], row["five_fold_delta"]
            ax.hlines(index, *sorted((fast, fold)), color="#b4c2d1", linewidth=2, zorder=2)
            ax.scatter(fast, index, color="#304561", s=52, label="Fixed C = 1" if index == 0 else None, zorder=3)
            ax.scatter(fold, index, color="#08786e", marker="s", s=45,
                       label="Five-fold C selection" if index == 0 else None, zorder=4)
        ax.axvline(0, linewidth=1, ls="--", color="#78899a")
        ax.grid(axis="x", color="#e0e7ee", linewidth=.8)
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - .55, -.45)
        ax.set_title(title, loc="left", fontsize=11)
        ax.margins(x=.12)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Paired validation z-score difference")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.50, .02), frameon=False, ncol=2)
    fig.subplots_adjust(left=.10, right=.96, top=.78, bottom=.18, wspace=.48)
    with plt.rc_context({"svg.hashsalt": NAME}):
        save_figure(fig, output, f"{NAME}-comparison")


def integrity(path):
    data = path.read_bytes()
    git_object = f"blob {len(data)}\0".encode("ascii") + data
    return {"sha256": sha(path), "git_blob_sha1": sha1(git_object).hexdigest(), "bytes": len(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "report")
    args = parser.parse_args()
    summary, csv_text, comparisons = checks()
    args.output.mkdir(parents=True, exist_ok=True)
    figure(comparisons, args.output)
    csv_path = args.output / f"{NAME}-comparisons-531.csv"
    summary_path = args.output / f"{NAME}-summary.json"
    note_path = args.output / f"{NAME}-note.md"
    write_temporary(csv_path, lambda handle: handle.write(csv_text))
    run.require(sha(csv_path) == summary["comparisons_csv_sha256"], "Copied comparison CSV bytes changed.")
    atomic_json(summary_path, summary)
    write_temporary(note_path, lambda handle: handle.write(note(summary, comparisons)))
    public = [csv_path, summary_path, note_path, *(args.output / f"{NAME}-comparison.{ext}" for ext in ("svg", "png"))]
    inputs = [REPORT_SOURCE, run.SOURCE, run.PROTOCOL, run.EVIDENCE]
    manifest = {"files": {path.name: integrity(path) for path in public},
                "sources": {str(path.relative_to(run.PRETRAINING)): integrity(path) for path in inputs}}
    atomic_json(args.output / f"{NAME}-manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
