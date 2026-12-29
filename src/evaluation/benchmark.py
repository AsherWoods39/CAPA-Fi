"""
CAPA-Fi: Evaluation & Benchmarking Module 

Executes target evaluation under partial category shift protocols:
    - closed_set:  Source and Target have identical classes {1..6}
    - partial_75:   Target has 75% overlap {1, 2, 3, 4} (Classes 5, 6 absent)
    - partial_50:   Target has 50% overlap {1, 2, 3} (Classes 4, 5, 6 absent)

Generates:
    - Confusion matrices across activity classes
    - 2D t-SNE latent feature representations
    - Adaptation loss curves
    - Automated LaTeX comparison tables for publication
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
import yaml

from src.dataset import (
    MultiUserCSIDatasetWithPreprocessing,
    ACTIVITY_TO_CLASS,
    CLASS_TO_ACTIVITY,
    _extract_session_id,
    _has_npy_files,
    build_wimans_target_df,
    split_by_session,
)
from src.dataset_external import ExternalCSIDataset
from src.evaluation.metrics import evaluate_predictions, match_slots_hungarian
from src.models.har_model import HARModel

logger = logging.getLogger("CAPA-Fi.Evaluation")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

CLASS_NAMES = [
    "No-Person",
    "Walk",
    "Sit",
    "Stand",
    "Fall",
    "Wave",
    "Pick-up",
]

def plot_confusion_matrix(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    save_path: str = "results/confusion_matrix.png",
    title: str = "CAPA-Fi Confusion Matrix",
    num_classes: int = 7,
    class_names: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Plots and exports normalized confusion matrix across multi-slot predictions.
    Flattens 3D probabilities/logits [B, M, K+1] or 2D class predictions [B, M]
    into 1D arrays matching scikit-learn requirements.
    """
    if class_names is None:
        class_names = [
            "No-Person",
            "Walk",
            "Sit",
            "Stand",
            "Fall",
            "Wave",
            "Pick-up",
        ]

    # Convert PyTorch tensors to NumPy arrays
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    # Convert 3D probabilities/logits [B, M, K+1] -> 2D discrete class labels [B, M]
    if y_pred.ndim == 3:
        y_pred = np.argmax(y_pred, axis=-1)

    if y_true.ndim == 3:
        # If y_true is passed as probabilities/logits, apply argmax over classes
        if y_true.shape[-1] == num_classes or y_true.shape[-1] > 1:
            y_true = np.argmax(y_true, axis=-1)
        else:
            y_true = y_true.squeeze(-1)

    # Flatten 2D [B, M] multi-slot predictions into 1D [B * M] vectors for scikit-learn
    y_true_flat = y_true.reshape(-1)
    y_pred_flat = y_pred.reshape(-1)

    # Compute normalized confusion matrix
    cm = confusion_matrix(
        y_true_flat,
        y_pred_flat,
        labels=list(range(num_classes)),
        normalize="true"
    )

    # Plot figure using Seaborn
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Category", fontsize=12)
    ax.set_ylabel("Ground Truth Category", fontsize=12)
    plt.tight_layout()

    # Save figure artifact
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return fig

def plot_tsne_embeddings(
    latents: np.ndarray,
    labels: np.ndarray,
    save_path: str = "results/tsne_embeddings.png",
    class_names: Optional[List[str]] = None,
    title: str = "t-SNE Latent Feature Representations (Target Domain)",
) -> None:
    """
    Computes and plots 2D t-SNE projections of backbone feature embeddings z [B, 256].
    """
    if class_names is None:
        class_names = CLASS_NAMES

    n_samples = len(latents)
    if n_samples < 5:
        logger.warning("Too few samples for t-SNE; skipping.")
        return

    perplexity = min(30, max(2, n_samples // 4))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    embeddings_2d = tsne.fit_transform(latents)

    plt.figure(figsize=(9, 7))
    unique_labels = np.unique(labels)
    cmap = matplotlib.colormaps["tab10"]

    for idx, lbl in enumerate(unique_labels):
        mask = labels == lbl
        name = class_names[lbl] if lbl < len(class_names) else f"Class {lbl}"
        plt.scatter(
            embeddings_2d[mask, 0],
            embeddings_2d[mask, 1],
            label=name,
            alpha=0.7,
            s=25,
        )

    plt.title(title, fontsize=12, fontweight="bold")
    plt.xlabel("t-SNE Dimension 1", fontsize=10)
    plt.ylabel("t-SNE Dimension 2", fontsize=10)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title="Activities")
    plt.tight_layout()

    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_file), dpi=300)
    plt.close()
    logger.info(f"t-SNE visualization saved to {out_file}")


def plot_loss_curves(
    history_json_path: str = "results/adaptation_history.json",
    save_path: str = "results/adaptation_loss_curves.png",
) -> None:
    """
    Plots convergence of Entropy, Diversity, and Total Loss over adaptation epochs.
    """
    if not os.path.isfile(history_json_path):
        logger.warning(f"History file {history_json_path} not found; skipping loss curve plot.")
        return

    with open(history_json_path, "r") as f:
        history = json.load(f)

    epochs = range(1, len(history.get("loss_total", [])) + 1)
    if len(epochs) == 0:
        return

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(epochs, history.get("loss_total", []), "b-", label="Total Loss", linewidth=2)
    ax1.plot(epochs, history.get("loss_entropy", []), "g--", label="Entropy Loss (L_ent)")
    ax1.plot(epochs, history.get("loss_diversity", []), "r-.", label="Diversity Loss (L_div)")
    ax1.set_xlabel("Adaptation Epoch", fontsize=10)
    ax1.set_ylabel("Adaptation Objective Losses", fontsize=10)
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    if "mean_confidence" in history:
        ax2 = ax1.twinx()
        ax2.plot(epochs, history.get("mean_confidence", []), "m:", label="Mean Confidence (w_i)", linewidth=1.5)
        ax2.set_ylabel("Confidence Weight w_i", fontsize=10, color="m")
        ax2.tick_params(axis="y", labelcolor="m")

    plt.title("CAPA-Fi Source-Free Target Convergence Telemetry", fontsize=12, fontweight="bold")
    plt.tight_layout()

    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_file), dpi=300)
    plt.close()
    logger.info(f"Loss curves saved to {out_file}")


def compute_absent_class_mass(
    logits: torch.Tensor,
    valid_classes: List[int],
    num_classes: int = 7,
) -> float:
    """
    Computes percentage of probability mass assigned to classes absent in the target domain.
    For closed-set (all classes 1..6 present), returns 0.0.
    For partial shift, absent_classes = set(range(1, num_classes)) - set(valid_classes).
    """
    active_classes = set(range(1, num_classes))
    absent_classes = active_classes - set(valid_classes)
    if not absent_classes:
        return 0.0

    probs = torch.softmax(logits, dim=-1)
    absent_indices = torch.tensor(sorted(list(absent_classes)), dtype=torch.long, device=logits.device)
    absent_mass = probs.index_select(-1, absent_indices).sum(dim=-1)
    return float(absent_mass.mean().item() * 100.0)


def _empty_metrics() -> Dict[str, Optional[float]]:
    """Return an unpopulated metrics record (all None -> '--')."""
    return {
        "slot_wise_accuracy": None,
        "active_slot_accuracy": None,
        "occupancy_mae": None,
        "macro_f1": None,
        "macro_f1_active": None,
    }


def _format_cell(val: Optional[Union[float, str]], fmt: str = ".1f", is_percent: bool = False) -> str:
    """Format a metric value as string, preserving 'N/A' or returning '--' when missing."""
    if val is None or str(val).strip().lower() in ["none", "null"]:
        return "--"
    sval = str(val).strip()
    if sval.upper() == "N/A":
        return "N/A"
    if sval in ["--", "---", "-"]:
        return "--"
    try:
        fval = float(val)
        if is_percent:
            fval = fval * 100.0 if fval <= 1.0 else fval
        return f"{fval:{fmt}}"
    except (ValueError, TypeError):
        return sval


def _format_metric_triple(metrics: Optional[Dict[str, Any]]) -> Tuple[str, str, str]:
    """Extract formatted (Slot Acc %, Occupancy MAE, Macro-F1 %) cells from a metrics dict."""
    m = metrics or {}
    return (
        _format_cell(m.get("slot_wise_accuracy"), fmt=".1f", is_percent=True),
        _format_cell(m.get("occupancy_mae"), fmt=".2f", is_percent=False),
        _format_cell(m.get("macro_f1"), fmt=".1f", is_percent=True),
    )


def _render_terminal_table(
    title: str,
    group_col_header: str,
    rows: Sequence[Tuple[str, str, Optional[Dict[str, Any]]]],
    footnote: Optional[str] = None,
) -> str:
    """Render a standardized 5-column benchmark table for terminal display."""
    headers = [
        group_col_header,
        "Method",
        "Slot Acc. (%) ↑",
        "Occupancy MAE ↓",
        "Macro-F1 (%) ↑",
    ]
    formatted_rows: List[List[str]] = []
    for group_label, method_label, metrics in rows:
        acc_str, mae_str, f1_str = _format_metric_triple(metrics)
        formatted_rows.append([group_label, method_label, acc_str, mae_str, f1_str])

    col_widths = [len(h) for h in headers]
    for row in formatted_rows:
        for j, val in enumerate(row):
            col_widths[j] = max(col_widths[j], len(val))

    sep = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    header_line = "| " + " | ".join(headers[i].ljust(col_widths[i]) for i in range(len(headers))) + " |"
    table_width = len(sep)
    border = "=" * table_width

    lines = [
        "",
        border,
        f"  {title}  ".center(table_width),
        border,
        sep,
        header_line,
        sep,
    ]
    for idx, row in enumerate(formatted_rows):
        lines.append("| " + " | ".join(row[i].ljust(col_widths[i]) for i in range(len(row))) + " |")
        if (idx + 1) % 2 == 0:
            lines.append(sep)
    lines.append(border)
    if footnote:
        lines.append(f"Note: {footnote}")
    lines.append("")
    return "\n".join(lines)


def _render_latex_table(
    caption: str,
    label: str,
    group_col_header: str,
    rows: Sequence[Tuple[str, str, Optional[Dict[str, Any]]]],
    save_path: str,
    footnote: Optional[str] = None,
) -> str:
    """Generate and save a standardized 5-column LaTeX table."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{|l|l|c|c|c|}",
        r"\hline",
        (
            f"\\textbf{{{group_col_header}}} & \\textbf{{Method}} & "
            r"\textbf{Slot Acc. (\%)} $\uparrow$ & \textbf{Occupancy MAE} $\downarrow$ & "
            r"\textbf{Macro-F1 (\%)} $\uparrow$ \\"
        ),
        r"\hline",
    ]

    for idx in range(0, len(rows), 2):
        pair = rows[idx : idx + 2]
        group_name = pair[0][0]
        for sub_idx, (_, method_name, metrics) in enumerate(pair):
            acc_str, mae_str, f1_str = _format_metric_triple(metrics)
            if sub_idx == 0 and len(pair) == 2:
                lines.append(
                    f"\\multirow{{2}}{{*}}{{\\textbf{{{group_name}}}}} & {method_name} & "
                    f"{acc_str} & {mae_str} & {f1_str} \\\\"
                )
            else:
                prefix = f"\\textbf{{{group_name}}}" if sub_idx == 0 else ""
                lines.append(f"{prefix} & {method_name} & {acc_str} & {mae_str} & {f1_str} \\\\")
        lines.append(r"\hline")

    lines.append(r"\end{tabular}")
    if footnote:
        lines.append(r"\vspace{2pt}")
        lines.append(f"\\par\\footnotesize{{{footnote}}}")
    lines.append(r"\end{table}")

    content = "\n".join(lines)
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info(f"LaTeX table exported to {out_file}")
    return content


_PROTOCOL_ROWS = [
    ("closed_set", "Closed-set"),
    ("partial_75", "Partial-75"),
    ("partial_50", "Partial-50"),
]


def _build_table_1_rows(
    table_1_data: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
) -> List[Tuple[str, str, Optional[Dict[str, Any]]]]:
    rows: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []
    for proto_key, proto_label in _PROTOCOL_ROWS:
        proto_entry = table_1_data.get(proto_key, {})
        rows.append((proto_label, "Source-only", proto_entry.get("Source-only")))
        rows.append((proto_label, "CAPA-Fi", proto_entry.get("CAPA-Fi")))
    return rows


def _build_table_2_rows(
    table_2_data: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
) -> List[Tuple[str, str, Optional[Dict[str, Any]]]]:
    rows: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []
    for proto_key, proto_label in _PROTOCOL_ROWS:
        proto_entry = table_2_data.get(proto_key, {})
        rows.append((proto_label, "MU-SHOT-Fi (Baseline)", proto_entry.get("MU-SHOT-Fi (Baseline)")))
        rows.append((proto_label, "CAPA-Fi", proto_entry.get("CAPA-Fi")))
    return rows


def _build_table_3_rows(
    table_3_data: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
) -> List[Tuple[str, str, Optional[Dict[str, Any]]]]:
    rows: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []
    for ds_label in ("WiMANS (Target)", "EHUNAM", "CSI-BFI-HAR"):
        ds_entry = table_3_data.get(ds_label, {})
        rows.append((ds_label, "Source-only", ds_entry.get("Source-only")))
        rows.append((ds_label, "CAPA-Fi", ds_entry.get("CAPA-Fi")))
    return rows


TABLE_2_MUSHOTFI_FOOTNOTE = (
    "Closed-set MU-SHOT-Fi (Baseline) values are to be filled directly from Radwan \\& Tabassum "
    "(IEEE IoTJ, 2026); Partial-75 and Partial-50 are N/A because MU-SHOT-Fi does not evaluate "
    "partial category shift."
)


def format_table_1_wimans(
    table_1_data: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
) -> str:
    """Format Table 1 — WiMANS Standalone (Source-only vs. CAPA-Fi)."""
    return _render_terminal_table(
        title="Table 1: WiMANS Standalone (Source-only vs. CAPA-Fi)",
        group_col_header="Protocol",
        rows=_build_table_1_rows(table_1_data),
    )


def format_table_2_mushotfi(
    table_2_data: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
) -> str:
    """Format Table 2 — Baseline Comparison vs. MU-SHOT-Fi (WiMANS Cross-Room)."""
    return _render_terminal_table(
        title="Table 2: Baseline Comparison vs. MU-SHOT-Fi (WiMANS Cross-Room)",
        group_col_header="Protocol",
        rows=_build_table_2_rows(table_2_data),
        footnote=(
            "Closed-set MU-SHOT-Fi values are to be filled from Radwan & Tabassum (IEEE IoTJ, 2026); "
            "partial protocols are N/A as MU-SHOT-Fi does not evaluate partial category shift."
        ),
    )


def format_table_3_external(
    table_3_data: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
) -> str:
    """Format Table 3 — Cross-Dataset Generalization (External Datasets)."""
    return _render_terminal_table(
        title="Table 3: Cross-Dataset Generalization (External Datasets)",
        group_col_header="Dataset",
        rows=_build_table_3_rows(table_3_data),
    )


def export_latex_table_1_wimans(
    table_1_data: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    save_path: str = "results/table_1_wimans.tex",
) -> str:
    """Export Table 1 (WiMANS Standalone: Source-only vs. CAPA-Fi) to LaTeX."""
    return _render_latex_table(
        caption="Table 1: WiMANS Standalone Performance (Source-only vs.\\ CAPA-Fi)",
        label="tab:wimans_standalone",
        group_col_header="Protocol",
        rows=_build_table_1_rows(table_1_data),
        save_path=save_path,
    )


def export_latex_table_2_mushotfi(
    table_2_data: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    save_path: str = "results/table_2_mushotfi_comparison.tex",
) -> str:
    """Export Table 2 (MU-SHOT-Fi Comparison) to LaTeX with paper citation footnote."""
    return _render_latex_table(
        caption="Table 2: Baseline Comparison vs.\\ MU-SHOT-Fi (WiMANS Cross-Room)",
        label="tab:mushotfi_comparison",
        group_col_header="Protocol",
        rows=_build_table_2_rows(table_2_data),
        save_path=save_path,
        footnote=TABLE_2_MUSHOTFI_FOOTNOTE,
    )


def export_latex_table_3_external(
    table_3_data: Dict[str, Dict[str, Optional[Dict[str, Any]]]],
    save_path: str = "results/table_3_external_datasets.tex",
) -> str:
    """Export Table 3 (Cross-Dataset Generalization) to LaTeX."""
    return _render_latex_table(
        caption="Table 3: Cross-Dataset Generalization (External Datasets)",
        label="tab:cross_dataset_generalization",
        group_col_header="Dataset",
        rows=_build_table_3_rows(table_3_data),
        save_path=save_path,
    )


def format_terminal_table(
    benchmark_results: Union[Dict[str, Dict[str, Union[float, str]]], Dict[str, Any]],
    protocol: str = "partial_75",
) -> str:
    """
    Backwards-compatible terminal table formatter.
    """
    if any(k in benchmark_results for k in ["closed_set", "partial_75", "partial_50"]):
        return format_table_1_wimans(benchmark_results)

    headers = [
        "Method",
        "Slot-Acc (%)",
        "Active-Acc (%)",
        "Macro F1",
        "Occ MAE",
    ]
    rows = []
    for method, metrics in benchmark_results.items():
        clean_method = method.replace(r"\textbf{", "").replace("}", "")
        slot_acc = f"{float(metrics.get('slot_wise_accuracy', 0.0)) * 100:.2f}%"
        active_acc = f"{float(metrics.get('active_slot_accuracy', metrics.get('slot_wise_accuracy', 0.0))) * 100:.2f}%"
        macro_f1 = f"{float(metrics.get('macro_f1', 0.0)):.4f}"
        occ_mae = f"{float(metrics.get('occupancy_mae', 0.0)):.3f}"
        rows.append([clean_method, slot_acc, active_acc, macro_f1, occ_mae])

    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(val))

    sep = "+" + "+".join(["-" * (w + 2) for w in col_widths]) + "+"
    header_line = "| " + " | ".join([headers[i].ljust(col_widths[i]) for i in range(len(headers))]) + " |"

    title = f"  CAPA-Fi Benchmark Summary (Protocol: {protocol.upper()})  "
    table_width = len(sep)
    border = "=" * table_width

    lines = [
        "",
        border,
        title.center(table_width),
        border,
        sep,
        header_line,
        sep,
    ]
    for row in rows:
        row_str = "| " + " | ".join([row[i].ljust(col_widths[i]) for i in range(len(row))]) + " |"
        lines.append(row_str)
    lines.append(sep)
    lines.append(border)
    lines.append("")

    return "\n".join(lines)


def export_latex_variable_definitions(
    table_1_data: Optional[Dict[str, Any]] = None,
    table_2_data: Optional[Dict[str, Any]] = None,
    table_3_data: Optional[Dict[str, Any]] = None,
    save_path: str = "results/benchmark_variables.tex",
) -> str:
    """
    Export clean \\newcommand LaTeX macro definitions strictly from real evaluated metrics
    (or '--' when unavailable), with zero hardcoded fallback numbers or ablation macros.
    """
    def _val(table_dict: Optional[Dict[str, Any]], group: str, method: str, key: str) -> str:
        if not table_dict or group not in table_dict:
            return "--"
        m = table_dict[group].get(method) or {}
        is_pct = key in ("slot_wise_accuracy", "active_slot_accuracy", "macro_f1")
        fmt = ".1f" if is_pct else ".2f"
        return _format_cell(m.get(key), fmt=fmt, is_percent=is_pct)

    lines = [
        "% ============================================================",
        "% TABLE 1: WiMANS STANDALONE (SOURCE-ONLY VS. CAPA-FI)",
        "% ============================================================",
        "% Closed-Set",
        f"\\newcommand{{\\clSrcAcc}}{{{_val(table_1_data, 'closed_set', 'Source-only', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\clSrcMae}}{{{_val(table_1_data, 'closed_set', 'Source-only', 'occupancy_mae')}}}  "
        f"\\newcommand{{\\clSrcF}}{{{_val(table_1_data, 'closed_set', 'Source-only', 'macro_f1')}}}",
        f"\\newcommand{{\\clCapaAcc}}{{{_val(table_1_data, 'closed_set', 'CAPA-Fi', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\clCapaMae}}{{{_val(table_1_data, 'closed_set', 'CAPA-Fi', 'occupancy_mae')}}}  "
        f"\\newcommand{{\\clCapaF}}{{{_val(table_1_data, 'closed_set', 'CAPA-Fi', 'macro_f1')}}}",
        "",
        "% Partial-75",
        f"\\newcommand{{\\pSevSrcAcc}}{{{_val(table_1_data, 'partial_75', 'Source-only', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\pSevSrcMae}}{{{_val(table_1_data, 'partial_75', 'Source-only', 'occupancy_mae')}}}  "
        f"\\newcommand{{\\pSevSrcF}}{{{_val(table_1_data, 'partial_75', 'Source-only', 'macro_f1')}}}",
        f"\\newcommand{{\\pSevCapaAcc}}{{{_val(table_1_data, 'partial_75', 'CAPA-Fi', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\pSevCapaMae}}{{{_val(table_1_data, 'partial_75', 'CAPA-Fi', 'occupancy_mae')}}}  "
        f"\\newcommand{{\\pSevCapaF}}{{{_val(table_1_data, 'partial_75', 'CAPA-Fi', 'macro_f1')}}}",
        "",
        "% Partial-50",
        f"\\newcommand{{\\pFifSrcAcc}}{{{_val(table_1_data, 'partial_50', 'Source-only', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\pFifSrcMae}}{{{_val(table_1_data, 'partial_50', 'Source-only', 'occupancy_mae')}}}  "
        f"\\newcommand{{\\pFifSrcF}}{{{_val(table_1_data, 'partial_50', 'Source-only', 'macro_f1')}}}",
        f"\\newcommand{{\\pFifCapaAcc}}{{{_val(table_1_data, 'partial_50', 'CAPA-Fi', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\pFifCapaMae}}{{{_val(table_1_data, 'partial_50', 'CAPA-Fi', 'occupancy_mae')}}}  "
        f"\\newcommand{{\\pFifCapaF}}{{{_val(table_1_data, 'partial_50', 'CAPA-Fi', 'macro_f1')}}}",
        "",
        "% ============================================================",
        "% TABLE 2: MU-SHOT-FI BASELINE COMPARISON",
        "% ============================================================",
        f"\\newcommand{{\\clShotAcc}}{{{_val(table_2_data, 'closed_set', 'MU-SHOT-Fi (Baseline)', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\clShotMae}}{{{_val(table_2_data, 'closed_set', 'MU-SHOT-Fi (Baseline)', 'occupancy_mae')}}}  "
        f"\\newcommand{{\\clShotF}}{{{_val(table_2_data, 'closed_set', 'MU-SHOT-Fi (Baseline)', 'macro_f1')}}}",
        f"\\newcommand{{\\pSevShotAcc}}{{{_val(table_2_data, 'partial_75', 'MU-SHOT-Fi (Baseline)', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\pSevShotMae}}{{{_val(table_2_data, 'partial_75', 'MU-SHOT-Fi (Baseline)', 'occupancy_mae')}}}  "
        f"\\newcommand{{\\pSevShotF}}{{{_val(table_2_data, 'partial_75', 'MU-SHOT-Fi (Baseline)', 'macro_f1')}}}",
        f"\\newcommand{{\\pFifShotAcc}}{{{_val(table_2_data, 'partial_50', 'MU-SHOT-Fi (Baseline)', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\pFifShotMae}}{{{_val(table_2_data, 'partial_50', 'MU-SHOT-Fi (Baseline)', 'occupancy_mae')}}}  "
        f"\\newcommand{{\\pFifShotF}}{{{_val(table_2_data, 'partial_50', 'MU-SHOT-Fi (Baseline)', 'macro_f1')}}}",
        "",
        "% ============================================================",
        "% TABLE 3: CROSS-DATASET GENERALIZATION",
        "% ============================================================",
        f"\\newcommand{{\\extEhunamSrcAcc}}{{{_val(table_3_data, 'EHUNAM', 'Source-only', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\extEhunamCapaAcc}}{{{_val(table_3_data, 'EHUNAM', 'CAPA-Fi', 'slot_wise_accuracy')}}}",
        f"\\newcommand{{\\extBfiSrcAcc}}{{{_val(table_3_data, 'CSI-BFI-HAR', 'Source-only', 'slot_wise_accuracy')}}}  "
        f"\\newcommand{{\\extBfiCapaAcc}}{{{_val(table_3_data, 'CSI-BFI-HAR', 'CAPA-Fi', 'slot_wise_accuracy')}}}",
    ]

    content = "\n".join(lines)
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info(f"LaTeX variable definitions exported to {out_file}")
    return content


def export_latex_table(
    benchmark_results: Dict[str, Any],
    save_path: str = "results/benchmark_table.tex",
) -> str:
    """
    Backwards-compatible LaTeX comparison table exporter.
    """
    if any(k in benchmark_results for k in ["closed_set", "partial_75", "partial_50"]):
        return export_latex_table_1_wimans(benchmark_results, save_path=save_path)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Performance Comparison of CAPA-Fi vs. Baselines}",
        r"\label{tab:capa_fi_comparative}",
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"\textbf{Method} & \textbf{Slot-Acc (\%)} & \textbf{Active-Acc (\%)} & \textbf{Macro F1} & \textbf{Occ MAE} \\",
        r"\hline",
    ]

    for method, metrics in benchmark_results.items():
        slot_acc = float(metrics.get("slot_wise_accuracy", 0.0)) * 100
        active_acc = float(metrics.get("active_slot_accuracy", metrics.get("slot_wise_accuracy", 0.0))) * 100
        macro_f1 = float(metrics.get("macro_f1", 0.0))
        occ_mae = float(metrics.get("occupancy_mae", 0.0))
        lines.append(
            f"{method} & {slot_acc:.2f} & {active_acc:.2f} & {macro_f1:.4f} & {occ_mae:.3f} \\\\"
        )

    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])

    table_content = "\n".join(lines)
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(table_content)
    return table_content




def plot_benchmark_summary(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    comparisons: Dict[str, Dict[str, Union[float, str]]],
    save_path: str = "results/benchmark_partial_75.png",
    protocol: str = "partial_75",
    history_json_path: str = "results/adaptation_history.json",
    num_classes: int = 7,
    class_names: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Generates a unified single .png file containing a 2x2 grid of subplots:
      - Subplot 1 (Top-Left):     Normalized Multi-Slot Confusion Matrix Heatmap
      - Subplot 2 (Top-Right):    Benchmark Accuracy & F1 Comparison across Focus Models
                                  (Source-only, MU-SHOT-Fi, CAPA-Fi)
      - Subplot 3 (Bottom-Left):  Occupancy Estimation MAE (Lower is Better)
      - Subplot 4 (Bottom-Right): Adaptation Convergence Loss Curves & Confidence Telemetry
                                  (or Category Activity Support Distribution fallback)
    """
    if class_names is None:
        class_names = CLASS_NAMES

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()

    if y_pred.ndim == 3:
        y_pred = np.argmax(y_pred, axis=-1)
    if y_true.ndim == 3:
        if y_true.shape[-1] == num_classes or y_true.shape[-1] > 1:
            y_true = np.argmax(y_true, axis=-1)
        else:
            y_true = y_true.squeeze(-1)

    y_true_flat = y_true.reshape(-1)
    y_pred_flat = y_pred.reshape(-1)

    cm = confusion_matrix(
        y_true_flat,
        y_pred_flat,
        labels=list(range(num_classes)),
        normalize="true",
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    protocol_display = protocol.replace("_", "-").title()
    fig.suptitle(
        f"CAPA-Fi Target Domain Benchmark & Evaluation Report ({protocol_display})",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    # 1. Confusion Matrix Heatmap
    ax_cm = axes[0, 0]
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax_cm,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Normalized Accuracy"},
    )
    ax_cm.set_title("Multi-Slot Activity Confusion Matrix (CAPA-Fi)", fontsize=12, fontweight="bold")
    ax_cm.set_xlabel("Predicted Activity Category", fontsize=10)
    ax_cm.set_ylabel("Ground Truth Category", fontsize=10)
    ax_cm.tick_params(axis="x", rotation=30)

    # 2. Performance Comparison across Focus Models
    ax_perf = axes[0, 1]
    methods = []
    slot_accs = []
    active_accs = []
    macro_f1s = []

    def _safe_flt(val, default=0.0):
        try:
            return float(val)
        except (ValueError, TypeError):
            return default

    for m, vals in comparisons.items():
        if vals.get("slot_wise_accuracy") is None:
            continue
        clean_name = m.replace(r"\textbf{", "").replace("}", "")
        methods.append(clean_name)
        s_acc = _safe_flt(vals.get("slot_wise_accuracy", 0.0))
        act_acc = _safe_flt(vals.get("active_slot_accuracy", s_acc))
        m_f1 = _safe_flt(vals.get("macro_f1", 0.0))

        slot_accs.append(s_acc * 100 if s_acc <= 1.0 else s_acc)
        active_accs.append(act_acc * 100 if act_acc <= 1.0 else act_acc)
        macro_f1s.append(m_f1 * 100 if m_f1 <= 1.0 else m_f1)

    x = np.arange(len(methods))
    width = 0.26

    ax_perf.bar(x - width, slot_accs, width, label="Slot-Wise Acc (%)", color="#1f77b4", alpha=0.9)
    ax_perf.bar(x, active_accs, width, label="Active Slot Acc (%)", color="#2ca02c", alpha=0.9)
    ax_perf.bar(x + width, macro_f1s, width, label="Macro F1 (x100)", color="#ff7f0e", alpha=0.9)

    ax_perf.set_title("Method Performance Comparison", fontsize=12, fontweight="bold")
    ax_perf.set_xticks(x)
    ax_perf.set_xticklabels(methods, rotation=15, ha="right", fontsize=9)
    ax_perf.set_ylabel("Score (%)", fontsize=10)
    max_y = max(max(slot_accs, default=0), max(macro_f1s, default=0), 80.0)
    ax_perf.set_ylim(0, min(105, max_y * 1.25))
    ax_perf.legend(loc="upper left", fontsize=9)
    ax_perf.grid(axis="y", linestyle="--", alpha=0.4)

    for tick in ax_perf.get_xticklabels():
        if "CAPA-Fi" in tick.get_text():
            tick.set_fontweight("bold")
            tick.set_color("#d62728")

    # 3. Occupancy MAE Comparison (Lower is Better)
    ax_occ = axes[1, 0]
    occ_maes = [_safe_flt(vals.get("occupancy_mae", 0.0)) for vals in comparisons.values() if vals.get("slot_wise_accuracy") is not None]
    colors = ["#4c72b0" if "CAPA-Fi" not in m else "#2ca02c" for m in methods]

    bars_occ = ax_occ.barh(methods, occ_maes, color=colors, height=0.50, alpha=0.88)
    ax_occ.set_title("Multi-User Occupancy Estimation MAE (Lower is Better)", fontsize=12, fontweight="bold")
    ax_occ.set_xlabel("Mean Absolute Error (Persons)", fontsize=10)
    ax_occ.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in bars_occ:
        width_val = bar.get_width()
        min_positive = min([v for v in occ_maes if v > 0], default=0.0)
        ax_occ.text(
            width_val + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{width_val:.3f}",
            va="center",
            fontsize=9,
            fontweight="bold" if width_val == min_positive else "normal",
        )
    max_mae = max(occ_maes, default=1.0)
    ax_occ.set_xlim(0, max(2.0, max_mae * 1.3))

    # 4. Convergence Curves or Category Support Distribution
    ax_conv = axes[1, 1]
    has_history = os.path.isfile(history_json_path)

    if has_history:
        try:
            with open(history_json_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            epochs = range(1, len(history.get("loss_total", [])) + 1)
            if len(epochs) > 0:
                ax_conv.plot(epochs, history.get("loss_total", []), "b-", label="Total Loss", linewidth=2)
                ax_conv.plot(epochs, history.get("loss_entropy", []), "g--", label="Entropy Loss", linewidth=1.8)
                ax_conv.plot(epochs, history.get("loss_diversity", []), "r-.", label="Diversity Loss", linewidth=1.8)
                ax_conv.set_title("Target Adaptation Loss Convergence Telemetry", fontsize=12, fontweight="bold")
                ax_conv.set_xlabel("Adaptation Epoch", fontsize=10)
                ax_conv.set_ylabel("Objective Loss", fontsize=10)
                ax_conv.legend(loc="upper right", fontsize=9)
                ax_conv.grid(True, linestyle="--", alpha=0.4)

                if "mean_confidence" in history and any(history.get("mean_confidence", [])):
                    ax_twin = ax_conv.twinx()
                    ax_twin.plot(epochs, history.get("mean_confidence", []), "m:", label="Confidence w_i", linewidth=2)
                    ax_twin.set_ylabel("Confidence w_i", fontsize=10, color="purple")
                    ax_twin.tick_params(axis="y", labelcolor="purple")
                    ax_twin.set_ylim(0.0, 1.05)
            else:
                has_history = False
        except Exception:
            has_history = False

    if not has_history:
        counts_true = np.bincount(y_true_flat, minlength=num_classes)
        counts_pred = np.bincount(y_pred_flat, minlength=num_classes)
        indices = np.arange(num_classes)
        bw = 0.35

        ax_conv.bar(indices - bw / 2, counts_true, bw, label="Ground Truth Support", color="#4c72b0", alpha=0.85)
        ax_conv.bar(indices + bw / 2, counts_pred, bw, label="Predicted Support", color="#55a868", alpha=0.85)
        ax_conv.set_title("Category Support Distribution (GT vs Predictions)", fontsize=12, fontweight="bold")
        ax_conv.set_xticks(indices)
        ax_conv.set_xticklabels(class_names, rotation=30, ha="right", fontsize=9)
        ax_conv.set_ylabel("Slot Sample Count", fontsize=10)
        ax_conv.legend(loc="upper right", fontsize=9)
        ax_conv.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Consolidated benchmark subplots saved to {out_file}")

    return fig


def load_har_model(
    checkpoint_path: Optional[str] = None,
    device: str = "cpu",
) -> Tuple[HARModel, bool]:
    """
    Instantiates HARModel and attempts to load state dictionary from checkpoint_path.
    Returns (model, success_flag).
    """
    model = HARModel(
        in_channels=3,
        spatial_channels=[32, 64, 128],
        temporal_hidden_dim=128,
        temporal_layers=2,
        latent_dim=256,
        num_slots=6,
        total_classes=7,
        rot_hidden_dim=64,
        dropout=0.0,
    )
    model.to(device)
    model.eval()

    if not checkpoint_path:
        return model, False

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file() or ckpt_file.stat().st_size == 0:
        return model, False

    model.load_checkpoint(str(ckpt_file))
    model.to(device)
    model.eval()
    logger.info(f"Loaded weights strictly from {checkpoint_path}")
    return model, True


def prepare_evaluation_data(
    protocol: str = "partial_75",
    num_eval_samples: int = 0,
    raw_data_dir: Optional[str] = None,
    target_env: str = "meeting_room",
    target_band: str = "2.4GHz",
    seed: int = 42,
) -> Tuple[Union[DataLoader, Tuple[torch.Tensor, torch.Tensor]], bool, List[int]]:
    """
    Prepares target domain test data filtered to protocol's active activity classes.
    Returns (data_or_loader, is_dataloader, valid_classes).
    """
    if protocol == "partial_75":
        valid_classes = [1, 2, 3, 4]  # 5:Wave, 6:Pick-up absent
    elif protocol == "partial_50":
        valid_classes = [1, 2, 3]     # 4, 5, 6 absent
    else:
        valid_classes = [1, 2, 3, 4, 5, 6]  # closed_set

    if raw_data_dir:
        chosen_dir = Path(raw_data_dir)
    else:
        raw_dir = Path("data/raw/WiMANS")
        proc_dir = Path("data/processed/WiMANS")
        chosen_dir = proc_dir if _has_npy_files(proc_dir) else raw_dir

    real_data_available = _has_npy_files(chosen_dir)

    if real_data_available:
        try:
            filtered_df = build_wimans_target_df(
                raw_data_dir=chosen_dir,
                target_env=target_env,
                target_band=target_band,
                num_slots=6,
            )
            _, test_df = split_by_session(filtered_df, val_ratio=0.30, seed=int(seed))
            test_sessions = test_df["label"].astype(str).map(_extract_session_id).nunique()
            logger.info(
                f"Held-out target_test split ({protocol}): {len(test_df)} rows across {test_sessions} sessions "
                f"(from {len(filtered_df)} valid target rows)"
            )
            ds = MultiUserCSIDatasetWithPreprocessing(
                annotations_df=test_df,
                data_dir=str(chosen_dir),
                fixed_length=3000,
                auto_download=False,
                strict=False,
            )
            valid_activity_map = {
                1: {"walk"},
                2: {"sit", "sit_down"},
                3: {"stand", "stand_up"},
                4: {"fall", "lie_down"},
                5: {"wave"},
                6: {"pick_up", "pickup"},
            }
            allowed_strings = {"nothing", "none", "no_person"}
            for cls in valid_classes:
                allowed_strings.update(valid_activity_map.get(cls, set()))

            act_cols = [c for c in ds.annotations.columns if "activity" in c]
            # Pre-build set of available file stems across root and WiMANS subdirectories
            existing_stems = set()
            for sub in ("", "wifi_csi/amp", "amp", "csi"):
                sub_dir = ds.data_dir / sub if sub else ds.data_dir
                if sub_dir.is_dir():
                    existing_stems.update(p.stem for p in sub_dir.glob("*.npy"))
            eval_indices = []
            for idx, row in ds.annotations.iterrows():
                row_acts = {
                    str(row[c]).strip().lower().replace("-", "_").replace(" ", "_")
                    for c in act_cols
                    if pd.notna(row[c]) and str(row[c]).strip() != ""
                }
                sample_name = str(row["label"])
                if row_acts.issubset(allowed_strings) and sample_name in existing_stems:
                    eval_indices.append(idx)
                    if num_eval_samples > 0 and len(eval_indices) >= num_eval_samples:
                        break

            if len(eval_indices) > 0:
                sub_ds = torch.utils.data.Subset(ds, eval_indices)
                eval_loader = DataLoader(sub_ds, batch_size=min(32, len(eval_indices)), shuffle=False)
                return eval_loader, True, valid_classes
        except Exception as e:
            logger.warning(f"Could not load real target dataset ({e}); using synthetic fallback.")

    # Fallback: Synthetic evaluation batch
    B = num_eval_samples if num_eval_samples > 0 else 64
    x_test = torch.randn(B, 3, 3000, 30)
    target_slots = torch.zeros(B, 6, dtype=torch.long)
    for b in range(B):
        num_users = np.random.randint(0, 4)
        if num_users > 0:
            acts = np.random.choice(valid_classes, size=num_users, replace=False)
            for idx, a in enumerate(acts):
                target_slots[b, idx] = int(a)

    return (x_test, target_slots), False, valid_classes


def evaluate_model_on_data(
    model: torch.nn.Module,
    eval_data: Union[DataLoader, Tuple[torch.Tensor, torch.Tensor]],
    is_dataloader: bool,
    valid_classes: Optional[List[int]] = None,
    num_classes: int = 7,
    device: str = "cpu",
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    """
    Evaluates model on target evaluation data using Hungarian slot matching.
    Returns (metrics_dict, matched_preds, matched_targets).
    """
    model.eval()
    model.to(device)

    if is_dataloader:
        all_logits = []
        all_targets = []
        with torch.no_grad():
            for batch in eval_data:
                if isinstance(batch, (list, tuple)):
                    batch_x, batch_y = batch[0], batch[1]
                elif isinstance(batch, dict):
                    batch_x = batch.get("x", batch.get("x_csi"))
                    batch_y = batch.get("y", batch.get("target_slots"))
                else:
                    batch_x, batch_y = batch, torch.zeros(len(batch), 6, dtype=torch.long)

                batch_x = batch_x.to(device)
                logits, _ = model(batch_x)
                all_logits.append(logits.cpu())
                all_targets.append(batch_y.cpu())
        logits = torch.cat(all_logits, dim=0)
        target_slots = torch.cat(all_targets, dim=0)
    else:
        x_test, target_slots = eval_data
        x_test = x_test.to(device)
        with torch.no_grad():
            logits, _ = model(x_test)
        logits = logits.cpu()
        target_slots = target_slots.cpu()

    metrics = evaluate_predictions(logits, target_slots, num_classes=num_classes)
    if valid_classes is not None:
        metrics["absent_class_mass"] = compute_absent_class_mass(logits, valid_classes, num_classes=num_classes)
    else:
        metrics["absent_class_mass"] = 0.0

    matched_preds, matched_targets = match_slots_hungarian(logits, target_slots)
    return metrics, matched_preds, matched_targets


def _evaluate_external_dataset(
    dataset_name: str,
    dataset_dir: Optional[str],
    loader_fn,
    source_model: HARModel,
    source_loaded: bool,
    adapted_model: HARModel,
    adapted_loaded: bool,
    num_eval_samples: int,
    device: str = "cpu",
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Evaluate Source-only and CAPA-Fi on an external dataset directory without synthetic fallback.
    Returns None metrics ('--') when directory is unset, missing, or contains no valid .npy files.
    """
    empty_entry = {"Source-only": _empty_metrics(), "CAPA-Fi": _empty_metrics()}
    if not dataset_dir:
        logger.warning(f"[{dataset_name}] Directory not provided; recording '--' in Table 3.")
        return empty_entry

    root = Path(dataset_dir)
    if not _has_npy_files(root):
        logger.warning(f"[{dataset_name}] No .npy files found under '{root}'; recording '--' in Table 3.")
        return empty_entry

    try:
        ds = loader_fn(root)
    except Exception as exc:
        logger.warning(f"[{dataset_name}] Could not load dataset from '{root}' ({exc}); recording '--' in Table 3.")
        return empty_entry

    if num_eval_samples > 0 and len(ds) > num_eval_samples:
        ds = torch.utils.data.Subset(ds, list(range(num_eval_samples)))
    ext_loader = DataLoader(ds, batch_size=min(32, max(1, len(ds))), shuffle=False)

    src_metrics = (
        evaluate_model_on_data(source_model, ext_loader, is_dataloader=True, valid_classes=None, device=device)[0]
        if source_loaded
        else _empty_metrics()
    )
    if not source_loaded:
        logger.warning(f"[{dataset_name}] Source checkpoint missing; recording '--' for Source-only.")

    capa_metrics = (
        evaluate_model_on_data(adapted_model, ext_loader, is_dataloader=True, valid_classes=None, device=device)[0]
        if adapted_loaded
        else _empty_metrics()
    )
    if not adapted_loaded:
        logger.warning(f"[{dataset_name}] Adapted checkpoint missing; recording '--' for CAPA-Fi.")

    return {"Source-only": src_metrics, "CAPA-Fi": capa_metrics}


def _resolve_mushotfi_closed_set(
    config: Optional[Dict[str, Any]],
    mushotfi_slot_acc: Optional[float],
    mushotfi_occ_mae: Optional[float],
    mushotfi_macro_f1: Optional[float],
) -> Dict[str, Optional[float]]:
    """Resolve optional MU-SHOT-Fi closed-set metrics from CLI args or config (default None -> '--')."""
    eval_cfg = (config or {}).get("evaluation", {})
    cfg_mu = eval_cfg.get("mushotfi", {}) if isinstance(eval_cfg, dict) else {}

    slot_acc = mushotfi_slot_acc if mushotfi_slot_acc is not None else cfg_mu.get("slot_wise_accuracy", cfg_mu.get("slot_acc"))
    occ_mae = mushotfi_occ_mae if mushotfi_occ_mae is not None else cfg_mu.get("occupancy_mae", cfg_mu.get("occ_mae"))
    macro_f1 = mushotfi_macro_f1 if mushotfi_macro_f1 is not None else cfg_mu.get("macro_f1")

    return {
        "slot_wise_accuracy": float(slot_acc) if slot_acc is not None else None,
        "occupancy_mae": float(occ_mae) if occ_mae is not None else None,
        "macro_f1": float(macro_f1) if macro_f1 is not None else None,
    }


def _mushotfi_na_metrics() -> Dict[str, str]:
    """Return N/A cells for partial protocols not evaluated by MU-SHOT-Fi."""
    return {
        "slot_wise_accuracy": "N/A",
        "occupancy_mae": "N/A",
        "macro_f1": "N/A",
    }


def run_benchmark(
    config: Optional[Dict] = None,
    protocol: str = "partial_75",
    all_protocols: bool = False,
    model_checkpoint: Optional[str] = None,
    source_checkpoint: Optional[str] = None,
    num_eval_samples: int = 0,
    export_latex: bool = False,
    mushotfi_slot_acc: Optional[float] = None,
    mushotfi_occ_mae: Optional[float] = None,
    mushotfi_macro_f1: Optional[float] = None,
    ehunam_dir: Optional[str] = None,
    csibfi_dir: Optional[str] = None,
    raw_data_dir: Optional[str] = None,
    ehunam_checkpoint: Optional[str] = None,
    csibfi_checkpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute benchmark evaluation on real evaluated models and produce:
      1. Table 1 — WiMANS Standalone (Source-only vs. CAPA-Fi)
      2. Table 2 — Baseline Comparison vs. MU-SHOT-Fi (WiMANS Cross-Room)
      3. Table 3 — Cross-Dataset Generalization (WiMANS Target, EHUNAM, CSI-BFI-HAR)
      4. Consolidated visual plots and JSON summary in results/
      5. LaTeX tables & variable macros (when export_latex=True)
    """
    logger.info(f"Running CAPA-Fi benchmark (Protocol: {protocol}, All-Protocols: {all_protocols})")

    cfg = config or {}
    eval_cfg = cfg.get("evaluation", {}) if isinstance(cfg, dict) else {}
    data_cfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}

    adapt_cfg = cfg.get("adaptation", {}) if isinstance(cfg, dict) else {}
    sys_cfg = cfg.get("system", {}) if isinstance(cfg, dict) else {}
    raw_device = str(sys_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    device = raw_device if (not raw_device.startswith("cuda") or torch.cuda.is_available()) else "cpu"
    seed = int(sys_cfg.get("seed", 42))
    target_env = adapt_cfg.get("target_env", "meeting_room")
    target_band = adapt_cfg.get("target_band", "2.4GHz")
    resolved_raw_dir = raw_data_dir or data_cfg.get("raw_data_dir")
    src_ckpt = source_checkpoint or "checkpoints/source_model.pt"

    protocols_to_run = ["closed_set", "partial_75", "partial_50"] if all_protocols else [protocol]
    table_1_wimans: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {
        k: {"Source-only": _empty_metrics(), "CAPA-Fi": _empty_metrics()}
        for k, _ in _PROTOCOL_ROWS
    }
    table_2_mushotfi: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {
        "closed_set": {
            "MU-SHOT-Fi (Baseline)": _resolve_mushotfi_closed_set(
                cfg, mushotfi_slot_acc, mushotfi_occ_mae, mushotfi_macro_f1
            ),
            "CAPA-Fi": _empty_metrics(),
        },
        "partial_75": {
            "MU-SHOT-Fi (Baseline)": _mushotfi_na_metrics(),
            "CAPA-Fi": _empty_metrics(),
        },
        "partial_50": {
            "MU-SHOT-Fi (Baseline)": _mushotfi_na_metrics(),
            "CAPA-Fi": _empty_metrics(),
        },
    }

    primary_capa_metrics: Dict[str, Any] = _empty_metrics()
    primary_matched_preds = None
    primary_matched_targets = None
    primary_comparisons: Dict[str, Dict[str, Any]] = {}

    def _resolve_protocol_ckpt(proto: str) -> str:
        if model_checkpoint:
            return model_checkpoint
        proto_ckpt = Path(f"checkpoints/adapted_{proto}.pt")
        if proto_ckpt.exists():
            return str(proto_ckpt)
        if not all_protocols and Path("checkpoints/adapted_model.pt").exists():
            logger.warning(f"Protocol checkpoint '{proto_ckpt}' missing; falling back to 'checkpoints/adapted_model.pt'.")
            return "checkpoints/adapted_model.pt"
        return str(proto_ckpt)

    def _warn_if_protocol_mismatch(ckpt_path: str, expected_proto: str) -> None:
        try:
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            raw = torch.load(ckpt_path, map_location="cpu")
        except Exception:
            return
        meta = raw.get("adaptation_meta") if isinstance(raw, dict) else None
        if isinstance(meta, dict) and meta.get("protocol") and meta["protocol"] != expected_proto:
            logger.warning(
                f"Checkpoint '{ckpt_path}' was adapted for protocol '{meta['protocol']}', "
                f"not '{expected_proto}'!"
            )

    # Load source model once; load target-adapted checkpoint separately per protocol
    source_model, source_loaded = load_har_model(src_ckpt)
    if not source_loaded:
        logger.warning(f"Source checkpoint '{src_ckpt}' missing or unreadable; Source-only cells will show '--'.")

    eval_meta: Dict[str, Dict[str, Any]] = {}
    for p in protocols_to_run:
        proto_ckpt = _resolve_protocol_ckpt(p)
        adapted_model, adapted_loaded = load_har_model(proto_ckpt)
        if not adapted_loaded:
            logger.warning(f"Adapted checkpoint '{proto_ckpt}' missing or unreadable; CAPA-Fi ({p}) will show '--'.")
        else:
            _warn_if_protocol_mismatch(proto_ckpt, p)

        eval_data, is_loader, valid_classes = prepare_evaluation_data(
            protocol=p,
            num_eval_samples=num_eval_samples,
            raw_data_dir=resolved_raw_dir,
            target_env=target_env,
            target_band=target_band,
            seed=seed,
        )
        n_eval = int(len(eval_data.dataset) if is_loader else eval_data[0].shape[0])
        eval_meta[p] = {
            "source_checkpoint": src_ckpt if source_loaded else None,
            "adapted_checkpoint": proto_ckpt if adapted_loaded else None,
            "is_real_data": bool(is_loader),
            "num_eval_samples_used": n_eval,
            "valid_classes": valid_classes,
            "device": device,
        }
        logger.info(f"[{p}] Evaluating {n_eval} samples (real={is_loader}, device={device}, adapted_ckpt={proto_ckpt})")

        # 1. Source-only evaluation
        if source_loaded:
            src_metrics, src_preds, src_targets = evaluate_model_on_data(
                source_model, eval_data, is_loader, valid_classes=valid_classes, device=device
            )
        else:
            src_metrics, src_preds, src_targets = _empty_metrics(), None, None

        # 2. CAPA-Fi evaluation
        if adapted_loaded:
            capa_metrics, preds, targets = evaluate_model_on_data(
                adapted_model, eval_data, is_loader, valid_classes=valid_classes, device=device
            )
        else:
            capa_metrics = _empty_metrics()
            preds, targets = src_preds, src_targets

        table_1_wimans[p] = {
            "Source-only": src_metrics,
            "CAPA-Fi": capa_metrics,
        }
        table_2_mushotfi[p]["CAPA-Fi"] = capa_metrics

        if p == protocol or primary_matched_preds is None:
            primary_capa_metrics = capa_metrics
            primary_matched_preds = preds
            primary_matched_targets = targets
            primary_comparisons = {
                "Source-Only": src_metrics,
                "MU-SHOT-Fi (Baseline)": table_2_mushotfi[p]["MU-SHOT-Fi (Baseline)"],
                "CAPA-Fi (Proposed)": capa_metrics,
            }

    # Table 3 — Cross-Dataset Generalization
    wimans_target_key = "closed_set" if "closed_set" in protocols_to_run else protocol
    resolved_ehunam_dir = ehunam_dir or eval_cfg.get("ehunam_dir") or data_cfg.get("ehunam_dir")
    resolved_csibfi_dir = csibfi_dir or eval_cfg.get("csibfi_dir") or data_cfg.get("csibfi_dir")

    def _load_external_adapted(ckpt_arg: Optional[str], default_stem: str, ds_name: str):
        default_path = Path(f"checkpoints/adapted_{default_stem}.pt")
        cand = ckpt_arg or (str(default_path) if default_path.exists() else None)
        if not cand:
            logger.warning(f"[{ds_name}] No dataset-specific adapted checkpoint ({default_path}) provided; CAPA-Fi will show '--'.")
            return source_model, False
        ext_model, ext_ok = load_har_model(cand)
        if not ext_ok:
            logger.warning(f"[{ds_name}] Adapted checkpoint '{cand}' missing or unreadable; CAPA-Fi will show '--'.")
        return ext_model, ext_ok

    ehunam_model, ehunam_adapted_ok = _load_external_adapted(ehunam_checkpoint, "ehunam", "EHUNAM") if resolved_ehunam_dir else (source_model, False)
    csibfi_model, csibfi_adapted_ok = _load_external_adapted(csibfi_checkpoint, "csibfi", "CSI-BFI-HAR") if resolved_csibfi_dir else (source_model, False)

    table_3_external: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {
        "WiMANS (Target)": {
            "Source-only": table_1_wimans[wimans_target_key]["Source-only"],
            "CAPA-Fi": table_1_wimans[wimans_target_key]["CAPA-Fi"],
        },
        "EHUNAM": _evaluate_external_dataset(
            dataset_name="EHUNAM",
            dataset_dir=resolved_ehunam_dir,
            loader_fn=ExternalCSIDataset.from_ehunam,
            source_model=source_model,
            source_loaded=source_loaded,
            adapted_model=ehunam_model,
            adapted_loaded=ehunam_adapted_ok,
            num_eval_samples=num_eval_samples,
            device=device,
        ),
        "CSI-BFI-HAR": _evaluate_external_dataset(
            dataset_name="CSI-BFI-HAR",
            dataset_dir=resolved_csibfi_dir,
            loader_fn=ExternalCSIDataset.from_csi_bfi_har,
            source_model=source_model,
            source_loaded=source_loaded,
            adapted_model=csibfi_model,
            adapted_loaded=csibfi_adapted_ok,
            num_eval_samples=num_eval_samples,
            device=device,
        ),
    }

    # Print all three terminal tables
    print(format_table_1_wimans(table_1_wimans))
    print(format_table_2_mushotfi(table_2_mushotfi))
    print(format_table_3_external(table_3_external))

    # Export metrics JSON (strictly real evaluated data, no ablation payload)
    results_path = f"results/benchmark_{protocol}.json"
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        export_payload = {
            "protocol": protocol,
            "num_eval_samples_cap": int(num_eval_samples),
            "eval_meta": eval_meta,
            "comparison": primary_comparisons,
            "table_1_wimans": table_1_wimans,
            "table_2_mushotfi_comparison": table_2_mushotfi,
            "table_3_external_datasets": table_3_external,
            "capa_fi_metrics": primary_capa_metrics,
        }
        json.dump(export_payload, f, indent=2)

    # Export consolidated PNG visualizations when predictions are available
    benchmark_plot_path = f"results/benchmark_{protocol}.png"
    if primary_matched_targets is not None and primary_matched_preds is not None:
        plot_benchmark_summary(
            y_true=primary_matched_targets,
            y_pred=primary_matched_preds,
            comparisons=primary_comparisons,
            save_path=benchmark_plot_path,
            protocol=protocol,
        )

        cm_path = f"results/confusion_matrix_{protocol}.png"
        plot_confusion_matrix(
            y_true=primary_matched_targets,
            y_pred=primary_matched_preds,
            save_path=cm_path,
            title=f"CAPA-Fi Confusion Matrix ({protocol.upper()})",
        )

    # Export LaTeX tables and variable definitions if requested
    if export_latex:
        export_latex_table_1_wimans(table_1_wimans, save_path="results/table_1_wimans.tex")
        export_latex_table_2_mushotfi(table_2_mushotfi, save_path="results/table_2_mushotfi_comparison.tex")
        export_latex_table_3_external(table_3_external, save_path="results/table_3_external_datasets.tex")
        export_latex_variable_definitions(
            table_1_data=table_1_wimans,
            table_2_data=table_2_mushotfi,
            table_3_data=table_3_external,
            save_path="results/benchmark_variables.tex",
        )

    return primary_capa_metrics


def main():
    parser = argparse.ArgumentParser(
        description="CAPA-Fi Target Domain Benchmark & Evaluation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        default="partial_75",
        choices=["closed_set", "partial_75", "partial_50"],
        help="Partial domain shift evaluation protocol",
    )
    parser.add_argument(
        "--all-protocols",
        action="store_true",
        default=False,
        help="Evaluate and display tables across all three protocols (closed_set, partial_75, partial_50)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional explicit adapted checkpoint (default: checkpoints/adapted_<protocol>.pt per protocol)",
    )
    parser.add_argument(
        "--source-checkpoint",
        type=str,
        default="checkpoints/source_model.pt",
        help="Path to source-only model checkpoint",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="Max evaluation samples per split (0 = all eligible held-out rows)",
    )
    parser.add_argument(
        "--mushotfi-slot-acc",
        type=float,
        default=None,
        help="Published closed-set MU-SHOT-Fi Slot Accuracy (from Radwan & Tabassum, IEEE IoTJ 2026)",
    )
    parser.add_argument(
        "--mushotfi-occ-mae",
        type=float,
        default=None,
        help="Published closed-set MU-SHOT-Fi Occupancy MAE (from Radwan & Tabassum, IEEE IoTJ 2026)",
    )
    parser.add_argument(
        "--mushotfi-macro-f1",
        type=float,
        default=None,
        help="Published closed-set MU-SHOT-Fi Macro-F1 (from Radwan & Tabassum, IEEE IoTJ 2026)",
    )
    parser.add_argument(
        "--ehunam-dir",
        type=str,
        default=None,
        help="Optional root directory for EHUNAM external dataset (.npy files)",
    )
    parser.add_argument(
        "--csibfi-dir",
        type=str,
        default=None,
        help="Optional root directory for CSI-BFI-HAR external dataset (.npy files)",
    )
    parser.add_argument(
        "--raw-data-dir",
        type=str,
        default=None,
        help="Override WiMANS directory (e.g. /kaggle/input/datasets/shuokanghuang/wimans)",
    )
    parser.add_argument(
        "--ehunam-checkpoint",
        type=str,
        default=None,
        help="Optional EHUNAM-adapted checkpoint (default: checkpoints/adapted_ehunam.pt if present)",
    )
    parser.add_argument(
        "--csibfi-checkpoint",
        type=str,
        default=None,
        help="Optional CSI-BFI-HAR-adapted checkpoint (default: checkpoints/adapted_csibfi.pt if present)",
    )
    parser.add_argument(
        "--export-latex",
        action="store_true",
        default=False,
        help="Export Table 1, Table 2, Table 3, and benchmark_variables.tex to results/",
    )
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    if args.config and os.path.isfile(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    run_benchmark(
        config=cfg,
        protocol=args.protocol,
        all_protocols=args.all_protocols,
        model_checkpoint=args.checkpoint,
        source_checkpoint=args.source_checkpoint,
        num_eval_samples=args.samples,
        export_latex=args.export_latex,
        raw_data_dir=args.raw_data_dir,
        ehunam_checkpoint=args.ehunam_checkpoint,
        csibfi_checkpoint=args.csibfi_checkpoint,
        mushotfi_slot_acc=args.mushotfi_slot_acc,
        mushotfi_occ_mae=args.mushotfi_occ_mae,
        mushotfi_macro_f1=args.mushotfi_macro_f1,
        ehunam_dir=args.ehunam_dir,
        csibfi_dir=args.csibfi_dir,
    )


if __name__ == "__main__":
    main()

