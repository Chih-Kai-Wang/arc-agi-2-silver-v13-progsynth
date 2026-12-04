#!/usr/bin/env python3
"""Generate clean figures for the ARC-AGI-2 v13-progsynth (#152 Silver) writeup & README."""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "text.color": "#1E293B",
    "axes.labelcolor": "#334155",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
})


def make_architecture_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    ax.text(
        2.5, 41.2,
        "v13-progsynth Hybrid Runtime (Offline Kaggle 4xL4 Notebook)",
        fontsize=13.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        2.5, 38.0,
        "Two isolated Python virtualenvs prevent dependency conflicts; atomic file updates keep submissions valid before timeout.",
        fontsize=9.2, color="#475569",
    )

    def draw_box(x, y, w, h, title, lines, fc, ec, title_color="#0F172A", lw=1.6):
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top",
                fontsize=10.2, fontweight="bold", color=title_color)
        body = "\n".join(lines)
        ax.text(x + w / 2, y + h / 2 - 1.5, body, ha="center", va="center",
                fontsize=8.6, color="#334155", linespacing=1.45)

    draw_box(
        2.5, 15.0, 20.5, 19.5,
        "Phase 1: Py 3.11 (NVARC)",
        [
            "4B Pass A only (sft139)",
            "Pass B disabled via env flag",
            "Writes initial submission.json",
            "+ Pass-A task confidence",
        ],
        fc="#F8FAFC", ec="#94A3B8", title_color="#1E293B",
    )

    draw_box(
        27.0, 15.0, 22.0, 19.5,
        "Phase 2: Py 3.12 + vLLM",
        [
            "Standalone Py 3.12.14 tarball",
            "Offline vLLM 0.19.0 wheelhouse",
            "Unsure-first queue (v13_llm.py)",
            "Qwen3.8-27B writes transform()",
        ],
        fc="#EFF6FF", ec="#3B82F6", title_color="#1D4ED8",
    )

    draw_box(
        53.0, 15.0, 21.5, 19.5,
        "Sandbox (progsynth.py)",
        [
            "Fresh python -I subprocess",
            "RLIMIT: 2 GiB / 20s / 10 MiB",
            "stdio -> /dev/null; dup(1) FD",
            "100% train-pair exact match",
        ],
        fc="#ECFDF5", ec="#10B981", title_color="#047857",
    )

    draw_box(
        78.5, 15.0, 19.0, 19.5,
        "Merge (v13_merge.py)",
        [
            "Valid 1x1-30x30 int grids",
            "Majority vote -> attempt_1",
            "NVARC top-1 -> attempt_2",
            "Atomic os.replace per solve",
        ],
        fc="#EFF6FF", ec="#1E40AF", title_color="#1E3A8A", lw=2.0,
    )

    arrow_kw = dict(arrowstyle="-|>", mutation_scale=14, lw=1.7, color="#475569")
    for x1, x2 in ((23.8, 26.2), (49.8, 52.2), (75.3, 77.7)):
        ax.annotate("", xy=(x2, 24.7), xytext=(x1, 24.7), arrowprops=arrow_kw)

    # Clean orthogonal return rail below boxes (no crossing through Phase 2 box)
    ax.plot([63.75, 63.75, 12.75], [14.2, 7.6, 7.6], linestyle=(0, (4, 3)), color="#64748B", lw=1.4)
    ax.annotate(
        "",
        xy=(12.75, 14.2),
        xytext=(12.75, 7.6),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=13, lw=1.4, linestyle=(0, (4, 3)), color="#64748B"),
    )
    ax.text(
        38.25, 4.2,
        "Setup failure, timeout (--end-time), or 0 verified solves  ->  keep valid Phase 1 submission.json untouched",
        ha="center", va="center", fontsize=8.5, color="#475569",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F1F5F9", edgecolor="#CBD5E1"),
    )

    out = ASSETS / "architecture_pipeline.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def make_scatter_chart() -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=200)

    # Shaded pre-registered +/-2.4 pp noise band around v2 (32.22)
    band_lo, band_hi = 32.22 - 2.4, 32.22 + 2.4
    ax.axvspan(band_lo, band_hi, color="#DBEAFE", alpha=0.40, zorder=1)
    ax.axvline(32.22, color="#93C5FD", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(
        32.22, 32.85,
        "Pre-registered +/-2.4 pp public noise band around v2 (32.22)\nv5-rs16 (+1.67 pp) fell inside band -> rejected",
        ha="center", va="top", fontsize=8.4, color="#1E40AF",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#EFF6FF", edgecolor="#BFDBFE", alpha=0.96),
    )

    # y = x zero-shakeup reference line
    xs_line = np.linspace(28.3, 33.2, 50)
    ax.plot(xs_line, xs_line, linestyle="--", color="#94A3B8", linewidth=1.1, zorder=1)
    ax.text(28.5, 29.05, "y = x (no shakeup)", fontsize=8.1, color="#64748B", rotation=23)

    v13_pts = [
        ("v2 (Selected #152 Silver)", 32.22, 29.17, (-58, -28), True),
        ("v2 r2 (unselected rerun)", 32.22, 30.00, (-128, -2), False),
        ("v5-rs16 (rejected 33.89)", 33.89, 27.78, (-78, 18), False),
        ("v4-c96 (rejected)", 29.03, 25.97, (12, 10), False),
    ]
    pure4b_pts = [
        ("fork-boyko-v1", 30.56, 25.42, (12, 8)),
        ("v9-4b-v2", 29.72, 24.86, (-58, -22)),
        ("v11-4b-v1", 30.56, 24.17, (12, -12)),
        ("fork-perfpatch-v1", 30.14, 20.83, (-72, 16)),
        ("v8-4b-v2 (Slot #2 hedge)", 30.97, 20.00, (12, 6)),
    ]

    for label, x, y, offset, is_selected in v13_pts:
        if is_selected:
            ax.scatter([x], [y], s=180, color="#059669", edgecolor="#064E3B", linewidth=1.3, marker="*", zorder=5, label="Selected Slot #1 (v13-progsynth-v2)")
        else:
            ax.scatter([x], [y], s=78, color="#2563EB", edgecolor="#1E3A8A", linewidth=1.0, zorder=4)
        ax.annotate(
            f"{label}\n({x:.2f} -> {y:.2f})",
            xy=(x, y), xytext=offset, textcoords="offset points",
            fontsize=8.2, fontweight="bold" if is_selected else "normal",
            color="#065F46" if is_selected else "#1E3A8A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
            zorder=6,
        )

    ax.scatter([], [], s=78, color="#2563EB", edgecolor="#1E3A8A", linewidth=1.0, label="Other v13-progsynth variants")

    for label, x, y, offset in pure4b_pts:
        ax.scatter([x], [y], s=68, color="#D97706", edgecolor="#78350F", linewidth=1.0, marker="s", zorder=4)
        ax.annotate(
            f"{label} ({y:.2f})",
            xy=(x, y), xytext=offset, textcoords="offset points",
            fontsize=8.0, color="#92400E",
            arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.8),
            zorder=6,
        )
    ax.scatter([], [], s=68, color="#D97706", edgecolor="#78350F", marker="s", label="Pure 4B NVARC / Public forks")

    ax.set_xlim(28.2, 34.8)
    ax.set_ylim(18.8, 33.4)
    ax.set_xlabel("Public Leaderboard Score (%)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Private Leaderboard Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("Public vs. Private Score Across Submissions (Excluding 4.58 Early Baseline)", fontsize=11.8, fontweight="bold", pad=12, color="#0F172A")
    ax.grid(True, linestyle=":", color="#E2E8F0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.3)

    out = ASSETS / "public_vs_private_scatter.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def make_dumbbell_chart() -> Path:
    rows = [
        ("v13-progsynth-v2 r2 (unselected)", 32.22, 30.00, "v13"),
        ("v13-progsynth-v2 (Selected #152)", 32.22, 29.17, "selected"),
        ("v13-progsynth-v5-rs16 (rejected)", 33.89, 27.78, "v13"),
        ("v13-progsynth-v4-c96 (rejected)", 29.03, 25.97, "v13"),
        ("fork-boyko-v1 (public fork)", 30.56, 25.42, "4b"),
        ("v9-4b-v2 (pure 4B NVARC)", 29.72, 24.86, "4b"),
        ("v11-4b-v1 (pure 4B NVARC)", 30.56, 24.17, "4b"),
        ("fork-perfpatch-v1 (public fork)", 30.14, 20.83, "4b"),
        ("v8-4b-v2 (Slot #2 hedge)", 30.97, 20.00, "4b"),
    ]
    rows_rev = list(reversed(rows))
    ys = np.arange(len(rows_rev))

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)

    ax.axhline(4.5, color="#CBD5E1", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(19.0, 4.65, "v13-progsynth (25.97-30.00 Private)", fontsize=8.3, color="#1E40AF", fontweight="bold")
    ax.text(19.0, 4.18, "Pure 4B NVARC & Public Forks (20.00-25.42 Private)", fontsize=8.3, color="#92400E", fontweight="bold")

    for y, (name, pub, priv, kind) in zip(ys, rows_rev):
        color = "#059669" if kind == "selected" else ("#2563EB" if kind == "v13" else "#D97706")
        ax.plot([priv, pub], [y, y], color="#CBD5E1" if kind == "4b" else "#93C5FD", linewidth=2.6, zorder=2)
        ax.scatter([pub], [y], s=72, facecolor="#FFFFFF", edgecolor=color, linewidth=1.8, zorder=4)
        ax.scatter([priv], [y], s=82, facecolor=color, edgecolor=color, linewidth=1.0, zorder=5)
        delta = priv - pub
        ax.text(34.55, y, f"{priv:.2f}  ({delta:+.2f})", va="center", ha="left",
                fontsize=8.6, fontweight="bold" if kind == "selected" else "normal",
                color="#065F46" if kind == "selected" else "#334155")

    ax.scatter([], [], s=72, facecolor="#FFFFFF", edgecolor="#475569", linewidth=1.8, label="Public LB")
    ax.scatter([], [], s=82, facecolor="#059669", edgecolor="#059669", label="Private LB (#152 Selected)")
    ax.scatter([], [], s=82, facecolor="#2563EB", edgecolor="#2563EB", label="Private LB (Other v13)")
    ax.scatter([], [], s=82, facecolor="#D97706", edgecolor="#D97706", label="Private LB (Pure 4B / Forks)")

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows_rev], fontsize=9.0)
    ax.set_xlim(18.5, 38.6)
    ax.set_ylim(-0.65, 8.65)
    ax.set_xlabel("Leaderboard Score (%)   |   Right Column: Private Score (Public -> Private Change)", fontsize=9.2, fontweight="bold")
    ax.set_title("Private Leaderboard Retention: Program Synthesis vs. Pure 4B Transduction", fontsize=11.8, fontweight="bold", pad=32, color="#0F172A")
    ax.grid(axis="x", linestyle=":", color="#E2E8F0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.07), ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.0)

    out = ASSETS / "pub_priv_dumbbell.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for fn in (make_architecture_diagram, make_scatter_chart, make_dumbbell_chart):
        p = fn()
        print("WROTE:", p, p.stat().st_size)
