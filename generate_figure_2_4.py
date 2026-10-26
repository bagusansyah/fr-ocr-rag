"""
Generate Figures 2–4 for the financial-document RAG article.
All values are from the existing stored evaluation artifacts; this script does not
run retrieval or call any API.

Requirements:
    pip install matplotlib numpy

Run:
    python generate_figures_2_4.py

Outputs:
    figure_2_retrieval_performance.png
    figure_3_tokens_and_api_cost.png
    figure_4_generation_and_citation.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("figures_rag")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Publication-friendly defaults; no custom palette is imposed.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

def save_figure(fig, filename):
    path = OUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path.resolve()}")

# ---------------------------------------------------------------------------
# Figure 2. Full-corpus Text RAG retrieval performance
# ---------------------------------------------------------------------------
methods = ["Dense", "BM25", "Hybrid RRF"]
hit5 = np.array([0.28, 0.32, 0.40])
hit10 = np.array([0.28, 0.48, 0.52])

x = np.arange(len(methods))
width = 0.34

fig, ax = plt.subplots(figsize=(7.2, 4.2))
bars5 = ax.bar(x - width / 2, hit5, width, label="Hit@5")
bars10 = ax.bar(x + width / 2, hit10, width, label="Hit@10")
ax.set_title("Text RAG Retrieval Performance")
ax.set_ylabel("Hit rate")
ax.set_xlabel("Retrieval method")
ax.set_xticks(x, methods)
ax.set_ylim(0, 0.65)
ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncols=2, loc="upper left")
for bars in (bars5, bars10):
    ax.bar_label(bars, labels=[f"{b.get_height():.2f}" for b in bars], padding=3, fontsize=9)
fig.text(
    0.5, -0.015,
    "Full-corpus Text RAG · 175 unique PDFs · 25 verified questions",
    ha="center", fontsize=9
)
fig.tight_layout()
save_figure(fig, "figure_2_retrieval_performance.png")

# ---------------------------------------------------------------------------
# Figure 3. Operational cost: token usage and API-reported cost in separate panels
# ---------------------------------------------------------------------------
pipelines = ["Text RAG", "Visual RAG pilot"]
tokens = [66562, 148682]
cost_usd = [0.00704729163, 0.015806343532]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 4.2))
bars1 = ax1.bar(pipelines, tokens)
ax1.set_title("Total Token Usage")
ax1.set_ylabel("Tokens")
ax1.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
ax1.set_axisbelow(True)
ax1.bar_label(bars1, labels=[f"{v:,}" for v in tokens], padding=3, fontsize=9)
ax1.tick_params(axis="x", labelrotation=10)

bars2 = ax2.bar(pipelines, cost_usd)
ax2.set_title("API-Reported Cost")
ax2.set_ylabel("Cost (USD)")
ax2.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
ax2.set_axisbelow(True)
ax2.bar_label(bars2, labels=[f"${v:.5f}" for v in cost_usd], padding=3, fontsize=9)
ax2.tick_params(axis="x", labelrotation=10)
fig.suptitle("Operational Usage in the Paired Answer-Generation Experiment", y=1.02)
fig.text(
    0.5, -0.035,
    "Includes failed requests; Visual RAG values are from the 10-PDF / 1,295-page pilot.",
    ha="center", fontsize=8.5
)
fig.tight_layout()
save_figure(fig, "figure_3_tokens_and_api_cost.png")

# ---------------------------------------------------------------------------
# Figure 4. Generation success, exact citation rate, and ANLS in separate panels
# Rates retain their denominators and are not mixed as if they were equivalent.
# ---------------------------------------------------------------------------
labels = ["Text RAG", "Visual RAG pilot"]
success_rate = [22 / 25, 24 / 25]
citation_rate = [9 / 22, 2 / 24]
anls = [0.031786395422759066, 0.05899750933997509]

fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.2))

b0 = axes[0].bar(labels, success_rate)
axes[0].set_title("Successful Generations")
axes[0].set_ylabel("Rate")
axes[0].set_ylim(0, 1.12)
axes[0].bar_label(b0, labels=["22/25 (88%)", "24/25 (96%)"], padding=3, fontsize=8.5)
axes[0].tick_params(axis="x", labelrotation=12)
axes[0].grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
axes[0].set_axisbelow(True)

b1 = axes[1].bar(labels, citation_rate)
axes[1].set_title("Exact Gold-Page Citation")
axes[1].set_ylabel("Rate among successful responses")
axes[1].set_ylim(0, 0.65)
axes[1].bar_label(b1, labels=["9/22 (40.91%)", "2/24 (8.33%)"], padding=3, fontsize=8.5)
axes[1].tick_params(axis="x", labelrotation=12)
axes[1].grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
axes[1].set_axisbelow(True)

b2 = axes[2].bar(labels, anls)
axes[2].set_title("Mean ANLS")
axes[2].set_ylabel("ANLS")
axes[2].set_ylim(0, 0.09)
axes[2].bar_label(b2, labels=[f"{v:.4f}" for v in anls], padding=3, fontsize=8.5)
axes[2].tick_params(axis="x", labelrotation=12)
axes[2].grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
axes[2].set_axisbelow(True)

fig.suptitle("Paired Answer-Generation Outcomes", y=1.02)
fig.text(
    0.5, -0.04,
    "Stored GLM-5.3-Flash responses; Visual RAG is a 10-PDF / 1,295-page pilot. "
    "ANLS is a character-similarity metric, not accuracy.",
    ha="center", fontsize=8.5
)
fig.tight_layout()
save_figure(fig, "figure_4_generation_and_citation.png")

print("Done. No retrieval experiment or API request was run.")
