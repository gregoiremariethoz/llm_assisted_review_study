"""Figure 1 of the paper plan: the claim checking pipeline (method S1, PaperChecker) used in the experiment.

Run with any Python that has matplotlib: python paper/figure_pipeline.py paper/figure1_pipeline.png
"""

import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "paper/figure1_pipeline.png"
INK, MODEL, CODE, LOOP = "#1F3A5F", "#DCE8F5", "#EEEEEE", "#FFF4DC"

fig, ax = plt.subplots(figsize=(8.6, 11.2))
ax.set_xlim(0, 100)
ax.set_ylim(0, 134)
ax.axis("off")


def box(x, y, w, h, title, lines, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.8", fc=fill, ec=INK, lw=1.1))
    ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=10.2, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.3, "\n".join(lines), ha="center", va="top", fontsize=8.6, color="#222222", linespacing=1.35)


def arrow(x1, y1, x2, y2, label=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=1.2, color=INK))
    if label:
        ax.text((x1 + x2) / 2 + 1.5, (y1 + y2) / 2, label, fontsize=8, color="#444444", va="center")


box(25, 121, 50, 11, "1. Read the preprint", ["Text and page images; line numbers removed;", "lines rejoined into paragraphs"], CODE)
arrow(50, 120.4, 50, 116.6)
box(25, 104, 50, 12, "2. Identify claims (one model call)", ["Up to 12 claims, each with an exact quotation,", "scope, assumptions and a falsifier"], MODEL)
arrow(50, 103.4, 50, 99.6, "quotations located in the text")
box(25, 87, 50, 12, "3. Select the main claims", ["5 claims: main contributions first,", "distinct quotations, valid falsifier"], CODE)

arrow(36, 86.4, 22, 81.6)
arrow(64, 86.4, 78, 81.6)
box(3, 62, 38, 19, "4a. Search the literature", ["OpenAlex queries per claim; work before", "the posting date for originality, any date", "for validity; resubmissions, final paper", "and citing works withheld"], CODE)
box(59, 62, 38, 19, "4b. Review the study design", ["One model call on the whole paper:", "limitations, clarifications and", "strengths of methods and inference"], MODEL)
arrow(22, 61.4, 34, 54.6, "ranked passages")
arrow(78, 61.4, 66, 54.6, "concerns for each claim")

ax.add_patch(FancyBboxPatch((8, 15), 84, 39, boxstyle="round,pad=0.6,rounding_size=2.2", fc=LOOP, ec="#B8860B", lw=1.1, ls="--"))
ax.text(10.5, 52.2, "For each of the 5 claims", fontsize=9, color="#8B6508", fontweight="bold", va="top")
box(14, 33, 72, 15, "5. Try to falsify the claim (model call)",
    ["Against the manuscript passages and up to 4 external sources:", "verdict Contradicted, Overstated, Further testing required", "or No counterevidence found, with exact quotations"], MODEL)
arrow(50, 32.4, 50, 29.6)
box(14, 17, 72, 12.5, "6. Check the verdict (rules and one recheck)",
    ["Quotations verified in their sources; negative verdicts rechecked;", "unsupported contradictions become Further testing required"], CODE)

arrow(50, 14.4, 50, 11.6)
box(28, 1.5, 44, 10, "7. Report", ["Verdict, evidence and proposed test per claim"], CODE)

ax.add_patch(FancyBboxPatch((79, 6.5), 3.5, 2.6, boxstyle="round,pad=0.3", fc=MODEL, ec=INK, lw=0.8))
ax.text(84.5, 7.8, "language model", fontsize=8, va="center")
ax.add_patch(FancyBboxPatch((79, 2), 3.5, 2.6, boxstyle="round,pad=0.3", fc=CODE, ec=INK, lw=0.8))
ax.text(84.5, 3.3, "fixed code and rules", fontsize=8, va="center")

fig.savefig(OUT, dpi=220, bbox_inches="tight")
print("written", OUT)
