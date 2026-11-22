"""Figures 1, 3, 4 and 5 of the paper and Figure S1 of the supplement (Figure 2, the P1 pipeline, is a fixed image), from
paper/figure_data.json (run paper/figure_data.py first), evaluation/copernicus/memory_free_checks.json (memory_free_checks.py,
Figure 3) and concerns_memory_free.json (concerns_memory_free.py, Figure 5).

Run with any Python that has matplotlib: python paper/figures.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DATA = json.loads(Path("paper/figure_data.json").read_text(encoding="utf-8"))
INK, BOX = "#1F3A5F", "#C8DCF0"
plt.rcParams.update({"font.size": 9, "font.family": "Arial"})


def box(ax, x, y, w, h, text, fill, size=8.6, bold_first=True, unit=None):
    """A rounded box whose first line is the title ("|" in it starts a second title line). unit, the height of one data
    unit in points, places the body just below the title whatever the font size; without it the old fixed offset is used."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.5", fc=fill, ec=INK, lw=1))
    lines = text.split("\n")
    title = lines[0].split("|")
    ax.text(x + w / 2, y + h - 1.6, "\n".join(title), ha="center", va="top", fontsize=size + 0.6 if unit is None else size + 1,
            fontweight="bold" if bold_first else "normal", color=INK, linespacing=1.2)
    if len(lines) > 1:
        top = y + h - 2.0 - 3.4 * len(title) if unit is None else y + h - 1.6 - (len(title) * (size + 1) * 1.2 + 0.7 * size) / unit
        ax.text(x + w / 2, top, "\n".join(lines[1:]), ha="center", va="top", fontsize=size, color="#222222", linespacing=1.3)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.2, color=INK))


def report_counts():
    """Referee reports posted, readable and with an explicit recommendation, on the development set and on the test set."""
    ok = {"accept", "minor revision", "major revision", "reject"}
    out = []
    for name in ("referees.json", "referees_large.json"):
        d = json.loads(Path("evaluation/copernicus", name).read_text(encoding="utf-8"))
        reports = [r for v in d.values() for r in (v.get("referees") or {}).values()]
        readable = [r for r in reports if isinstance(r, dict) and r.get("recommendation") in ok]
        out.append((len(reports), len(readable), sum(1 for r in readable if r.get("explicit"))))
    return out


def figure2():
    """Figure 1. Study design: from the Copernicus records to the methods, baselines and human references, on the two sets.
    Version 14: larger font, less text, and the counts of the referee reports in a box of their own."""
    (dp, dr, de), (tp, tr, te) = report_counts()
    n = lambda v: f"{v:,}"
    H, Y0, Y1 = 7.2, -6, 79
    fig = plt.figure(figsize=(10, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100), ax.set_ylim(Y0, Y1), ax.axis("off")
    kw = dict(size=10.5, unit=H * 72 / (Y1 - Y0))
    box(ax, 2, 67, 96, 10, "Copernicus open review\nPreprints that passed the editor's first check, posted with their referee reports.\n"
        "The editorial decision is the reference for every score.", BOX, **kw)
    box(ax, 2, 39, 22, 21, "Development set\n50 rejected\n50 accepted\nused to build\nthe methods", BOX, **kw)
    box(ax, 26.5, 39, 22, 21, "Test set\n500 rejected\n500 accepted\nmethods frozen\nbased on the\ndevelopment set", BOX, **kw)
    box(ax, 51, 39, 22, 21, "Referee reports\nrecommendations read\nby Mistral Large 3\n\nobjections read\nby Claude", BOX, **kw)
    box(ax, 76, 39, 22, 21, f"Reports read\nposted\n{n(dp)} | {n(tp)}\nreadable\n{n(dr)} | {n(tr)}\nexplicit recommendation\n{n(de)} | {n(te)}", BOX, **kw)
    for x in (13, 37.5, 62):
        arrow(ax, x, 66.4, x, 60.6)
    arrow(ax, 73.6, 49.5, 75.4, 49.5)
    box(ax, 2, 5, 22, 26, "Structured|methods\nP1. Falsification\nof claims\n100 | 100\n\nP2. Structured\nassessments\n100 | 500", BOX, **kw)
    box(ax, 26.5, 5, 22, 26, "Judgement|methods\nJ1. Severity of testing\n100 | 1,000\n\nJ2. Serious flaws\n100 | 100\n\nJ3. Overall judgement\n100 | 1,000", BOX, **kw)
    box(ax, 51, 5, 22, 26, "Baselines|\nB1. Text features,\nno LLM\n100 | 1,000\n\nB2. Title and\nabstract only\n100 | 1,000", BOX, **kw)
    box(ax, 76, 5, 22, 26, "Human|references\nOne referee and the\nmean of the referees\n97 | 980\n\nReviewers' objections,\nbased on P1 and J3\n50 | 100", BOX, **kw)
    for x in (13, 37.5, 62):
        arrow(ax, 37.5, 38.4, x, 31.6)
    arrow(ax, 87, 38.4, 87, 31.6)
    ax.text(37.5, 35.0, "the same papers for every method", ha="center", va="center", fontsize=10, color="#444444",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    # The labels are ordered by how much is left to the model's own judgement.
    arrow(ax, 3, 1.0, 48, 1.0)
    ax.text(25.5, -3.0, "more is left to the LLM's own judgement", ha="center", fontsize=10, color=INK, style="italic")
    ax.text(75, -1.0, "numbers of papers or reports: development set | test set", ha="center", fontsize=10, color="#444444",
            style="italic")
    fig.savefig("paper/figure2_design.png", dpi=220, bbox_inches="tight")


def figure5_funnel():
    """Figure 4. Where the reviewers' objections are lost in the structured method P1 (all 50 rejected development papers)."""
    funnel = DATA["funnel"]
    stages = [("not_extracted", "never entered the list of claims", "#B9B9B9"), ("not_selected", "listed, not among the 5 tested", "#EBEBEB"),
              ("tested: no", "tested, objection missed", "#F2B8A2"), ("tested: partly", "tested, partly matched", "#F6D9A8"),
              ("tested: yes", "tested, objection matched", "#8CC08C")]
    names = {"conclusion_not_supported_by_results": "conclusion not supported", "flawed_method_invalidates_result": "flawed method",
             "derivation_or_equation_error": "error in a derivation", "overgeneralisation": "overgeneralisation",
             "violates_established_principle": "violates a principle", "data_error": "data error"}
    kinds = sorted(funnel, key=lambda k: -sum(funnel[k].values()))
    rows = [("all objections", {s: sum(funnel[k].get(s, 0) for k in kinds) for s, _, _ in stages})] + [(names.get(k, k), funnel[k]) for k in kinds]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for i, (label, counts) in enumerate(rows):
        left = 0
        total = sum(counts.get(s, 0) for s, _, _ in stages)
        for s, legend, colour in stages:
            n = counts.get(s, 0)
            share = n / total if total else 0
            ax.barh(i, share, left=left, color=colour, edgecolor="white", label=legend if i == 0 else None)
            if share >= 0.07:
                ax.text(left + share / 2, i, str(n), ha="center", va="center", fontsize=10)
            left += share
        ax.text(1.01, i, f"n = {total}", va="center", fontsize=9.5, color="#444444")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 1), ax.set_xlabel("share of the reviewers' objections", fontsize=10)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, fontsize=9.2, loc="upper center", bbox_to_anchor=(0.45, -0.24), frameon=False)
    fig.savefig("paper/figure5_funnel.png", dpi=220, bbox_inches="tight")


# Paper labels P1, P2, J1 to J3; the data keep the preregistration's letters (A = P1, E = P2, C = J1, D = J2, B = J3).
METHODS = [  # (label, key in the development set data, key in the test set data, whether an LLM judges)
    ("P1. Falsification of claims", "A. Falsification of claims", "A", True),
    ("P2. Structured assessments", "E. Structured assessments", "E", True),
    ("J1. Severity of testing", "C. Severity of testing", "C", True),
    ("J2. Serious flaws (Large 4)", "D. Serious flaws, Large 4", "D", True),
    ("J3. Overall judgement", "B. Overall judgement", "B", True),
    ("B1. Text features", "Text features", "Text features", False),
    ("B2. Title and abstract only", "Title and abstract only", "Title and abstract only", True),
    ("Referees, one report", "Referees, one report", "Referees, one report", False),
    ("Referees, mean of a paper's reports", "Referees, mean of a paper's reports", "Referees, mean of a paper's reports", False),
]
MISTRAL, CLAUDE, NOLLM = "#2F6DB5", "#E08A1E", "#7A7A7A"  # Mistral, Claude, no LLM judgement (text features, referees)
ROC_STYLE = {"A": (INK, "-"), "E": ("#4C78A8", "-"), "C": ("#B8860B", "-"), "D": ("#A0522D", "-."), "B": ("#E08A1E", "-"),
             "Text features": ("#777777", ":"), "Title and abstract only": ("#AAAAAA", "--"),
             "Referees, one report": ("#3A8A3A", "--"), "Referees, mean of a paper's reports": ("#1F5F1F", "--")}


def figure3_llms():
    """Figure 3. Each LLM on the papers it does not remember: Mistral on all the test set pairs of each method (Table S3,
    analysis_large.json), Claude on the pairs in which it states the fate of neither paper (Table S5, memory_free_checks.json;
    P1 on the 13 such pairs among the 50 it was run on, comparison_models.json). In grey, the references that involve no LLM
    judgement, on the full test set (reports read by Mistral) and on the pairs Claude does not remember (reports read by Claude)."""
    A = json.loads(Path("evaluation/copernicus/analysis_large.json").read_text(encoding="utf-8"))
    KK = json.loads(Path("evaluation/copernicus/memory_free_checks.json").read_text(encoding="utf-8"))["combined"]
    K, PAIRS = KK["reread_by_claude"]["auroc"], KK["pairs"]
    P1 = json.loads(Path("evaluation/copernicus/comparison_models.json").read_text(encoding="utf-8"))["methods"]["S1"]["without_fate_stated"]
    P2 = json.loads(Path("evaluation/copernicus/structured_claude_code.json").read_text(encoding="utf-8"))  # P2 with Claude in Claude Code (item 9)
    full = lambda k: (A[k]["auroc"], A[k]["ci"], A[k]["pairs"])
    free = lambda k: (K[k]["auroc"], K[k]["ci"], PAIRS)
    # The methods in the order of their introduction (P1, P2, J1, J2, J3, B1, B2), then the human references. Each row: the
    # Mistral (or no LLM) value on all its test set pairs, and the Claude (or no LLM) value on the memory-free pairs.
    rows = [("P1. Falsification of claims", full("A"), (P1["claude"], P1["claude_ci"], P1["pairs"]), True),
            ("P2. Structured assessments", full("E"), (P2["auroc"]["P2 rule, Claude"]["auroc"], P2["auroc"]["P2 rule, Claude"]["ci"], P2["pairs"]), True),
            ("J1. Severity of testing", full("C"), free("J1 Claude"), True),
            ("J2. Serious flaws", full("D"), free("J2 Claude"), True),
            ("J3. Overall judgement", full("B"), free("J3 Claude"), True),
            ("B1. Text features (no LLM)", full("Text features"), free("Text features"), False),
            ("B2. Title and abstract only", full("Title and abstract only"), free("B2 Claude"), True),
            ("One referee's recommendation", full("Referees, one report"), free("Referees, one report"), False),
            ("A paper's referees together", full("Referees, mean of a paper's reports"), free("Referees, mean of a paper's reports"), False)]
    fig, ax = plt.subplots(figsize=(7.8, 6.1))
    ax.axvline(0.5, color="#BBBBBB", lw=0.8, ls="--")

    def mark(y, v, colour, marker, fill=True):
        auroc, c, n = v
        ax.plot(c, [y] * 2, color=colour, lw=1.6)
        ax.plot(auroc, y, marker, ms=6.5, color=colour, mfc=colour if fill else "white", mew=1.4)
        ax.text(c[1] + 0.01, y, f"{auroc:.2f} ({n} pairs)", va="center", fontsize=7.4, color="#444444")

    for i, (_, on_all, on_free, llm) in enumerate(rows):
        if llm:  # the y axis is inverted: i - 0.17 is the upper line of the row
            mark(i - 0.17, on_all, MISTRAL, "o")
            mark(i + 0.17, on_free, CLAUDE, "D")
        else:
            mark(i - 0.17, on_all, NOLLM, "s")
            mark(i + 0.17, on_free, NOLLM, "s", fill=False)
        if i < len(rows) - 1:  # thin lines between the methods, a darker one before the human references
            ax.axhline(i + 0.5, color="#BBBBBB" if i == 6 else "#E4E4E4", lw=0.7)
    labels = [r[0] for r in rows]
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylim(len(labels) - 0.5, -0.7)
    ax.set_xlim(0.3, 1.1)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DDDDDD", lw=0.6)
    ax.set_xlabel("AUROC with 95% interval (0.5: no better than chance; 1: perfect)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot([], [], "o", color=MISTRAL, label="Mistral Large 3 (J2: Mistral Large 4), all its test set pairs")
    ax.plot([], [], "D", color=CLAUDE, label="Claude Opus 5.5, the memory-free pairs")
    ax.plot([], [], "s", color=NOLLM, label="no LLM judgement, all test set pairs (reports read by Mistral)")
    ax.plot([], [], "s", color=NOLLM, mfc="white", mew=1.4, label="no LLM judgement, the memory-free pairs (reports read by Claude)")
    ax.legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.42, -0.1), ncol=2, frameon=False, columnspacing=1.2, handletextpad=0.5)
    fig.tight_layout()
    fig.savefig("paper/figure3_llms.png", dpi=220, bbox_inches="tight")


def figure_s1_roc():
    """Figure S1: the ROC curves on the test set with Mistral (supplementary material)."""
    large = DATA["large"]
    fig, a = plt.subplots(figsize=(6.4, 6.6))
    a.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8)
    for label, _, key, _ in METHODS:
        r = large.get(key)
        if not r:
            continue
        colour, ls = ROC_STYLE[key]
        # roc_curve treats "accepted" as positive; flip so the axes show rejected papers flagged.
        papers = "" if r["pairs"] == 500 else f" ({2 * r['pairs']} papers)"
        a.plot([1 - v for v in r["tpr"]], [1 - v for v in r["fpr"]], ls=ls, color=colour, lw=1.6, label=f"{label}: {r['auroc']:.2f}{papers}")
    a.set_xlabel("share of accepted papers wrongly flagged")
    a.set_ylabel("share of rejected papers correctly flagged")
    a.set_xlim(0, 1), a.set_ylim(0, 1), a.set_aspect("equal")
    a.spines[["top", "right"]].set_visible(False)
    a.legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, title="AUROC, test set", title_fontsize=7.6, frameon=False)
    fig.savefig("paper/figureS1_roc.png", dpi=220, bbox_inches="tight")


def figure5_scores():
    """Figure 5. The five scores of J3 by group with both LLMs on the 200 papers of the memory free pairs (concerns_memory_free.py).
    Mistral in blue circles, Claude in orange diamonds, filled for rejected and hollow for accepted papers, with 95% intervals."""
    CM = json.loads(Path("evaluation/copernicus/concerns_memory_free.json").read_text(encoding="utf-8"))
    fig, b = plt.subplots(figsize=(6.2, 4.0))
    names = ["soundness", "support_of_conclusions", "significance", "novelty", "presentation"]
    labels = ["soundness", "support of\nconclusions", "significance", "novelty", "presentation"]
    series = [("Mistral Large 3", "rejected", MISTRAL, "o", -0.27), ("Mistral Large 3", "accepted", MISTRAL, "o", -0.09),
              ("Claude Opus 5.5", "rejected", CLAUDE, "D", 0.09), ("Claude Opus 5.5", "accepted", CLAUDE, "D", 0.27)]
    for llm, group, colour, marker, dx in series:
        fill = colour if group == "rejected" else "white"
        means = [CM["scores"][llm][n][group][0] for n in names]
        errors = [1.96 * CM["scores"][llm][n][group][1] for n in names]
        b.errorbar([i + dx for i in range(5)], means, yerr=errors, fmt=marker, color=colour, mfc=fill, mew=1.4, ms=6, capsize=2.5,
                   label=f"{llm}, {group} papers")
    b.set_xticks(range(5), labels, fontsize=8.5)
    b.set_ylabel("score given by J3 (1 to 5), mean with 95% interval")
    b.set_ylim(1.5, 4.0)
    b.set_axisbelow(True)
    b.grid(axis="y", color="#DDDDDD", lw=0.6)
    b.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("paper/figure5_scores.png", dpi=220, bbox_inches="tight")


FABLE = "#7B3294"


def figure6_referees():
    """Figure 6 (Section 4.8, version 15). Can an LLM help the referees? For each LLM, J3 alone (as in Figure 3, the probability
    of acceptance it states), then its recommendation pooled with those of the referees of a paper, in the place of one referee
    drawn at random or as one more referee (replace_reviewer.json): Mistral Large 3 and Claude Opus 5.5 on the 100 memory-free
    pairs, Claude Fable 5.1 on the 38 of them it does not remember either (fable_j3.json). In grey, the referees on the 100 pairs."""
    RR = json.loads(Path("evaluation/copernicus/replace_reviewer.json").read_text(encoding="utf-8"))
    FJ = json.loads(Path("evaluation/copernicus/fable_j3.json").read_text(encoding="utf-8"))
    K = json.loads(Path("evaluation/copernicus/memory_free_checks.json").read_text(encoding="utf-8"))["combined"]["reread_by_claude"]["auroc"]
    v = lambda d: (d["auroc"], d["ci"])
    pooled = lambda blk, k: v(RR[blk]["all_pairs"]["auroc"][k])
    llms = [("Mistral Large 3 (100 pairs)", MISTRAL, "o", v(K["J3 Mistral"]), "mistral_100_pairs"),
            ("Claude Opus 5.5 (100 pairs)", CLAUDE, "D", v(K["J3 Claude"]), "opus_100_pairs"),
            ("Claude Fable 5.1 (38 pairs)", FABLE, "^", v(FJ["auroc"]["J3 Fable 5.1"]), "fable_on_its_pairs")]
    rows = ["J3 alone", "J3 in the place\nof one referee", "J3 as one\nmore referee"]
    fig, ax = plt.subplots(figsize=(7.8, 3.5))
    one, together = K["Referees, one report"]["auroc"], K["Referees, mean of a paper's reports"]["auroc"]
    ax.axvline(0.5, color="#BBBBBB", lw=0.8, ls="--")
    ax.axvline(one, color=NOLLM, lw=1.0, ls=(0, (4, 3)))
    ax.axvline(together, color=NOLLM, lw=1.2)
    ax.text(one - 0.005, -0.62, f"One referee ({one:.2f})", ha="right", va="bottom", fontsize=7.6, color="#555555")
    ax.text(together + 0.005, -0.62, f"A paper's referees together ({together:.2f})", ha="left", va="bottom", fontsize=7.6, color="#555555")
    for k, (label, colour, marker, alone, blk) in enumerate(llms):
        vals = [alone, pooled(blk, "one referee replaced by LLM"), pooled(blk, "referees + LLM")]
        for i, (auroc, c) in enumerate(vals):
            y = i + (k - 1) * 0.24
            ax.plot(c, [y] * 2, color=colour, lw=1.6)
            ax.plot(auroc, y, marker, ms=7.5 if marker == "^" else 6.5, color=colour, mew=1.4)
            ax.text(c[1] + 0.01, y, f"{auroc:.2f}", va="center", fontsize=7.4, color="#444444")
        ax.plot([], [], marker, color=colour, ms=7.5 if marker == "^" else 6.5, label=label)
    for i in range(len(rows) - 1):
        ax.plot([0.45, 1.0], [i + 0.5] * 2, color="#BBBBBB", lw=0.7)
    ax.set_yticks(range(len(rows)), rows, fontsize=9)
    ax.set_ylim(len(rows) - 0.5, -0.65)
    ax.set_xlim(0.45, 1.05)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    for x in (0.6, 0.7, 0.8, 0.9, 1.0):  # gridlines, behind the marks and inside the axis
        ax.plot([x, x], [len(rows) - 0.5, -0.5], color="#DDDDDD", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["bottom"].set_bounds(0.45, 1.0)
    ax.set_xlabel("AUROC with 95% interval (0.5: no better than chance; 1: perfect)")
    ax.legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, frameon=False, columnspacing=2.0, handletextpad=0.5)
    fig.tight_layout()
    fig.savefig("paper/figure6_referees.png", dpi=220, bbox_inches="tight")


figure2()
figure5_funnel()
figure3_llms()
figure_s1_roc()
figure5_scores()
figure6_referees()
print("written paper/figure2_design.png, figure5_funnel.png, figure3_llms.png, figureS1_roc.png, figure5_scores.png, figure6_referees.png")
