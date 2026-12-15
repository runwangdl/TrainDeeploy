# SPDX-FileCopyrightText: 2025 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: MIT
"""Every reported table, regenerated from results/runs.csv and results/sweeps.csv.

  python tables.py            all tables
  python tables.py latex      just the LaTeX of the paper's ablation table
  python tables.py <name>     one of: main, latex, shots, tune, alpha, shared_lr, cost

This replaces the per-experiment reporting scripts: after consolidate.py there is one row
per run, so every table is a group-by.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results/runs.csv"
SWEEPS = HERE / "results/sweeps.csv"

LABEL = {
    "full": "Full FT",
    "lp": "LP",
    "ft1": "FT-1",
    "lora1": "LoRA-1",
    "qlora1": "QLoRA-1",
    "ft2": "FT-2",
    "lora2": "LoRA-2",
    "qlora2": "QLoRA-2"
}
ORDER = ["full", "lp", "ft1", "lora1", "qlora1", "ft2", "lora2", "qlora2"]
# cost columns, measured by cost_table.py (FLOPs count GEMMs only)
# cost_table.py, torch.utils.flop_counter (every matmul, adapters and attention included)
# (FLOP/step M, BitOps G, trainable MB, stored MB) -- cost_table.py and bitops.py
COST_R4 = {
    "full": (208.5, 106.8, 1.083, 1.083),
    "lp": (70.7, 36.2, 0.005, 1.083),
    "ft1": (100.1, 51.3, 0.385, 1.083),
    "lora1": (84.2, 43.1, 0.028, 1.130),
    "qlora1": (84.2, 15.2, 0.028, 0.328),
    "ft2": (129.5, 66.3, 0.795, 1.083),
    "lora2": (102.5, 52.5, 0.052, 1.130),
    "qlora2": (102.5, 19.7, 0.052, 0.328)
}
COST_R16 = {
    "full": (208.5, 106.8, 1.083, 1.083),
    "lp": (70.7, 36.2, 0.005, 1.083),
    "ft1": (100.1, 51.3, 0.385, 1.083),
    "lora1": (89.9, 46.0, 0.075, 1.224),
    "qlora1": (89.9, 18.1, 0.075, 0.422),
    "ft2": (129.5, 66.3, 0.795, 1.083),
    "lora2": (111.4, 57.0, 0.146, 1.224),
    "qlora2": (111.4, 24.3, 0.146, 0.422)
}
COST = COST_R16
COMPONENTS = {
    "full": "Entire model",
    "lp": "Classifier head",
    "ft1": "Last attention block",
    "lora1": "Last attention block",
    "qlora1": "Last attention block",
    "ft2": "Last 2 attention blocks",
    "lora2": "Last 2 attention blocks",
    "qlora2": "Last 2 attention blocks"
}


def runs():
    for r in csv.DictReader(open(RUNS)):
        r["acc"] = float(r["acc"])
        yield r


def stat(v):
    m = sum(v) / len(v)
    return m, (sum((x - m)**2 for x in v) / len(v))**0.5


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r["acc"])
    return g


def table(rows, title, row_key = "strategy", cols = ("mnist", "eurosat"), extra = ()):
    g = group(rows, "dataset", row_key, *extra)
    print(f"\n### {title}")
    heads = [f"{c} top-1 (%)" for c in cols]
    print("| strategy | " + " | ".join(heads) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for st in ORDER:
        cells = []
        for c in cols:
            v = g.get((c, st))
            cells.append(f"{stat(v)[0]:.2f} ± {stat(v)[1]:.2f} (n={len(v)})" if v else "-")
        if any(c != "-" for c in cells):
            print(f"| {LABEL[st]} | " + " | ".join(cells) + " |")


def main_tables():
    rs = list(runs())
    table([r for r in rs if r["experiment"] == "adamw_tuned"],
          "A. AdamW, learning rate tuned per strategy on validation (50 epochs, batch 32)")
    table([r for r in rs if r["experiment"] == "date26"],
          "B. DATE'26 protocol: SGD, one shared lr 0.01 -> 5e-4, batch 8, 100 epochs, "
          "mean of the last 5 epochs, LoRA alpha 8")


CAPTION_LONG = r"""Comparison of fine-tuning strategies on CCT-2 and their cost. The backbone is
CCT-2/3x2 (0.28\,M parameters) pretrained on CIFAR-10 to 89.77\% top-1. Accuracy is reported
for 50-shot transfer (50 images per class, mean $\pm$ std over 30 seeds, full test split).
All strategies share one recipe: SGD with momentum 0.9, learning rate $10^{-2}$ annealed
by cosine to $5\times10^{-4}$, batch size 8, 100 epochs, no weight decay, accuracy averaged
over the last five epochs; the convolutional tokenizer is frozen except in Full FT. LoRA
uses rank $r=16$ and $\alpha=32$ on the four attention projections and both feed-forward
layers, with $B$ zero-initialised; the rank was selected on a held-out validation split
(MNIST: 5,000 training images never drawn as shots; EuroSAT: the official validation split)
and is shared by both tasks. QLoRA additionally quantises the frozen backbone to per-tensor
symmetric int8 ($s=\max|W|/127$, 16 tensors), which is the network deployed on GAP9.
FLOP/step counts forward $+$ backward operations in M; Train. Param. and Param Mem. are
in MB."""

CAPTION = {
    "adamw":
        r"""Fine-tuning strategies on CCT-2 and their cost. 50-shot transfer from a
CIFAR-10-pretrained backbone (89.77\% top-1), mean $\pm$ std over 30 seeds. AdamW, batch 32,
50 epochs, cosine schedule, learning rate chosen per strategy on a validation split; tokenizer
frozen except in Full FT; LoRA $r{=}4$, $\alpha{=}8$ on attention and FFN; QLoRA additionally
stores the frozen backbone in int8. BitOps weight each MAC by its operand widths.""",
    "b1":
        r"""Fine-tuning strategies on CCT-2 and their cost. 50-shot transfer from a
CIFAR-10-pretrained backbone (89.77\% top-1), mean $\pm$ std over 30 seeds. All rows share the
recipe the device runs: plain SGD without momentum, one sample per update, 10 epochs, lr
$3\times10^{-2}$ cosine to $5\times10^{-4}$, tokenizer frozen except in Full FT; LoRA $r{=}4$,
$\alpha{=}8$ on attention and FFN. A \emph{single} learning rate and epoch budget, selected on
a held-out validation split, are shared by every strategy, as a device that cannot re-tune per
method would require; Sec.~\ref{sec:lr_sensitivity} reports what each strategy reaches at its
own rate. QLoRA additionally stores the frozen backbone in int8. BitOps weight each MAC by its
operand widths.""",
    "b1t":
        r"""Fine-tuning strategies on CCT-2 and their cost. 50-shot transfer from a
CIFAR-10-pretrained backbone (89.77\% top-1), mean $\pm$ std over 30 seeds. All rows run the
recipe the device executes -- plain SGD without momentum, one sample per update, 10 epochs,
cosine decay to $5\times10^{-4}$, tokenizer frozen except in Full FT, LoRA $r{=}4$,
$\alpha{=}8$ on attention and FFN. The learning rate is the one free knob and is selected
\emph{per strategy} on a held-out validation split, so that no row is penalised by another's
optimisation dynamics: $3\times10^{-2}$ for every row except LP ($3\times10^{-1}$ on MNIST,
$10^{-1}$ on EuroSAT), Full FT ($3\times10^{-3}$) and FT-2 on EuroSAT ($10^{-2}$). QLoRA additionally stores the frozen
backbone in int8. BitOps weight each MAC by its operand widths.""",
    "b1f":
        r"""Fine-tuning strategies on CCT-2 and their cost. 50-shot transfer from a
CIFAR-10-pretrained backbone (89.77\% top-1), mean $\pm$ std over 30 seeds. All rows run the
recipe the device executes -- plain SGD without momentum, one sample per update, 10 epochs,
cosine decay to $5\times10^{-4}$, tokenizer frozen except in Full FT, LoRA $r{=}4$,
$\alpha{=}8$ on attention and FFN -- at the shared learning rate $3\times10^{-2}$ that a
held-out validation split selects for every parameter-efficient strategy. Full fine-tuning
does not converge at that rate and is therefore run at its own validation-selected
$3\times10^{-3}$. QLoRA additionally stores the frozen backbone in int8. BitOps weight each
MAC by its operand widths.""",
    "date":
        r"""Fine-tuning strategies on CCT-2 and their cost. 50-shot transfer from a
CIFAR-10-pretrained backbone (89.77\% top-1), mean $\pm$ std over 30 seeds. All rows share the
recipe of~\cite{traindeeploy}: SGD with momentum 0.9, lr $10^{-2}$ cosine to $5\times10^{-4}$,
batch 8, 100 epochs, accuracy averaged over the last five epochs, tokenizer frozen except in
Full FT; LoRA $r{=}4$, $\alpha{=}8$ on attention and FFN; QLoRA additionally stores the frozen
backbone in int8. BitOps weight each MAC by its operand widths.""",
    "sgd":
        r"""Fine-tuning strategies on CCT-2 and their cost. 50-shot transfer from a
CIFAR-10-pretrained backbone (89.77\% top-1), mean $\pm$ std over 30 seeds. All rows share one
recipe: momentum-free SGD, lr chosen on a validation split, cosine to $5\times10^{-4}$, batch
8, 50 epochs, tokenizer frozen except in Full FT; LoRA $r{=}4$, $\alpha{=}8$ on attention and
FFN, the configuration deployed on the device; QLoRA additionally stores the frozen backbone
in int8. BitOps weight each MAC by its operand widths.""",
    100:
        r"""Fine-tuning strategies on CCT-2 and their cost. 50-shot transfer from a
CIFAR-10-pretrained backbone (89.77\% top-1), mean $\pm$ std over 30 seeds. All rows share one
recipe: SGD with momentum 0.9, lr $10^{-2}$ cosine to $5\times10^{-4}$, batch 8, 100 epochs,
tokenizer frozen except in Full FT; LoRA $r{=}16$, $\alpha{=}32$ on attention and FFN, chosen
on a validation split; QLoRA additionally stores the frozen backbone in int8. BitOps weight
each MAC by its operand widths.""",
    25:
        r"""Fine-tuning strategies on CCT-2 and their cost. 50-shot transfer from a
CIFAR-10-pretrained backbone (89.77\% top-1), mean $\pm$ std over 30 seeds. All rows share one
recipe: SGD with momentum 0.9, lr $10^{-2}$ cosine to $5\times10^{-4}$, batch 8, 25 epochs,
tokenizer frozen except in Full FT; LoRA $r{=}16$, $\alpha{=}32$ on attention and FFN, chosen
on a validation split; QLoRA additionally stores the frozen backbone in int8. BitOps weight
each MAC by its operand widths.""",
}

PREAMBLE = r"""\begin{table*}[t]
\centering
\caption{%s}
\label{tab:cct_ft}

\footnotesize
\setlength{\tabcolsep}{5pt}

\begin{tabularx}{\textwidth}{
@{}
l
X
l
>{\centering\arraybackslash}X
>{\centering\arraybackslash}X
c
c
c
c
c
@{}
}
\toprule

\multirow{2}{*}{\textbf{Strategy}} &
\multirow{2}{*}{\textbf{Training Components}} &
\multirow{2}{*}{\textbf{LoRA}} &
\multicolumn{2}{c}{\textbf{Accuracy (50-Shot Transfer)}} &
&
\multicolumn{4}{c}{\textbf{Cost}} \\

\cmidrule(lr){4-5}
\cmidrule(lr){7-10}

& & &
\textbf{CIFAR-10$\to$MNIST} &
\textbf{CIFAR-10$\to$EuroSAT} &
&
\makecell{\textbf{FLOP/step}\\(M)} &
\makecell{\textbf{BitOps}\\(G)} &
\makecell{\textbf{Train. Param.}\\(MB)} &
\makecell{\textbf{Param Mem.}\\(MB)} \\

\midrule"""

EPILOGUE = r"""\bottomrule
\end{tabularx}
\end{table*}"""


def paper_rows(epochs = 100):
    """The reported rows, all eight strategies on one recipe.

    epochs=100: the DATE'26 recipe for FT/LP/Full plus the same recipe at rank 16 for LoRA.
    epochs=25:  everything re-run at the 25-epoch budget the validation sweep prefers.
    """
    g = defaultdict(list)
    # sec. 13.z17: the same batch-1 recipe with the learning rate selected per strategy on the
    # validation split (results/b1_best_lr.json). Only three of the sixteen cells move off the
    # shared 3e-2, so `edge_b1` still supplies the rest.
    #   b1t  every strategy at its own rate
    #   b1f  only Full FT at its own rate, every other row left on the shared 3e-2
    tuned = {("mnist", "full"), ("eurosat", "full"), ("mnist", "lp"), ("eurosat", "lp"), ("eurosat", "ft2")}
    if epochs == "b1f":
        tuned = {k for k in tuned if k[1] == "full"}
    for r in runs():
        if epochs in ("b1t", "b1f"):
            key = (r["dataset"], r["strategy"])
            src = "b1_tuned" if key in tuned else "edge_b1"
            if r["experiment"] == src:
                g[key].append(r["acc"])
        elif epochs == "b1":
            if r["experiment"] == "edge_b1":
                g[(r["dataset"], r["strategy"])].append(r["acc"])
        elif epochs == "date":
            if r["experiment"] == "date26":
                g[(r["dataset"], r["strategy"])].append(r["acc"])
        elif epochs == "sgd":
            # rank 4 is the deployed configuration; FT/LP/Full carry no adapters, so their
            # runs are rank-independent and come from the same sweep
            if r["experiment"] == "edge_sgd_r4" or (r["experiment"] == "edge_sgd"
                                                    and r["strategy"] in ("full", "lp", "ft1", "ft2")):
                g[(r["dataset"], r["strategy"])].append(r["acc"])
        elif epochs == "adamw":
            if r["experiment"] == "adamw_tuned":
                g[(r["dataset"], r["strategy"])].append(r["acc"])
        elif epochs == 25:
            if r["experiment"] == "date26_e25":
                g[(r["dataset"], r["strategy"])].append(r["acc"])
        elif r["experiment"] == "date26" and r["strategy"] in ("full", "lp", "ft1", "ft2"):
            g[(r["dataset"], r["strategy"])].append(r["acc"])
        elif r["experiment"] == "date26_rank" and r["lora_r"] == "16":
            g[(r["dataset"], r["strategy"])].append(r["acc"])
    return g


def latex(out = None, epochs = "date"):
    """Write the paper's ablation table to results/tab_cct_ft*.tex (and print it).

    epochs: 100 or 25 (one shared SGD recipe, LoRA rank 16) or "adamw" (50 epochs, the
    learning rate tuned per strategy, LoRA rank 4).
    """
    g = paper_rows(epochs)
    cost = COST_R16 if epochs in (100, 25) else COST_R4
    best = {d: max(ORDER, key = lambda s: stat(g[(d, s)])[0]) for d in ("mnist", "eurosat")}

    def acc(d, s):
        m, sd = stat(g[(d, s)])
        body = f"{m:.2f} \\pm {sd:.2f}"
        return f"$\\mathbf{{{body}}}$" if best[d] == s else f"${body}$"

    lines = [PREAMBLE % CAPTION[epochs]]
    for s in ORDER:
        f, bo, tp, pm = cost[s]
        tick = "\\ding{51}" if "lora" in s else "\\ding{55}"
        mem = "\\textcolor{red}{%.2f}" % pm if s.startswith("qlora") else f"{pm:.2f}"
        if s in ("lora1", "lora2", "qlora1", "qlora2"):
            lines.append("\\rowcolor{gray!%d}" % (25 if s.startswith("q") else 10))
        lines.append("\n".join([
            f"{LABEL[s]} &", f"{COMPONENTS[s]} &", f"{tick} &", f"{acc('mnist', s)} &", f"{acc('eurosat', s)} &", "&",
            f"{f:.1f} &", f"{bo:.1f} &", f"{tp:.3f} &", f"{mem} \\\\"
        ]))
        if s == "full":
            lines.append("\\midrule")
    lines.append(EPILOGUE)
    tex = "\n\n".join(lines) + "\n"

    tag = "" if epochs == "date" else {"b1t": "_b1_tuned", "b1f": "_b1_fullonly"}.get(epochs) or \
        f"_{epochs}" if isinstance(epochs, str) else \
        ("_mom100" if epochs == 100 else f"_e{epochs}")
    path = Path(out) if out else HERE / f"results/tab_cct_ft{tag}.tex"
    path.write_text(tex)
    print(tex)
    print(f"%% written to {path}", file = sys.stderr)


def shots():
    rs = [r for r in runs() if r["experiment"] == "shots"]
    g = group(rs, "dataset", "strategy", "shots")
    shot_vals = sorted({int(r["shots"]) for r in rs})
    for d in ("mnist", "eurosat"):
        print(f"\n### shots sweep — {d} (lr re-tuned on validation for every cell)")
        print("| strategy | " + " | ".join(f"{s}-shot" for s in shot_vals) + " |")
        print("|---" * (len(shot_vals) + 1) + "|")
        for st in ORDER:
            cells = []
            for s in shot_vals:
                v = g.get((d, st, str(s)))
                cells.append(f"{stat(v)[0]:.2f} ± {stat(v)[1]:.2f}" if v else "-")
            if any(c != "-" for c in cells):
                print(f"| {LABEL[st]} | " + " | ".join(cells) + " |")


def tune():
    rs = [r for r in runs() if r["experiment"] == "lr_x_epochs"]
    g = group(rs, "dataset", "strategy", "shots")
    cfg = {(r["dataset"], r["strategy"], r["shots"]): (r["lr"], r["epochs"]) for r in rs}
    shot_vals = sorted({int(r["shots"]) for r in rs})
    for d in ("mnist", "eurosat"):
        print(f"\n### (lr, epochs) tuned jointly per cell — {d}")
        print("| strategy | " + " | ".join(f"{s}-shot" for s in shot_vals) + " |")
        print("|---" * (len(shot_vals) + 1) + "|")
        for st in ORDER:
            cells = []
            for s in shot_vals:
                v = g.get((d, st, str(s)))
                if v:
                    c = cfg[(d, st, str(s))]
                    cells.append(f"{stat(v)[0]:.2f} ± {stat(v)[1]:.2f} ({c[0]}, {c[1]}e)")
                else:
                    cells.append("-")
            if any(c != "-" for c in cells):
                print(f"| {LABEL[st]} | " + " | ".join(cells) + " |")


def alpha():
    rs = [r for r in runs() if r["experiment"].startswith("date26_alpha")]
    g = group(rs, "dataset", "strategy", "lora_alpha")
    alphas = sorted({int(r["lora_alpha"]) for r in rs if r["lora_alpha"]})
    print("\n### LoRA alpha under the DATE'26 protocol (rank 4 throughout)")
    print("| | " + " | ".join(f"alpha={a}" for a in alphas) + " |")
    print("|---" * (len(alphas) + 1) + "|")
    for d in ("mnist", "eurosat"):
        for st in ("lora1", "lora2"):
            cells = []
            for a in alphas:
                v = g.get((d, st, str(a)))
                cells.append(f"{stat(v)[0]:.2f} ± {stat(v)[1]:.2f}" if v else "-")
            print(f"| {d} {LABEL[st]} | " + " | ".join(cells) + " |")


def shared_lr():
    rows = [r for r in csv.DictReader(open(SWEEPS)) if r["sweep"] == "lr_val"]
    g = {(r["dataset"], r["strategy"], r["lr"]): float(r["mean"]) for r in rows}
    lrs = sorted({float(r["lr"]) for r in rows})
    sts = [s for s in ORDER if s != "full"]
    for d in ("mnist", "eurosat"):
        print(f"\n### one shared learning rate, 50 shots, validation — {d}")
        print("| lr | " + " | ".join(LABEL[s] for s in sts) + " | winner |")
        print("|---" * (len(sts) + 2) + "|")
        for lr in lrs:
            vals = {s: g.get((d, s, repr(lr) if lr != int(lr) else str(lr))) for s in sts}
            vals = {s: (v if v is not None else g.get((d, s, f"{lr:g}"))) for s, v in vals.items()}
            have = {s: v for s, v in vals.items() if v is not None}
            if len(have) < len(sts) - 2:
                continue
            w = max(have, key = have.get)
            cells = [f"{vals[s]:.1f}" if vals[s] is not None else "-" for s in sts]
            print(f"| {lr:g} | " + " | ".join(cells) + f" | **{LABEL[w]}** ({have[w]:.1f}) |")


def cost():
    for name, c in (("rank 4", COST_R4), ("rank 16", COST_R16)):
        print(f"\n### cost columns, LoRA {name} (cost_table.py + bitops.py)")
        print("| strategy | FLOP/step (M) | BitOps (G) | Train. Param. (MB) | Param Mem. (MB) |")
        print("|---|---:|---:|---:|---:|")
        for s in ORDER:
            f, bo, tp, pm = c[s]
            print(f"| {LABEL[s]} | {f:.1f} | {bo:.1f} | {tp:.3f} | {pm:.3f} |")


def latex25(out = None):
    latex(out, epochs = 25)


def latex_adamw(out = None):
    latex(out, epochs = "adamw")


def latex_sgd(out = None):
    latex(out, epochs = "sgd")


def latex_date(out = None):
    """The DATE'26 recipe exactly, at the deployed rank 4."""
    latex(out, epochs = "date")


def latex_b1(out = None):
    """Batch 1 -- the single-sample update the board performs, one shared learning rate."""
    latex(out, epochs = "b1")


def latex_b1_tuned(out = None):
    """The same recipe with the learning rate selected per strategy on validation."""
    latex(out, epochs = "b1t")


def latex_b1_fullonly(out = None):
    """The same recipe, shared rate, except Full FT which gets its own."""
    latex(out, epochs = "b1f")


TABLES = {
    "main": main_tables,
    "latex": latex,
    "latex25": latex25,
    "latex_adamw": latex_adamw,
    "latex_sgd": latex_sgd,
    "latex_date": latex_date,
    "latex_b1": latex_b1,
    "latex_b1_tuned": latex_b1_tuned,
    "latex_b1_fullonly": latex_b1_fullonly,
    "latex_mom": lambda out = None: latex(out, 100),
    "shots": shots,
    "tune": tune,
    "alpha": alpha,
    "shared_lr": shared_lr,
    "cost": cost
}

if __name__ == "__main__":
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    for name in (args or TABLES):
        if name == "latex":
            latex(out)
        elif name == "latex_mom":
            latex(out, epochs = 100)
        elif name == "latex25":
            latex(out, epochs = 25)
        elif name == "latex_adamw":
            latex(out, epochs = "adamw")
        elif name == "latex_sgd":
            latex(out, epochs = "sgd")
        elif name == "latex_date":
            latex(out, epochs = "date")
        elif name == "latex_b1":
            latex(out, epochs = "b1")
        elif name == "latex_b1_tuned":
            latex(out, epochs = "b1t")
        elif name == "latex_b1_fullonly":
            latex(out, epochs = "b1f")
        else:
            TABLES[name]()
