"""Generate the tables and figures in the SCAN report and compile the PDF."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from src.data import PROJECT, SPLITS
from run_neural import SEEDS, SPLITS as NEURAL_SPLITS


REPORT = PROJECT / "report"
GENERATED = REPORT / "generated"
LABELS = {
    "simple": "Simple", "jump": "Add Jump", "turn_left": "Turn Left", "length": "Length",
    "around_right": "Around Right", "jump_around_right": "Jump Around Right",
    "opposite_right": "Opposite Right", "right": "Primitive Right",
    "mcd1": "MCD1", "mcd2": "MCD2", "mcd3": "MCD3",
}


def load(path):
    return json.loads(path.read_bytes())


def count(value):
    return f"{value:,}".replace(",", r"\,")


def pct(value):
    return f"{100 * value:.2f}"


def aggregate(values):
    if not values:
        return "--"
    if len(values) == 1:
        return pct(values[0])
    return f"{pct(mean(values))} $\\pm$ {pct(stdev(values))}"


def table(name, layout, headers, rows, caption, label):
    lines = [r"\begin{table}[htbp]", r"\centering\small", rf"\begin{{tabular}}{{{layout}}}",
             r"\toprule", " & ".join(headers) + r"\\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r"\\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
                  rf"\label{{{label}}}", r"\end{table}"])
    (GENERATED / f"{name}.tex").write_text("\n".join(lines) + "\n")


def structural_tables():
    structure = {split: load(PROJECT / "results" / "structural" / split / "metrics.json") for split in SPLITS}
    table("data_table", "lrrrrr", ["Split", "Train", "Unique train", "Test", "Max. train actions", "Max. test"],
          [[LABELS[split], count(info["data"]["train_rows"]), count(info["data"]["unique_train_commands"]),
            count(info["data"]["test_rows"]), info["data"]["train_max_actions"], info["data"]["test_max_actions"]]
           for split, info in structure.items()],
          "Official train and test sizes. Length is measured in action tokens.", "tab:data")
    keys = ("trace", "flat_templates", "without_projection", "induced_sync_grammar", "ngram_retrieval")
    table("structural_table", "lrrrrr",
          ["Split", "Trace", "Flat", "No projection", "Sync. grammar", "TF--IDF"],
          [[LABELS[split], *(pct(info["metrics"][m]["em"]) for m in keys)] for split, info in structure.items()],
          "Full-test exact match (\\%). Flat disables composition and uses only templates. "
          "No projection retains composition and removes subphrase extraction.", "tab:structural")
    return sum(info["data"]["test_rows"] for info in structure.values())


def budget_tables():
    dev = load(PROJECT / "results" / "label_budget.json")["summary"]
    test = load(PROJECT / "results" / "label_budget_test.json")["summary"]
    masked = load(PROJECT / "results" / "masked_infix_dev.json")["summary"]
    rows = []
    for split in ("mcd1", "mcd2", "mcd3"):
        for n in (128, 418):
            scores = {s["policy"]: s for s in test if s["split"] == split and s["labels"] == n}
            values = [f'{pct(scores[m]["mean"])} $\\pm$ {pct(scores[m]["std"])}'
                      for m in ("uniform", "length_matched", "coverage")]
            rows.append([LABELS[split], n, *values, f'{scores["coverage"]["perfect_runs"]}/5'])
    table("label_table", "lrrrrr", ["Split", "Labels", "Uniform", "Same lengths", "Text coverage", "Coverage 100"],
          rows, "Sparse trace learner on MCD test (exact match in \\%). Each cell reports five draws. "
          "The final column counts perfect runs of the text-coverage policy.", "tab:label-budget")

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), sharey=True, layout="constrained")
    for ax, split in zip(axes, ("mcd1", "mcd2", "mcd3")):
        styles = ((dev, "coverage", "#1a7174", "--", "Sparse, coverage"),
                  (dev, "length_matched", "#553879", "-.", "Sparse, same lengths"),
                  (dev, "uniform", "#7d4a36", ":", "Sparse, uniform"),
                  (masked, "uniform", "#1a2e49", "-", "Masked infix, uniform"))
        for records, policy, color, style, label in styles:
            selected = sorted((s for s in records if s["split"] == split and s["policy"] == policy),
                              key=lambda s: s["labels"])
            x = [r["labels"] for r in selected]
            avg = np.array([100 * r["mean"] for r in selected])
            std = np.array([100 * r["std"] for r in selected])
            ax.plot(x, avg, marker="o", markersize=3, color=color, linestyle=style, label=label)
            ax.fill_between(x, np.clip(avg - std, 0, 100), np.clip(avg + std, 0, 100), color=color, alpha=.09)
        ax.set_title(LABELS[split])
        ax.set_xscale("log")
        ax.set_xticks([32, 128, 418, 836], labels=["32", "128", "418", "836"])
        ax.set_ylim(-3, 104)
        ax.set_xlabel("Labelled pairs")
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Development EM (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(GENERATED / "label_budget.pdf")
    plt.close(fig)


def nqg_table():
    cases = [load(p) for p in sorted((PROJECT / "results" / "nqg_matched").glob("*/metrics.json"))]
    csl_cases = [load(p) for p in sorted((PROJECT / "results" / "csl_matched").glob("*/metrics.json"))]
    csl = {(r["split"], r["policy"], r["labels"], r["seed"]): r for r in csl_cases}
    records = load(PROJECT / "results" / "masked_infix_test.json")["runs"]
    masked = {(r["split"], r["policy"], r["labels"], r["seed"]): r for r in records}
    policies = {"coverage": "Text coverage", "length_matched": "Same lengths", "uniform": "Uniform"}
    rows = []
    for policy, budget in (("uniform", 64), ("uniform", 128), ("length_matched", 128),
                           ("coverage", 128), ("coverage", 418), ("uniform", 418)):
        for split in ("mcd1", "mcd2", "mcd3"):
            selected = [r for r in cases if (r["split"], r["policy"], r["labels"]) == (split, policy, budget)]
            seeds = {row["seed"] for row in selected}
            expected = {42} if (policy, budget) == ("uniform", 418) else set(range(40, 45))
            if expected != seeds or len(seeds) != len(selected):
                raise ValueError(f"Expected matched NQG seeds {sorted(expected)} for {split}/{policy}/{budget}")
            trace = [masked[split, policy, budget, r["seed"]] for r in selected]
            if any(g["train_indices"] != t["train_indices"] for g, t in zip(selected, trace)):
                raise ValueError(f"Different training rows for {split}/{policy}/{budget}")
            actual = mean(r["exact_match"] for r in trace)
            upper = mean(r["qcfg_oracle_upper_bound_em"] for r in selected)
            hybrid = mean((r["qcfg_oracle_correct"] + r["test_rows"] - r["qcfg_source_covered"]) / r["test_rows"]
                          for r in selected)
            csl_bound = "--"
            if budget <= 128:
                matched_csl = [csl[split, policy, budget, row["seed"]] for row in selected]
                if any(c["train_indices"] != t["train_indices"] for c, t in zip(matched_csl, trace)):
                    raise ValueError(f"Different CSL training rows for {split}/{policy}/{budget}")
                csl_bound = pct(mean(r["csl_bound_correct"] / r["test_rows"] for r in matched_csl))
            rows.append([LABELS[split], budget, policies[policy], len(selected), pct(actual), pct(upper),
                         csl_bound, pct(hybrid)])
    table("qcfg_table", "lrlrrrrr",
          ["Split", "Labels", "Policy", "Runs", "Trace", "NQG bound", "CSL bound", "Hybrid bound"],
          rows, "Exact match (\\%) under identical labelled rows. Trace uses masked infix induction. "
          "Each bound allows perfect ranking. The NQG hybrid also receives a perfect answer "
          "where the induced grammar finds no parse. Seed 42 is the single-run control.", "tab:qcfg")
    return (sum(row["qcfg_induction_seconds"] for row in cases) + sum(row["fit_seconds"] for row in csl_cases)) / 60


def mc2_table():
    result = load(PROJECT / "results" / "mc2_comparison.json")
    rows = [(model, *(f"{score:.1f}" for score in scores))
            for model, scores in result["mc2_published_exact_match_percent"].items()]
    trace = [mean(run["correct"] for run in r["trace"]) / r["test_rows"] for r in result["comparisons"]]
    rows.append(("Trace, 64 uniform pairs", *(f"{100 * score:.1f}" for score in trace)))
    table("mc2_table", "lrrr", ["System", "MCD1", "MCD2", "MCD3"], rows,
          "Exact match (\\%) on the 1,000 released MC\\textsuperscript{2} queries per split. "
          "LLM results use complete MC\\textsuperscript{2} at minimum coverage (\\citealp[Table 3]{xu2025}). "
          "Trace means are over ten uniform draws.", "tab:mc2")


def hybrid_table():
    root = PROJECT / "results"
    pilot = load(root / "nqg_hybrid" / "summary.json")
    folder = root / "nqg_exact_hybrid"
    result = load(folder / "summary.json")
    rows = []
    methods = ("nqg_deterministic", "nqg_ranker", "fallback", "hybrid")
    groups = sorted(result["groups"], key=lambda row: (row["labels"], row["split"]))
    for group in groups:
        split, labels, policy = (group[k] for k in ("split", "labels", "policy"))
        if sorted(group["seeds"]) != [42, 43, 44]:
            raise ValueError(f"Missing exact hybrid seeds for {split}/{labels}/{policy}")
        stats = group["stats"]
        scores = [pct(stats[method]["mean"]) for method in methods]
        scores[-1] += rf' $\pm$ {pct(stats["hybrid"]["sample_sd"])}'
        rows.append((LABELS[split], labels, "Uniform" if policy == "uniform" else "Coverage", *scores))
    table("hybrid_table", "lrlrrrr", ["Split", "Pairs", "Selection", "NQG", "Ranked NQG", "Free decode", "Hybrid"], rows,
          "Mean test exact match (\\%) over three matched seeds. The hybrid column adds the sample standard "
          "deviation. Ranked NQG uses exact Viterbi with learned rule weights. Free decode uses the Transformer alone.",
          "tab:hybrid")
    new = [r for r in result["runs"] if r["fallback_kind"] == "new_fit"]
    new_wall = sum(load(folder / row["case"] / "training.json")["fit_wall_seconds"] for row in new)
    return len(pilot["runs"]) + len(new), (pilot["fit_wall_seconds"] + new_wall) / 60


def pointer_dir(variant, split, seed):
    return PROJECT / "results" / "pointer" / variant / split / f"seed-{seed}"


def direct_scores(family, split):
    return [load(path)["accuracy"] for path in sorted(
        (PROJECT / "results" / family / split).glob("seed-*/test/metrics.json"))]


def neural_tables():
    rows = []
    for split in NEURAL_SPLITS:
        pointer = [load(pointer_dir("aligned", split, seed) / "metrics.json")["metrics"] for seed in SEEDS]
        em = [aggregate([r[name]["exact_match"] for r in pointer]) for name in ("compiled", "given_length", "free")]
        direct = direct_scores("transformer", split)
        if not direct:
            raise ValueError(f"No Transformer prediction for {split}")
        longer = direct_scores("transformer_budget", split)
        if split in ("simple", "mcd2") and not longer:
            raise ValueError(f"The 30-epoch control is missing for {split}")
        rows.append([LABELS[split], *em, aggregate(direct), aggregate(longer)])
    table("neural_table", "lrrrrr",
          ["Split", "Compiled", "Length only", "Free", "Transformer 9", "Transformer 30"],
          rows, "Neural test exact match (\\%). The pointer model uses three seeds. "
          "The nine-epoch direct Transformer has three seeds on MCD2 and one elsewhere. "
          "The longer runs use seed 42. The length hint comes from the compiler.", "tab:neural")

    rows = []
    for split in ("length", "mcd1", "mcd2", "mcd3"):
        derived, unsupervised = [[load(pointer_dir(variant, split, seed) / "metrics.json")["metrics"]["free"]
                                  for seed in SEEDS] for variant in ("aligned", "no_alignment")]
        rows.append([LABELS[split], aggregate([r["exact_match"] for r in derived]),
                     aggregate([r["exact_match"] for r in unsupervised]),
                     aggregate([r["length_correct"] / r["rows"] for r in derived]),
                     aggregate([r["length_correct"] / r["rows"] for r in unsupervised])])
    table("alignment_table", "lrrrr",
          ["Split", "EM, aligned", "EM, no alignment", "Length, aligned", "Length, no alignment"],
          rows, "Mean and sample standard deviation (\\%) over three matched seeds in free decoding. "
          "Both variants use free validation EM for checkpoint selection.", "tab:alignment")

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6), sharey=True, layout="constrained")
    for ax, split in zip(axes, ("simple", "length", "mcd2")):
        for variant, color, linestyle, label in (("aligned", "#1a7174", "-", "Aligned pointer"),
                                                 ("no_alignment", "#1a7174", "--", "No alignment")):
            path = pointer_dir(variant, split, 42) / "training.json"
            if not path.exists():
                continue
            history = load(path)["history"]
            ax.plot([row["epoch"] for row in history],
                    [100 * row["validation"]["free"]["exact_match"] for row in history],
                    color=color, linestyle=linestyle, label=label)
        ax.set_title(LABELS[split])
        ax.set_xlabel("Epoch")
        ax.set_ylim(-3, 104)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Validation EM (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(GENERATED / "validation.pdf")
    plt.close(fig)


def scope_table():
    records = load(PROJECT / "results" / "scope" / "metrics.json")
    rows = []
    for side in ("left", "right"):
        worlds = [w for w in records if w["generator_scope"] == side]
        depth_rows = [w["by_depth"][str(depth)] for depth in (4, 5, 6) for w in worlds]
        total = sum(r["rows"] for r in depth_rows)
        neural = [load(PROJECT / "results" / "scope_transformer" / str(w["seed"]) / "test" / "metrics.json")
                  for w in worlds]
        if sum(r["rows"] for r in neural) != total:
            raise ValueError(f"Scope baseline test size mismatch for {side}")
        rows.append([side.capitalize(), len(worlds), count(total), pct(sum(r["correct"] for r in depth_rows) / total),
                     pct(sum(r["fixed_right_correct"] for r in depth_rows) / total),
                     pct(sum(r["correct"] for r in neural) / total)])
    table("scope_table", "lrrrrr", ["Generator fold", "Worlds", "Test rows", "Learned scope", "Fixed right",
                                    "Transformer"],
          rows, "Exact match (\\%) on unseen depths 4--6, combined within each association. "
          "The fixed-right control and learned scope share a lexical map and composition rules. "
          "The Transformer is fitted separately in every world.", "tab:scope")


def training_total():
    pointer = [load(p)["wall_seconds"] / 60 for p in (PROJECT / "results" / "pointer").rglob("training.json")]
    direct = [load(p)["minutes"] for family in ("transformer", "transformer_budget", "scope_transformer")
              for p in (PROJECT / "results" / family).rglob("metrics.json") if p.parent.name in ("train", "fit")]
    return len(pointer) + len(direct), sum(pointer) + sum(direct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", help="public URL of the published version of this code")
    parser.add_argument("--tectonic", type=Path, default=Path("tectonic"))
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Serif", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    GENERATED.mkdir(parents=True, exist_ok=True)
    scored = structural_tables()
    budget_tables()
    grammar_minutes = nqg_table()
    mc2_table()
    hybrid_runs, hybrid_minutes = hybrid_table()
    neural_tables()
    scope_table()
    n, minutes = training_total()
    location = (r"The accompanying package contains the \href{../src/trace.py}{transducer source} "
                r"and \href{../README.md}{reproduction instructions}.")
    if args.repository:
        if not re.fullmatch(r"https://[A-Za-z0-9._~:/@%-]+", args.repository):
            raise ValueError("Provide the URL of the published project version")
        location = rf"The code and reproduction records are available at \url{{{args.repository}}}."
    (GENERATED / "numbers.tex").write_text(
        rf"\newcommand{{\ScoredRows}}{{{count(scored)}}}" "\n"
        rf"\newcommand{{\NeuralRuns}}{{{n + hybrid_runs}}}" "\n"
        rf"\newcommand{{\TrainMinutes}}{{{minutes + hybrid_minutes:.1f}}}" "\n"
        rf"\newcommand{{\GrammarMinutes}}{{{grammar_minutes:.1f}}}" "\n"
        rf"\newcommand{{\CombinedMinutes}}{{{minutes + hybrid_minutes + grammar_minutes:.1f}}}" "\n"
        rf"\newcommand{{\CodeLocation}}{{{location}}}" "\n"
    )
    if not args.tables_only:
        subprocess.run([str(args.tectonic), "--untrusted", "report.tex"], cwd=REPORT, check=True)


if __name__ == "__main__":
    main()
