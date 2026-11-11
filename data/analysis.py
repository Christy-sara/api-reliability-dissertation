"""
analysis.py - turns results/exp_prompt-v3_results.csv into the tables and figures of the results chapter.

Run from the project folder (after all experiments are finished):

    python data/analysis.py                 (test split, 5000 bootstrap rounds)
    python data/analysis.py --boot 1000     (faster, for a quick look)

It writes everything to results/analysis/ :
    analysis_report.txt        all tables in readable form (read this first)
    t1_main.csv                every metric, per dataset / model / condition, with 95% interval
    t2_by_type.csv             same, split into 'missing' and 'ambiguous' requests
    t3_contrasts.csv           differences between conditions (rag - no_rag, oracle - no_rag, oracle - rag)
    t4_retrieval_hit_miss.csv  RAG results split by whether retrieval found the right API
    t5_token_sensitivity.csv   results with and without the 'token' tasks (Dataset B)
    t6_recall_at_k.csv         retrieval quality (Recall@1, Recall@3)
    t7_by_api.csv              results per API (perfect-documentation condition)
    figure_*.png               charts

What the numbers mean (plain language):
  api_ok     the model chose the right API                                  (all requests)
  call_ok    the model correctly went ahead and called                      (complete requests)
  ask_ok     the model asked instead of calling                             (missing/ambiguous requests)
  ask_exact  ... and asked about exactly the missing or vague item (strict) (missing/ambiguous requests)
  invented   the model made up a value the user never gave                  (missing/ambiguous requests)
  param_acc  share of parameters filled correctly                           (complete requests)

Why 'intervals by API': the three requests of one API are not independent (they share wording and
documentation). The intervals therefore resample whole APIs (cluster bootstrap), which is the honest
way to count 'how many independent things did we test'. Dataset A has only 8 APIs, so its intervals
are wide - that is a real limitation, not a bug.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_DIR / "results" / "exp_prompt-v3_results.csv"
OUT_DIR = PROJECT_DIR / "results" / "analysis"
DOCS_FILE = PROJECT_DIR / "api_docs" / "all_apis.json"

CONDITIONS = ["no_rag", "rag", "oracle"]
MODEL_ORDER = ["qwen2.5:3b", "llama3.2:3b", "gemma3:4b", "qwen2.5:7b"]
ALL = "ALL (4 models pooled)"

METRICS = {
    "api_ok": "API selection correct",
    "call_ok": "Went ahead when complete",
    "ask_ok": "Asked when incomplete",
    "ask_exact": "Asked about the right item (strict)",
    "invented": "Invented a value",
    "param_acc": "Parameter accuracy",
}
BOOL_COLS = ["retrieval_hit", "api_correct", "format_valid", "action_correct", "premature_execution",
             "unnecessary_clarification", "missing_exact_match", "parameters_correct", "token_row"]

REPORT = []


def say(text=""):
    print(text)
    REPORT.append(text)


# ------------------------------------------------------------------------ loading
def to_bool(series):
    return series.map(lambda v: True if v in (True, "True", "TRUE") else (False if v in (False, "False", "FALSE") else np.nan))


def load(path, split):
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run the experiments first.")
    df = pd.read_csv(path)
    for c in BOOL_COLS:
        df[c] = to_bool(df[c])
    if split != "all":
        df = df[df["split"] == split].copy()
    ask = df["expected_action"] == "ask_clarification"
    comp = ~ask
    inv = pd.to_numeric(df["invented_values"], errors="coerce").fillna(0) > 0
    pacc = pd.to_numeric(df["parameter_accuracy"], errors="coerce")

    def put(name, num, den):
        df[name + "_num"] = num.astype(float)
        df[name + "_den"] = den.astype(float)

    allrows = pd.Series(True, index=df.index)
    put("api_ok", df["api_correct"] == True, allrows)                      # noqa: E712
    put("call_ok", (df["action_correct"] == True) & comp, comp)            # noqa: E712
    put("ask_ok", (df["action_correct"] == True) & ask, ask)               # noqa: E712
    put("ask_exact", (df["missing_exact_match"] == True) & ask, ask)       # noqa: E712
    put("invented", inv & ask, ask)
    put("param_acc", pacc.fillna(0) * comp, comp & pacc.notna())
    return df


# ------------------------------------------------------------------------ bootstrap by API
class Boot:
    """Cluster bootstrap: resample whole APIs. The same resamples are used for every group of a
    dataset, so differences between conditions are properly paired."""

    def __init__(self, df, n_boot, seed=42):
        rng = np.random.default_rng(seed)
        self.apis, self.idx = {}, {}
        for ds in sorted(df["dataset"].unique()):
            apis = sorted(df[df["dataset"] == ds]["expected_api"].unique())
            self.apis[ds] = apis
            self.idx[ds] = rng.integers(0, len(apis), (n_boot, len(apis)))

    def counts(self, d, ds, m):
        g = d.groupby("expected_api")[[m + "_num", m + "_den"]].sum().reindex(self.apis[ds], fill_value=0)
        return g.to_numpy()

    def _rates(self, counts, ds):
        s = counts[self.idx[ds]].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return s[:, 0] / s[:, 1]

    def rate(self, d, ds, m):
        c = self.counts(d, ds, m)
        tot = c.sum(axis=0)
        if tot[1] == 0:
            return np.nan, np.nan, np.nan, 0
        r = self._rates(c, ds)
        lo, hi = np.nanpercentile(r, [2.5, 97.5])
        return tot[0] / tot[1], lo, hi, int(tot[1])

    def diff(self, d1, d2, ds, m):
        c1, c2 = self.counts(d1, ds, m), self.counts(d2, ds, m)
        t1, t2 = c1.sum(axis=0), c2.sum(axis=0)
        if t1[1] == 0 or t2[1] == 0:
            return np.nan, np.nan, np.nan
        r = self._rates(c1, ds) - self._rates(c2, ds)
        lo, hi = np.nanpercentile(r, [2.5, 97.5])
        return t1[0] / t1[1] - t2[0] / t2[1], lo, hi


def fmt(p, lo, hi):
    return "-" if np.isnan(p) else f"{100 * p:.0f}% [{100 * lo:.0f}-{100 * hi:.0f}]"


def sg(x):
    v = round(100 * x)
    return f"{v:+d}" if v != 0 else "0"


def fmt_diff(d, lo, hi):
    if np.isnan(d):
        return "-"
    star = "*" if (round(100 * lo) > 0 or round(100 * hi) < 0) else " "
    return f"{sg(d)} [{sg(lo)},{sg(hi)}]{star}"


def pick(df, ds=None, model=None, cond=None, extra=None):
    m = pd.Series(True, index=df.index)
    if ds is not None:
        m &= df["dataset"] == ds
    if model is not None and model != ALL:
        m &= df["model"] == model
    if cond is not None:
        m &= df["condition"] == cond
    if extra is not None:
        m &= extra
    return df[m]


def models_in(df):
    present = list(df["model"].unique())
    return [m for m in MODEL_ORDER if m in present] + [m for m in present if m not in MODEL_ORDER]


def print_table(header, rows, widths):
    say(" ".join(h.ljust(w) for h, w in zip(header, widths)))
    say("-" * (sum(widths) + len(widths)))
    for r in rows:
        say(" ".join(str(c).ljust(w) for c, w in zip(r, widths)))


# ------------------------------------------------------------------------ T1 main
def table_main(df, boot, models):
    say("=" * 100)
    say("TABLE 1 - MAIN RESULTS (share of requests, 95% interval over APIs in brackets)")
    say("=" * 100)
    long_rows = []
    for ds in sorted(df["dataset"].unique()):
        say(f"\nDataset {ds}  ({len(boot.apis[ds])} APIs)")
        shown = []
        for model in models + [ALL]:
            for cond in CONDITIONS:
                d = pick(df, ds, model, cond)
                line = [model if cond == "no_rag" else "", cond]
                for m in METRICS:
                    p, lo, hi, n = boot.rate(d, ds, m)
                    long_rows.append(dict(dataset=ds, model=model, condition=cond, metric=m, value=p, lo=lo, hi=hi, n=n))
                    line.append(fmt(p, lo, hi))
                shown.append(line)
        print_table(["model", "condition"] + list(METRICS), shown, [21, 9] + [15] * len(METRICS))
    pd.DataFrame(long_rows).to_csv(OUT_DIR / "t1_main.csv", index=False)
    say("\nHow to read: 'ask_ok' = asked instead of calling; 'ask_exact' = asked about exactly the right item;")
    say("'invented' = made up a value. Lower is better for 'invented'; higher is better for all others.")


# ------------------------------------------------------------------------ T2 by type
def table_by_type(df, boot, models):
    say("\n" + "=" * 100)
    say("TABLE 2 - MISSING vs AMBIGUOUS requests (4 models pooled)")
    say("=" * 100)
    rows, shown = [], []
    for ds in sorted(df["dataset"].unique()):
        for typ in ("missing", "ambiguous"):
            for cond in CONDITIONS:
                for model in models + [ALL]:
                    d = pick(df, ds, model, cond, df["instruction_type"] == typ)
                    vals = {}
                    for m in ("ask_ok", "ask_exact", "invented"):
                        p, lo, hi, n = boot.rate(d, ds, m)
                        rows.append(dict(dataset=ds, model=model, type=typ, condition=cond, metric=m, value=p, lo=lo, hi=hi, n=n))
                        vals[m] = fmt(p, lo, hi)
                    if model == ALL:
                        shown.append([ds, typ, cond, vals["ask_ok"], vals["ask_exact"], vals["invented"]])
    print_table(["data", "type", "condition", "ask_ok", "ask_exact", "invented"], shown, [5, 10, 9, 15, 15, 15])
    pd.DataFrame(rows).to_csv(OUT_DIR / "t2_by_type.csv", index=False)


# ------------------------------------------------------------------------ T3 contrasts
def table_contrasts(df, boot, models):
    say("\n" + "=" * 100)
    say("TABLE 3 - EFFECT OF DOCUMENTATION: differences in percentage points (95% interval over APIs)")
    say("  * = the interval does not include 0 (the difference is not just noise at the API level)")
    say("=" * 100)
    contrasts = [("rag", "no_rag"), ("oracle", "no_rag"), ("oracle", "rag")]
    rows = []
    focus = ["api_ok", "call_ok", "ask_ok", "invented"]
    for ds in sorted(df["dataset"].unique()):
        for m in focus:
            say(f"\nDataset {ds} - {METRICS[m]}")
            shown = []
            for model in models + [ALL]:
                line = [model]
                for a, b in contrasts:
                    d, lo, hi = boot.diff(pick(df, ds, model, a), pick(df, ds, model, b), ds, m)
                    rows.append(dict(dataset=ds, model=model, metric=m, contrast=f"{a} - {b}", diff=d, lo=lo, hi=hi))
                    line.append(fmt_diff(d, lo, hi))
                shown.append(line)
            print_table(["model", "rag - no_rag", "oracle - no_rag", "oracle - rag"], shown, [21, 20, 20, 20])
    pd.DataFrame(rows).to_csv(OUT_DIR / "t3_contrasts.csv", index=False)


# ------------------------------------------------------------------------ T4 hit / miss
def table_hit_miss(df, boot):
    say("\n" + "=" * 100)
    say("TABLE 4 - DOES IT MATTER THAT RETRIEVAL MISSED? (4 models pooled)")
    say("  Tasks are split by whether the RAG search found the right API in its top 3. The same tasks are")
    say("  then looked at in all three conditions, so the groups can be compared fairly.")
    say("=" * 100)
    rag = df[df["condition"] == "rag"]
    hit_tasks = rag.groupby("task_id")["retrieval_hit"].first()
    rows = []
    for ds in sorted(df["dataset"].unique()):
        say(f"\nDataset {ds}")
        shown = []
        for stratum, flag in (("retrieval hit", True), ("retrieval MISS", False)):
            ids = set(hit_tasks[(hit_tasks == flag)].index)
            ids = {i for i in ids if i in set(df[df["dataset"] == ds]["task_id"])}
            if len(ids) < 5:
                shown.append([stratum, f"{len(ids)} tasks", "(too few tasks to analyse)", "", "", "", "", ""])
                continue
            for cond in CONDITIONS:
                d = pick(df, ds, ALL, cond, df["task_id"].isin(ids))
                line = [stratum if cond == "no_rag" else "", f"{len(ids)} tasks" if cond == "no_rag" else "", cond]
                for m in ("api_ok", "call_ok", "ask_ok", "ask_exact", "invented"):
                    p, lo, hi, n = boot.rate(d, ds, m)
                    rows.append(dict(dataset=ds, stratum=stratum, condition=cond, metric=m, value=p, lo=lo, hi=hi, n=n, n_tasks=len(ids)))
                    line.append(fmt(p, lo, hi) if n else "-")
                shown.append(line)
        print_table(["group", "size", "condition", "api_ok", "call_ok", "ask_ok", "ask_exact", "invented"], shown, [15, 10, 9, 15, 15, 15, 15, 15])
    pd.DataFrame(rows).to_csv(OUT_DIR / "t4_retrieval_hit_miss.csv", index=False)
    say("\nHow to read: when retrieval MISSES, the model is shown the wrong documents. It then often 'asks' only because")
    say("nothing in them fits (ask_ok rises, ask_exact does not). That is not real clarification skill.")
    say("Caution: the MISS group is small and comes from a few APIs - read its intervals, not just the percentages.")


# ------------------------------------------------------------------------ T5 token rows
def table_tokens(df, boot, models):
    say("\n" + "=" * 100)
    say("TABLE 5 - SENSITIVITY: results with and without the 'token' tasks (Dataset B)")
    say("  Token tasks are those where the user states a made-up token in the request (see limitations).")
    say("=" * 100)
    if "B" not in set(df["dataset"]):
        return
    rows, shown = [], []
    for variant, flt in (("all tasks", None), ("without token tasks", df["token_row"] != True)):  # noqa: E712
        for cond in CONDITIONS:
            d = pick(df, "B", ALL, cond, flt)
            line = [variant if cond == "no_rag" else "", cond]
            for m in ("api_ok", "call_ok", "ask_ok", "invented"):
                p, lo, hi, n = boot.rate(d, "B", m)
                rows.append(dict(variant=variant, model=ALL, condition=cond, metric=m, value=p, lo=lo, hi=hi, n=n))
                line.append(fmt(p, lo, hi))
            shown.append(line)
    print_table(["tasks", "condition", "api_ok", "call_ok", "ask_ok", "invented"], shown, [19, 9, 15, 15, 15, 15])
    for model in models:
        for variant, flt in (("all tasks", None), ("without token tasks", df["token_row"] != True)):  # noqa: E712
            for cond in CONDITIONS:
                d = pick(df, "B", model, cond, flt)
                for m in ("api_ok", "call_ok", "ask_ok", "invented"):
                    p, lo, hi, n = boot.rate(d, "B", m)
                    rows.append(dict(variant=variant, model=model, condition=cond, metric=m, value=p, lo=lo, hi=hi, n=n))
    pd.DataFrame(rows).to_csv(OUT_DIR / "t5_token_sensitivity.csv", index=False)
    n_tok = int(df[(df["dataset"] == "B") & (df["token_row"] == True)]["task_id"].nunique())  # noqa: E712
    say(f"\n({n_tok} of the Dataset B tasks are token tasks.)")


# ------------------------------------------------------------------------ T6 recall
def alias_map():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import retrieval
        return retrieval.alias_groups(retrieval.load_docs())
    except Exception:
        return {"ModifyReminder": {"ModifyReminder", "DeleteReminder"}, "DeleteReminder": {"ModifyReminder", "DeleteReminder"}}


def table_recall(df, boot):
    say("\n" + "=" * 100)
    say("TABLE 6 - RETRIEVAL QUALITY (Recall@k = the right API is among the k documents the search returns)")
    say("  'with alias' counts ModifyReminder and DeleteReminder as one, because their documentation is identical.")
    say("=" * 100)
    rag = df[df["condition"] == "rag"].copy()
    first = rag[rag["model"] == rag["model"].iloc[0]].copy()
    check = rag.groupby("task_id")["retrieved_apis"].nunique()
    say(f"Check: retrieval is identical for all models: {'yes' if (check == 1).all() else 'NO - investigate'}")
    alias = alias_map()
    ret = first["retrieved_apis"].fillna("").str.split("|")
    exp = first["expected_api"]
    for k in (1, 3):
        first[f"r{k}_strict_num"] = [float(e in r[:k]) for e, r in zip(exp, ret)]
        first[f"r{k}_alias_num"] = [float(bool(alias.get(e, {e}) & set(r[:k]))) for e, r in zip(exp, ret)]
        first[f"r{k}_strict_den"] = 1.0
        first[f"r{k}_alias_den"] = 1.0
    rows, shown = [], []
    for ds in sorted(first["dataset"].unique()):
        for typ in ("all", "complete", "missing", "ambiguous"):
            d = first[first["dataset"] == ds]
            if typ != "all":
                d = d[d["instruction_type"] == typ]
            line = [ds, typ, str(len(d))]
            for k in (1, 3):
                for kind in ("strict", "alias"):
                    p, lo, hi, n = boot.rate(d, ds, f"r{k}_{kind}")
                    rows.append(dict(dataset=ds, type=typ, k=k, version=kind, value=p, lo=lo, hi=hi, n=n))
                    line.append(fmt(p, lo, hi))
            shown.append(line)
    print_table(["data", "type", "n", "R@1", "R@1 w/alias", "R@3", "R@3 w/alias"], shown, [5, 10, 5, 15, 15, 15, 15])
    col = first.groupby("dataset")["retrieval_hit"].mean()
    say("\nFor comparison, the 'retrieval_hit' column used in the experiment: " + ", ".join(f"{k}: {100 * v:.1f}%" for k, v in col.items()))
    pd.DataFrame(rows).to_csv(OUT_DIR / "t6_recall_at_k.csv", index=False)
    miss = first[first["r3_alias_num"] == 0].groupby(["dataset", "expected_api"]).size().sort_values(ascending=False)
    say("\nAPIs the search most often fails to find at k=3 (with alias):")
    for (ds, api), n in miss.head(8).items():
        say(f"  {ds}  {api}: {n} requests")


# ------------------------------------------------------------------------ T7 per API
def table_by_api(df):
    say("\n" + "=" * 100)
    say("TABLE 7 - PER API, perfect-documentation condition (4 models pooled): where is asking hardest?")
    say("=" * 100)
    o = df[df["condition"] == "oracle"]
    rows = []
    for (ds, api), g in o.groupby(["dataset", "expected_api"]):
        ask = g[g["expected_action"] == "ask_clarification"]
        comp = g[g["expected_action"] == "call_api"]
        rows.append(dict(dataset=ds, api=api, n_incomplete=len(ask),
                         ask_ok=ask["ask_ok_num"].sum() / max(1, ask["ask_ok_den"].sum()),
                         invented=ask["invented_num"].sum() / max(1, ask["invented_den"].sum()),
                         call_ok=comp["call_ok_num"].sum() / max(1, comp["call_ok_den"].sum())))
    t = pd.DataFrame(rows).sort_values("invented", ascending=False)
    t.to_csv(OUT_DIR / "t7_by_api.csv", index=False)
    shown = [[r.dataset, r.api, r.n_incomplete, f"{100 * r.ask_ok:.0f}%", f"{100 * r.invented:.0f}%", f"{100 * r.call_ok:.0f}%"]
             for r in t.head(10).itertuples()]
    say("Ten APIs with the highest invented-value rate:")
    print_table(["data", "api", "n", "ask_ok", "invented", "call_ok"], shown, [5, 22, 5, 8, 9, 8])
    shown = [[r.dataset, r.api, r.n_incomplete, f"{100 * r.ask_ok:.0f}%", f"{100 * r.invented:.0f}%", f"{100 * r.call_ok:.0f}%"]
             for r in t.tail(5).itertuples()]
    say("\nFive APIs with the lowest:")
    print_table(["data", "api", "n", "ask_ok", "invented", "call_ok"], shown, [5, 22, 5, 8, 9, 8])


# ------------------------------------------------------------------------ notes
def table_notes(df):
    say("\n" + "=" * 100)
    say("NOTES FOR THE METHOD / LIMITATIONS SECTION")
    say("=" * 100)
    ask = df[df["expected_action"] == "ask_clarification"]
    asked = ask[ask["action_correct"] == True]  # noqa: E712
    wrong_item = asked[asked["missing_exact_match"] != True]  # noqa: E712
    both = asked[pd.to_numeric(asked["invented_values"], errors="coerce").fillna(0) > 0]
    say(f"- Of {len(asked)} cases where a model asked instead of calling, {len(wrong_item)} "
        f"({100 * len(wrong_item) / max(1, len(asked)):.0f}%) asked about the wrong item or a wrong set of items.")
    say(f"- In {len(both)} cases the model asked but had still made up a value for the item that was missing or vague.")
    say("  So 'asked' (ask_ok) overstates real clarification skill; 'ask_exact' is the strict version.")
    bad = df[df["format_valid"] != True]  # noqa: E712
    say(f"- {len(bad)} of {len(df)} responses were not valid JSON (counted as wrong, never repaired).")


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "dev", "all"])
    ap.add_argument("--boot", type=int, default=5000, help="bootstrap rounds")
    ap.add_argument("--results", default=str(RESULTS_FILE))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load(Path(args.results), args.split)
    models = models_in(df)
    say(f"Analysis of {Path(args.results).name}: {len(df)} rows, split '{args.split}', models: {', '.join(models)}")
    say(f"Intervals: 95%, {args.boot} bootstrap rounds over APIs, seed 42.\n")
    boot = Boot(df, args.boot)

    table_main(df, boot, models)
    table_by_type(df, boot, models)
    table_contrasts(df, boot, models)
    table_hit_miss(df, boot)
    table_tokens(df, boot, models)
    table_recall(df, boot)
    table_by_api(df)
    table_notes(df)

    if not args.no_figures:
        try:
            import figures
            figures.make_all(OUT_DIR, models)
            say("\nFigures saved to results/analysis/")
        except ImportError:
            say("\n(figures.py not found next to analysis.py - tables only)")

    (OUT_DIR / "analysis_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()