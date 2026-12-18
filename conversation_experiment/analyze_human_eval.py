"""Compare the human clip annotations with the emotions predicted by the LLM pipeline.

    python analyze_human_eval.py [--db experiment.db] [--recordings recordings]
                                 [--annotations recordings/annotations.json] [--out analysis/human_eval]

Pairs (human label of a clip) with the pipeline label of the same turn:

* user_detector   human label of the *user* clip   vs  LLM recognition of the user's emotion
* robot_detector  human label of the *robot* clip  vs  LLM recognition of the robot reply text
* target          human label of the *robot* clip  vs  target emotion the LLM chose for the robot
                  (explicit_target condition only): "did the robot express the emotion it was meant to?"

Several annotators are reduced to a majority vote (ties are dropped); each annotator is also reported separately.
Writes report.md, pairs.csv, metrics.csv and confusion-matrix figures to ``--out``.
Also writes ``fig6_emotion_timelines.png`` for human-evaluated sessions 13-16.
"""

import argparse
import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    from tagset import EMOTIONS
else:
    from .tagset import EMOTIONS

COMPARISONS = {
    "user_detector": ("user", "user_emotion", "Human (user clip) vs LLM user-emotion recogniser"),
    "robot_detector": ("robot", "robot_emotion", "Human (robot clip) vs LLM robot-reply recogniser"),
    "target": ("robot", "target_emotion", "Human (robot clip) vs LLM target emotion"),
}


def load_llm_labels(db: Path) -> pd.DataFrame:
    """One row per (session_id, turn_id) with the three LLM labels (latest successful gpt run)."""
    con = sqlite3.connect(db)
    q = """
    SELECT t.session_id, t.turn_id, s.condition, s.modality,
      (SELECT detected_emotion FROM emotion_detections d WHERE d.turn_id=t.turn_id AND d.detector_type='user'
         AND d.success_status='success' ORDER BY d.created_at DESC LIMIT 1) AS user_emotion,
      (SELECT detected_emotion FROM emotion_detections d WHERE d.turn_id=t.turn_id AND d.detector_type='robot_response'
         AND d.success_status='success' ORDER BY d.created_at DESC LIMIT 1) AS robot_emotion,
      (SELECT target_emotion FROM target_emotions g WHERE g.turn_id=t.turn_id
         AND g.success_status='success' ORDER BY g.created_at DESC LIMIT 1) AS target_emotion
    FROM conversation_turns t JOIN experiment_sessions s USING (session_id)"""
    df = pd.read_sql(q, con)
    segs = pd.read_sql("SELECT session_id, turn_id, speaker, sequence FROM turn_segments", con)
    con.close()
    return segs.merge(df, on=["session_id", "turn_id"], how="left")


def build_pairs(db: Path, recordings: Path, annotations: Path) -> pd.DataFrame:
    ann = json.loads(annotations.read_text())
    llm = load_llm_labels(db)
    rows = []
    for folder in sorted(p for p in recordings.iterdir() if (p / "clips" / "clips.csv").exists()):
        sid_file = folder / "session_id.txt"
        if not sid_file.exists():
            continue
        sid = sid_file.read_text().strip()
        with (folder / "clips" / "clips.csv").open(newline="", encoding="utf-8") as fh:
            clips = list(csv.DictReader(fh))
        for c in clips:
            labels = {a: s[folder.name][c["file"]]["emotion"]
                      for a, s in ann.items() if c["file"] in s.get(folder.name, {})}
            if not labels:
                continue
            m = llm[(llm.session_id == sid) & (llm.sequence == int(c["sequence"])) & (llm.speaker == c["speaker"])]
            m = m.iloc[0] if len(m) else None
            for annotator, emo in labels.items():
                rows.append({
                    "folder": folder.name, "session_id": sid, "sequence": int(c["sequence"]),
                    "speaker": c["speaker"], "text": c["text"], "annotator": annotator, "human": emo,
                    "condition": None if m is None else m["condition"],
                    "modality": None if m is None else m["modality"],
                    "user_emotion": None if m is None else m["user_emotion"],
                    "robot_emotion": None if m is None else m["robot_emotion"],
                    "target_emotion": None if m is None else m["target_emotion"],
                })
    return pd.DataFrame(rows)


def majority(pairs: pd.DataFrame) -> pd.DataFrame:
    """Collapse annotators to one label per clip (strict plurality; ties dropped)."""
    out = []
    for (f, seq), g in pairs.groupby(["folder", "sequence"]):
        top = Counter(g["human"]).most_common()
        if len(top) > 1 and top[0][1] == top[1][1]:
            continue
        r = g.iloc[0].copy()
        r["human"], r["annotator"] = top[0][0], f"majority(n={len(g)})"
        out.append(r)
    return pd.DataFrame(out)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def kappa(a, b) -> float:
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[e] * cb[e] for e in set(ca) | set(cb)) / n**2
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def macro_f1(h, p) -> float:
    f1s = []
    for e in set(h) | set(p):
        tp = sum(x == e and y == e for x, y in zip(h, p))
        fp = sum(x != e and y == e for x, y in zip(h, p))
        fn = sum(x == e and y != e for x, y in zip(h, p))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else float("nan")


def metrics(h, p) -> dict:
    n = len(h)
    k = sum(x == y for x, y in zip(h, p))
    lo, hi = wilson(k, n)
    nn = sum((x == "Neutral") == (y == "Neutral") for x, y in zip(h, p))
    return {"n": n, "accuracy": k / n if n else float("nan"), "ci95_low": lo, "ci95_high": hi,
            "cohen_kappa": kappa(h, p), "macro_f1": macro_f1(h, p),
            "neutral_vs_emotional_agreement": nn / n if n else float("nan")}


def confusion(h, p) -> pd.DataFrame:
    cm = pd.DataFrame(0, index=list(EMOTIONS), columns=list(EMOTIONS))
    for x, y in zip(h, p):
        cm.loc[x, y] += 1
    return cm


def plot_confusions(cms: dict, out: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, axes = plt.subplots(1, len(cms), figsize=(5.6 * len(cms), 5), squeeze=False)
    for ax, (name, cm) in zip(axes[0], cms.items()):
        ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=45, ha="right")
        ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
        ax.set_xlabel("LLM prediction"), ax.set_ylabel("Human label"), ax.set_title(name, fontsize=10)
        for i in range(len(EMOTIONS)):
            for j in range(len(EMOTIONS)):
                if cm.values[i, j]:
                    ax.text(j, i, cm.values[i, j], ha="center", va="center",
                            color="white" if cm.values[i, j] > cm.values.max() / 2 else "black")
    fig.tight_layout()
    path = out / "confusion_matrices.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def load_timeline_metadata(db: Path, recordings: Path) -> dict[int, tuple[str, str, str]]:
    session_scenarios = {13: "Joy", 14: "Neutral", 15: "Disgust", 16: "Surprise"}
    metadata = {}
    con = sqlite3.connect(db)
    try:
        columns = {row[1] for row in con.execute("PRAGMA table_info(experiment_sessions)")}
        scenario_column = "scenario_emotion" if "scenario_emotion" in columns else "NULL"
        for number, fallback_scenario in session_scenarios.items():
            sid_file = recordings / str(number) / "session_id.txt"
            scenario, condition, modality = fallback_scenario, "Unknown", "Unknown"
            if sid_file.is_file():
                session_id = sid_file.read_text(encoding="utf-8").strip()
                if not session_id:
                    raise SystemExit(f"Recording session {number} has an empty session ID: {sid_file}")
                row = con.execute(
                    f"SELECT {scenario_column}, condition, modality FROM experiment_sessions "
                    "WHERE session_id = ?", (session_id,)
                ).fetchone()
                if row is None:
                    raise SystemExit(f"Recording session {number} is not present in the database: {session_id}")
                scenario = row[0] or fallback_scenario
                condition = {"explicit_target": "Explicit", "baseline": "Implicit"}.get(
                    row[1], row[1] or "Unknown")
                modality = (row[2] or "Unknown").title()
            metadata[number] = (scenario, condition, modality)
    finally:
        con.close()
    return metadata


def plot_timelines(pairs: pd.DataFrame, out: Path,
                   session_metadata: dict[int, tuple[str, str, str]]) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    session_numbers = (13, 14, 15, 16)
    fig, axes = plt.subplots(len(session_numbers), 1, figsize=(10, 2.6 * len(session_numbers)),
                             squeeze=False)
    y = {emotion: i for i, emotion in enumerate(EMOTIONS)}
    series = [
        ("user_emotion", "user", "o", "User LLM", -0.18, "#1f77b4"),
        ("target_emotion", "robot", "s", "Target LLM", -0.06, "#ff7f0e"),
        ("robot_emotion", "robot", "^", "Robot LLM", 0.06, "#2ca02c"),
    ]

    for ax, session_number in zip(axes[:, 0], session_numbers):
        sub = pairs[pairs["folder"] == str(session_number)]
        scenario, condition, modality = session_metadata[session_number]
        if sub.empty:
            ax.set_title(f"Session {session_number}: {scenario} | {condition} | {modality} "
                         "(no annotated clips)", fontsize=10)
            ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
            continue

        for col, speaker, marker, label, dx, color in series:
            valid = sub[(sub["speaker"] == speaker) & sub[col].isin(y)]
            ax.scatter(valid["sequence"] + dx, valid[col].map(y), marker=marker, s=70,
                       label=label, color=color, alpha=0.85, edgecolor="black", linewidth=0.5)

        human = sub[sub["human"].isin(y)]
        ax.scatter(human["sequence"] + 0.18, human["human"].map(y), marker="D", s=70,
                   label="Human label", color="#d62728", alpha=0.9,
                   edgecolor="black", linewidth=0.5)
        ax.set_title(f"Session {session_number}: {scenario} | {condition} | {modality}", fontsize=10)
        ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
        ax.set_xticks(range(1, int(sub["sequence"].max()) + 1))
        ax.grid(alpha=0.3)

    axes[0, 0].legend(ncol=4, fontsize=8, loc="upper right")
    axes[-1, 0].set_xlabel("clip sequence")
    fig.tight_layout()
    path = out / "fig6_emotion_timelines.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def md_table(df: pd.DataFrame) -> str:
    fmt = lambda v: "" if (isinstance(v, float) and math.isnan(v)) else (f"{v:.2f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    here = Path(__file__).parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(here / "experiment.db"))
    ap.add_argument("--recordings", default=str(here / "recordings"))
    ap.add_argument("--annotations", default=None)
    ap.add_argument("--out", default=str(here / "analysis" / "human_eval"))
    args = ap.parse_args()
    recordings = Path(args.recordings)
    annotations = Path(args.annotations) if args.annotations else recordings / "annotations.json"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(Path(args.db), recordings, annotations)
    if pairs.empty:
        raise SystemExit("No annotations found.")
    pairs.to_csv(out / "pairs.csv", index=False)
    annotators = sorted(pairs["annotator"].unique())
    views = {"majority": majority(pairs)} if len(annotators) > 1 else {}
    for a in annotators:
        views[a] = pairs[pairs.annotator == a]

    rows, cms = [], {}
    for view, df in views.items():
        for key, (speaker, col, _) in COMPARISONS.items():
            d = df[(df.speaker == speaker) & df[col].notna()]
            if d.empty:
                continue
            rows.append({"annotators": view, "comparison": key, **metrics(list(d.human), list(d[col]))})
            if view == next(iter(views)):
                cms[f"{key} (n={len(d)}, {view})"] = confusion(list(d.human), list(d[col]))
    mt = pd.DataFrame(rows)
    mt.to_csv(out / "metrics.csv", index=False)
    fig = plot_confusions(cms, out)

    main_view = views[next(iter(views))]
    timeline_metadata = load_timeline_metadata(Path(args.db), recordings)
    timelines = plot_timelines(main_view, out, timeline_metadata)
    dist = pd.crosstab(main_view["human"], main_view["speaker"]).reindex(list(EMOTIONS), fill_value=0)
    lines = ["# Human evaluation of the LLM emotion labels", "",
             f"Annotators: {', '.join(annotators)}; annotated clips: {pairs.groupby(['folder', 'sequence']).ngroups}. "
             f"Primary view: **{next(iter(views))}**.", "",
             "**Caution:** the sample is small, so read the 95% Wilson intervals, not just the point estimates.", "",
             "## What is compared", ""]
    lines += [f"- `{k}`: {v[2]}" for k, v in COMPARISONS.items()]
    lines += ["", "## Agreement metrics", "", md_table(mt), "",
              "`neutral_vs_emotional_agreement` only asks whether both sides agree that an emotion is present or not.", "",
              "## Human label distribution (primary view)", "",
              md_table(dist.reset_index().rename(columns={"human": "emotion"})), ""]
    tg = main_view[(main_view.speaker == "robot") & main_view.target_emotion.notna()]
    if len(tg):
        lines += ["## Did the robot express the LLM target emotion?", "",
                  md_table(tg[["folder", "sequence", "target_emotion", "robot_emotion", "human", "text"]]
                           .assign(text=lambda x: x.text.str.slice(0, 60))), ""]
    ud = main_view[(main_view.speaker == "user") & main_view.user_emotion.notna()]
    if len(ud):
        lines += ["## User clips: human vs LLM", "",
                  md_table(ud[["folder", "sequence", "modality", "user_emotion", "human", "text"]]
                           .assign(text=lambda x: x.text.str.slice(0, 50))), ""]
    if len(annotators) > 1:
        wide = pairs.pivot_table(index=["folder", "sequence"], columns="annotator", values="human", aggfunc="first").dropna()
        ks = [(a, b, kappa(wide[a], wide[b]), len(wide)) for i, a in enumerate(wide.columns) for b in wide.columns[i + 1:]]
        lines += ["## Inter-annotator agreement (Cohen's kappa)", "",
                  md_table(pd.DataFrame(ks, columns=["annotator A", "annotator B", "kappa", "n clips"])), ""]
    else:
        lines += ["Only one annotator so far: no inter-annotator agreement can be computed. "
                  "With a single human rater, \"accuracy\" measures agreement with that person, not ground truth.", ""]
    if fig:
        lines += ["## Confusion matrices", "", f"![confusion]({fig.name})", ""]
    if timelines:
        lines += ["## Emotion timelines (sessions 13-16)", "",
                  f"Human labels and LLM labels by clip sequence: ![timelines]({timelines.name})", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Results saved to {out}/ (report.md, metrics.csv, pairs.csv, confusion_matrices.png, "
          "fig6_emotion_timelines.png)")


if __name__ == "__main__":
    main()
