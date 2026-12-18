"""Analyse the experiment: emotion labels from the three recognisers, content and recordings.

    python conversation_experiment/analyze_experiment.py                      # sessions in SESSION_NUMBERS below
    python conversation_experiment/analyze_experiment.py --sessions ID1 ID2   # explicit session ids
    python conversation_experiment/analyze_experiment.py --all                # every session in the database

Writes tables (CSV), figures (PNG) and ``report.md`` to ``analysis/``.

The three label types analysed are
  * user emotion        (Detector 1, what the participant expressed),
  * target emotion      (Detector 3, only in the explicit_target condition),
  * robot emotion       (Detector 2, what the robot's reply actually expressed).
"""

import argparse
import re
import sqlite3
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from conversation_experiment.tagset import EMOTIONS

SESSION_NUMBERS = [13, 14, 15, 16]

PALETTE = {
    "Disappointment": "#4c78a8", "Disgust": "#7f9c3b", "Confusion": "#f2a541",
    "Neutral": "#9aa0a6", "Contentment": "#59b3a9", "Joy": "#e4572e", "Surprise": "#b36ad6",
}
SCENARIO_COLORS = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
VISION_WORDS = re.compile(
    r"it looks like|looks like you|it seems like you(?:'re| are) in an? (?:\w+ ){0,2}(?:space|setting|environment|workspace|room)|"
    r"i can see|you(?:'re| are) (?:wearing|holding|sitting|surrounded)|"
    r"your (?:drink|laptop|setup|surroundings|space|workspace|snack|hair|smile|shirt)|"
    r"in an? (?:\w+ ){0,2}(?:space|setting|environment|workspace)",
    re.IGNORECASE)
STOPWORDS = set("""a an and are as at be but by for from has have i i'm if in is it it's its me my of on or so
that that's the their there they this to was we what with you your you're do does did can could would about
how what's just not no yes yeah like really very some any more than then them these those who which when where
also too out up into over all get got let's lets one our us will am been being were he she his her him""".split())


def pct(part, whole) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "n/a"


def session_ids_for_numbers(recordings: Path, session_numbers: list[int]) -> dict[str, int]:
    session_ids = {}
    for number in session_numbers:
        path = recordings / str(number) / "session_id.txt"
        if not path.is_file():
            raise SystemExit(f"Recording session {number} not found: {path}")
        session_id = path.read_text(encoding="utf-8").strip()
        if not session_id:
            raise SystemExit(f"Recording session {number} has an empty session ID: {path}")
        session_ids[session_id] = number
    return session_ids


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v))
                                         for v in row) + " |")
    return "\n".join(lines)


def load(db_path: str, session_ids: list[str] | None, recordings: Path):
    conn = sqlite3.connect(db_path)
    session_columns = {row[1] for row in conn.execute("PRAGMA table_info(experiment_sessions)")}
    scenario_column = "s.scenario_emotion" if "scenario_emotion" in session_columns else "NULL AS scenario_emotion"
    if session_ids is None:
        session_ids = [p.read_text().strip() for p in sorted(recordings.glob("*/session_id.txt"),
                       key=lambda p: int(p.parent.name))]
    where = "" if not session_ids else "WHERE t.session_id IN (%s)" % ",".join("?" * len(session_ids))
    turns = pd.read_sql(f"""
        SELECT s.session_id, s.participant_id, s.condition, s.modality, s.session_start, {scenario_column},
               t.turn_id, t.turn_index, t.user_transcription AS user_text,
               t.robot_response_text AS robot_text, t.processing_time AS latency,
               du.detected_emotion AS user_emotion, du.intensity AS user_intensity,
               du.confidence AS user_confidence, du.uncertain AS user_uncertain,
               du.success_status AS user_status,
               g.target_emotion, g.target_intensity, g.confidence AS target_confidence,
               g.success_status AS target_status, g.fallback_used AS target_fallback,
               dr.detected_emotion AS robot_emotion, dr.intensity AS robot_intensity,
               dr.confidence AS robot_confidence, dr.uncertain AS robot_uncertain,
               dr.success_status AS robot_status
        FROM conversation_turns t JOIN experiment_sessions s USING (session_id)
        LEFT JOIN emotion_detections du ON du.turn_id = t.turn_id AND du.detector_type = 'user'
        LEFT JOIN emotion_detections dr ON dr.turn_id = t.turn_id AND dr.detector_type = 'robot_response'
        LEFT JOIN target_emotions g ON g.turn_id = t.turn_id
        {where} ORDER BY s.session_start, t.turn_index""", conn, params=session_ids or ())
    segments = pd.read_sql("SELECT * FROM turn_segments", conn)
    conn.close()
    return turns, segments


def scenario_label(row) -> str:
    return f"{row['modality']} · {'explicit' if row['condition'] == 'explicit_target' else 'baseline'}"


def prepare(turns: pd.DataFrame, session_numbers: dict[str, int] | None = None) -> pd.DataFrame:
    turns = turns.copy()
    turns["scenario"] = turns.apply(scenario_label, axis=1)
    order = {s: i for i, s in enumerate(sorted(turns["scenario"].unique()))}
    if session_numbers:
        turns["session_no"] = turns["session_id"].map(session_numbers)
    else:
        turns["session_no"] = turns.groupby("session_id", sort=False).ngroup() + 1
    turns["complete"] = turns["robot_text"].notna()
    turns["user_words"] = turns["user_text"].fillna("").str.split().str.len()
    turns["robot_words"] = turns["robot_text"].fillna("").str.split().str.len()
    turns.loc[~turns["complete"], "robot_words"] = np.nan
    turns["robot_question"] = turns["robot_text"].fillna("").str.contains(r"\?")
    turns["robot_mentions_vision"] = turns["robot_text"].fillna("").apply(lambda t: bool(VISION_WORDS.search(t)))
    turns["user_eq_robot"] = np.where(turns[["user_emotion", "robot_emotion"]].notna().all(axis=1),
                                      turns["user_emotion"] == turns["robot_emotion"], np.nan)
    turns["target_eq_robot"] = np.where(turns[["target_emotion", "robot_emotion"]].notna().all(axis=1),
                                        turns["target_emotion"] == turns["robot_emotion"], np.nan)
    turns["target_eq_user"] = np.where(turns[["target_emotion", "user_emotion"]].notna().all(axis=1),
                                       turns["target_emotion"] == turns["user_emotion"], np.nan)
    turns.attrs["order"] = sorted(order, key=order.get)
    return turns


# ---------------------------------------------------------------- figures
def savefig(fig, out: Path, name: str) -> str:
    fig.tight_layout()
    fig.savefig(out / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return name


def fig_label_distributions(turns, out):
    scenarios = turns.attrs["order"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (col, title) in zip(axes, [("user_emotion", "User emotion (Detector 1)"),
                                       ("target_emotion", "Target emotion (Detector 3)"),
                                       ("robot_emotion", "Robot-expressed emotion (Detector 2)")]):
        counts = pd.crosstab(turns[col], turns["scenario"]).reindex(EMOTIONS, fill_value=0)
        counts = counts.reindex(columns=scenarios, fill_value=0)
        x = np.arange(len(EMOTIONS))
        width = 0.8 / max(len(scenarios), 1)
        for i, scenario in enumerate(scenarios):
            ax.bar(x + i * width - 0.4 + width / 2, counts[scenario], width,
                   label=scenario, color=SCENARIO_COLORS[i % 4])
        ax.set_xticks(x, EMOTIONS, rotation=40, ha="right")
        ax.set_title(f"{title}\n(n = {int(counts.values.sum())} labels)")
        ax.yaxis.get_major_locator().set_params(integer=True)
        if col == "target_emotion" and counts.values.sum() == 0:
            ax.text(0.5, 0.5, "no target labels", ha="center", transform=ax.transAxes)
    axes[0].set_ylabel("number of turns")
    axes[0].legend(title="scenario", fontsize=8)
    fig.suptitle("Emotion labels by recogniser and scenario", fontsize=13)
    return savefig(fig, out, "fig1_label_distributions.png")


def fig_overall_distribution(turns, out):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    kinds = [("user_emotion", "user"), ("target_emotion", "target"), ("robot_emotion", "robot")]
    x = np.arange(len(EMOTIONS))
    for i, (col, name) in enumerate(kinds):
        counts = turns[col].value_counts().reindex(EMOTIONS, fill_value=0)
        ax.bar(x + (i - 1) * 0.27, counts, 0.27, label=f"{name} (n={int(counts.sum())})")
    ax.set_xticks(x, EMOTIONS, rotation=30, ha="right")
    ax.set_ylabel("number of turns")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_title("The three label types side by side (all scenarios)")
    ax.legend()
    return savefig(fig, out, "fig2_three_label_types.png")


def heatmap(ax, matrix, xlabel, ylabel, title):
    ax.imshow(matrix.values, cmap="Blues", vmin=0, vmax=max(matrix.values.max(), 1))
    ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=45, ha="right")
    ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            value = matrix.values[i, j]
            if value:
                ax.text(j, i, int(value), ha="center", va="center",
                        color="white" if value > matrix.values.max() / 2 else "black")
    ax.set_xlabel(xlabel), ax.set_ylabel(ylabel), ax.set_title(title)


def fig_confusions(turns, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    pairs = [("user_emotion", "robot_emotion", "user emotion (D1)", "robot-expressed emotion (D2)"),
             ("target_emotion", "robot_emotion", "target emotion (D3)", "robot-expressed emotion (D2)")]
    for ax, (a, b, la, lb) in zip(axes, pairs):
        sub = turns.dropna(subset=[a, b])
        matrix = pd.crosstab(sub[a], sub[b]).reindex(index=EMOTIONS, columns=EMOTIONS, fill_value=0)
        heatmap(ax, matrix, lb, la, f"{la.split(' (')[0]} → {lb.split(' (')[0]}  (n = {len(sub)})")
    fig.suptitle("Do the labels agree? (rows = first recogniser, columns = second)", fontsize=13)
    return savefig(fig, out, "fig3_label_agreement_matrices.png")


def fig_agreement_rates(turns, out):
    scenarios = turns.attrs["order"]
    rows = []
    for scenario in scenarios:
        sub = turns[turns["scenario"] == scenario]
        for col, name in [("user_eq_robot", "user = robot"), ("target_eq_robot", "target = robot"),
                          ("target_eq_user", "target = user")]:
            valid = sub[col].dropna()
            if len(valid):
                rows.append({"scenario": scenario, "pair": name, "rate": valid.mean(), "n": len(valid)})
    data = pd.DataFrame(rows)
    data.to_csv(out / "agreement_rates.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    pairs = list(dict.fromkeys(data["pair"]))
    width = 0.8 / max(len(scenarios), 1)
    for i, scenario in enumerate(scenarios):
        for j, pair in enumerate(pairs):
            row = data[(data["scenario"] == scenario) & (data["pair"] == pair)]
            if row.empty:
                continue
            value, n = row.iloc[0]["rate"], int(row.iloc[0]["n"])
            ax.bar(j + i * width - 0.4 + width / 2, value, width, color=SCENARIO_COLORS[i % 4],
                   label=scenario if j == 0 or pair == pairs[0] else None)
            ax.text(j + i * width - 0.4 + width / 2, value + 0.02, f"{value:.0%}\n(n={n})", ha="center", fontsize=8)
    ax.set_xticks(range(len(pairs)), pairs)
    ax.set_ylim(0, 1.2), ax.set_ylabel("share of turns with identical label")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(), title="scenario", fontsize=8)
    ax.set_title("Agreement between the three recognisers")
    return savefig(fig, out, "fig4_agreement_rates.png")


def fig_intensity_confidence(turns, out):
    scenarios = turns.attrs["order"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, (suffix, title) in zip(axes, [("intensity", "Mean emotion intensity (0-1)"),
                                          ("confidence", "Mean detector confidence (0-1)")]):
        width = 0.8 / max(len(scenarios), 1)
        names = ["user", "target", "robot"]
        for i, scenario in enumerate(scenarios):
            sub = turns[turns["scenario"] == scenario]
            values = [sub[f"{name}_{suffix}"].mean() for name in names]
            ax.bar(np.arange(3) + i * width - 0.4 + width / 2, np.nan_to_num(values), width,
                   color=SCENARIO_COLORS[i % 4], label=scenario)
        ax.set_xticks(range(3), names)
        ax.set_ylim(0, 1.05), ax.set_title(title)
    axes[0].legend(title="scenario", fontsize=8)
    return savefig(fig, out, "fig5_intensity_confidence.png")


def fig_timelines(turns, out):
    sessions = list(dict.fromkeys(turns["session_id"]))
    fig, axes = plt.subplots(len(sessions), 1, figsize=(10, 2.6 * len(sessions)), squeeze=False)
    y = {e: i for i, e in enumerate(EMOTIONS)}
    for ax, sid in zip(axes[:, 0], sessions):
        sub = turns[turns["session_id"] == sid]
        for col, marker, name, dx in [("user_emotion", "o", "user", -0.12), ("target_emotion", "s", "target", 0.0),
                                      ("robot_emotion", "^", "robot", 0.12)]:
            valid = sub.dropna(subset=[col])
            ax.scatter(valid["turn_index"] + 1 + dx, valid[col].map(y), marker=marker, s=70,
                       label=name, alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
        ax.set_xticks(range(1, int(sub["turn_index"].max()) + 2))
        ax.set_title(f"Session {sub['session_no'].iloc[0]}: {sub['scenario'].iloc[0]}", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(ncol=3, fontsize=8, loc="upper right")
    axes[-1, 0].set_xlabel("conversation turn")
    return savefig(fig, out, "fig6_emotion_timelines.png")


def fig_content(turns, out):
    done = turns[turns["complete"]]
    scenarios = turns.attrs["order"]
    metrics = [("robot_words", "Mean words per robot reply", "mean"),
               ("user_words", "Mean words per participant turn", "mean"),
               ("robot_question", "Robot replies asking a question", "mean"),
               ("robot_mentions_vision", "Robot replies that mention what it sees", "mean"),
               ("latency", "Mean response latency (s)", "mean")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4))
    for ax, (col, title, _) in zip(axes, metrics):
        values = [done[done["scenario"] == s][col].astype(float).mean() for s in scenarios]
        counts = [int((done["scenario"] == s).sum()) for s in scenarios]
        bars = ax.bar(range(len(scenarios)), values, color=SCENARIO_COLORS[:len(scenarios)])
        for bar, value, n in zip(bars, values, counts):
            label = f"{value:.0%}" if col in ("robot_question", "robot_mentions_vision") else f"{value:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{label}\nn={n}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(scenarios)), scenarios, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(values + [0.1]) * 1.3)
    return savefig(fig, out, "fig7_content_metrics.png")


def fig_top_words(turns, out):
    done = turns[turns["complete"]]
    scenarios = turns.attrs["order"]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5 * len(scenarios), 4.2), squeeze=False)
    rows = []
    for ax, scenario in zip(axes[0], scenarios):
        text = " ".join(done[done["scenario"] == scenario]["robot_text"]).lower()
        words = [w for w in re.findall(r"[a-z']+", text) if w not in STOPWORDS and len(w) > 2]
        top = pd.Series(words).value_counts().head(10)
        rows += [{"scenario": scenario, "word": w, "count": int(c)} for w, c in top.items()]
        ax.barh(top.index[::-1], top.values[::-1], color=SCENARIO_COLORS[scenarios.index(scenario) % 4])
        ax.set_title(f"Robot's most used words\n{scenario}", fontsize=10)
        ax.xaxis.get_major_locator().set_params(integer=True)
    pd.DataFrame(rows).to_csv(out / "top_words_robot.csv", index=False)
    return savefig(fig, out, "fig8_robot_top_words.png")


def fig_speaking_time(segments, turns, recordings: Path, out):
    """Speaking time per speaker from the logged turn clips (recordings/<n>/clips/clips.csv)."""
    rows = []
    by_session = {sid: no for sid, no in zip(turns["session_id"], turns["session_no"])}
    scenario_of = dict(zip(turns["session_id"], turns["scenario"]))
    for sid in by_session:
        folder = next((p.parent for p in recordings.glob("*/session_id.txt") if p.read_text().strip() == sid), None)
        manifest = folder / "clips" / "clips.csv" if folder else None
        if manifest and manifest.exists():
            clips = pd.read_csv(manifest)
            for speaker, group in clips.groupby("speaker"):
                rows.append({"session_no": by_session[sid], "scenario": scenario_of[sid], "speaker": speaker,
                             "clips": len(group), "seconds": group["duration"].sum(),
                             "mean_clip_seconds": group["duration"].mean()})
    data = pd.DataFrame(rows)
    if data.empty:
        return None, data
    data.to_csv(out / "speaking_time.csv", index=False)
    pivot = data.pivot_table(index="session_no", columns="speaker", values="seconds", aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(pivot))
    for i, speaker in enumerate(pivot.columns):
        ax.bar(x + i * 0.38 - 0.19, pivot[speaker], 0.38, label=speaker)
    ax.set_xticks(x, [f"S{s}\n{scenario_of_no(turns, s)}" for s in pivot.index], fontsize=8)
    ax.set_ylabel("speaking time in clips (s)")
    ax.legend(title="speaker"), ax.set_title("Who spoke how long (from the per-turn clips)")
    return savefig(fig, out, "fig9_speaking_time.png"), data


def scenario_of_no(turns, no):
    return turns[turns["session_no"] == no]["scenario"].iloc[0]


# ---------------------------------------------------------------- report
def summary_tables(turns):
    done = turns[turns["complete"]]
    overview = turns.groupby(["session_no", "scenario", "participant_id"]).agg(
        turns=("turn_id", "count"), complete_turns=("complete", "sum"),
        mean_latency_s=("latency", "mean")).reset_index()
    overview = overview.merge(elicitation_by_session(turns), on="session_no", how="left")
    per_scenario = done.groupby("scenario").agg(
        turns=("turn_id", "count"),
        user_intensity=("user_intensity", "mean"), robot_intensity=("robot_intensity", "mean"),
        target_intensity=("target_intensity", "mean"),
        user_eq_robot=("user_eq_robot", "mean"), target_eq_robot=("target_eq_robot", "mean"),
        reply_words=("robot_words", "mean"), asks_question=("robot_question", "mean"),
        mentions_vision=("robot_mentions_vision", "mean"), latency_s=("latency", "mean")).reset_index()
    return overview, per_scenario


def elicitation_by_session(turns):
    eligible = (turns["scenario_emotion"].notna() & turns["user_emotion"].notna()
                & turns["user_status"].eq("success"))
    data = turns.assign(
        elicitation_match=np.where(
            eligible, (turns["scenario_emotion"] == turns["user_emotion"]).astype(float), np.nan))
    return data.groupby("session_no").agg(
        session_id=("session_id", "first"),
        scenario_emotion=("scenario_emotion", "first"),
        elicitation_matches=("elicitation_match", "sum"),
        elicitation_valid_detections=("elicitation_match", "count"),
        elicitation_success_rate=("elicitation_match", "mean"),
    ).reset_index()


def elicitation_by_emotion(turns):
    eligible = turns[
        turns["scenario_emotion"].notna() & turns["user_emotion"].notna()
        & turns["user_status"].eq("success")
    ].copy()
    eligible["matched"] = eligible["scenario_emotion"] == eligible["user_emotion"]
    return eligible.groupby("scenario_emotion").agg(
        matches=("matched", "sum"), valid_detections=("matched", "count"),
        elicitation_success_rate=("matched", "mean"),
    ).reset_index()


def build_report(turns, overview, per_scenario, speaking, figures, out: Path):
    done = turns[turns["complete"]]
    emo = {k: turns[k].value_counts().reindex(EMOTIONS, fill_value=0) for k in
           ("user_emotion", "target_emotion", "robot_emotion")}
    ur = done.dropna(subset=["user_emotion", "robot_emotion"])
    tr = done.dropna(subset=["target_emotion", "robot_emotion"])
    lines = ["# Experiment analysis", "",
             f"{turns['session_id'].nunique()} sessions, {len(turns)} turns "
             f"({len(done)} with a complete robot reply; the others were cut off when the session ended).", "",
             "> **Small sample.** With this few turns the numbers are descriptive only; "
             "differences between scenarios are not statistically testable.", "",
             "## Sessions", md_table(overview), "",
             "## Scenario elicitation",
             "Rate = matching successful user detections / successful user detections in each "
             "session; missing or failed detections are excluded. No scenario has no rate.", "",
             md_table(elicitation_by_emotion(turns)), "",
             "## 1. The three label types",
             "User = Detector 1, target = Detector 3 (explicit condition only), robot = Detector 2 (what the "
             "robot's reply actually expressed). All use the seven project emotions.", "",
             md_table(pd.DataFrame({"emotion": EMOTIONS, "user": emo["user_emotion"].values,
                                    "target": emo["target_emotion"].values,
                                    "robot": emo["robot_emotion"].values})), "",
             f"![labels]({figures[0]}) ![three]({figures[1]})", "",
             "## 2. Agreement between recognisers",
             f"* user = robot emotion: {int(ur['user_eq_robot'].sum())}/{len(ur)} turns ({pct(ur['user_eq_robot'].sum(), len(ur))})",
             f"* target = robot emotion (explicit only): {int(tr['target_eq_robot'].sum())}/{len(tr)} turns "
             f"({pct(tr['target_eq_robot'].sum(), len(tr))})", "",
             f"![agreement]({figures[2]}) ![rates]({figures[3]})", "",
             "## 3. Intensity and confidence", f"![intensity]({figures[4]})", "",
             "## 4. Emotion over the conversation", f"![timelines]({figures[5]})", "",
             "## 5. Content of the conversation", md_table(per_scenario.round(2)), "",
             f"![content]({figures[6]}) ![words]({figures[7]})", ""]
    if speaking is not None and not speaking.empty:
        lines += ["## 6. Recordings: speaking time", f"![speaking]({figures[8]})", ""]
    failed = turns[(turns["user_status"] == "failed") | (turns["robot_status"] == "failed")]
    lines += ["## Data quality",
              f"* failed detections in these sessions: {len(failed)}",
              f"* turns without a robot reply: {int((~turns['complete']).sum())} (session ended mid-turn)", "",
              "## Files", "* `turns_labeled.csv` – one row per turn with all labels and content metrics",
              "* `summary_by_scenario.csv`, `sessions_overview.csv`, `agreement_rates.csv`, `top_words_robot.csv`"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default="conversation_experiment/experiment.db")
    parser.add_argument("--recordings", default="conversation_experiment/recordings")
    parser.add_argument("--out", default="conversation_experiment/analysis")
    parser.add_argument("--sessions", nargs="*", help="explicit database session ids (default: SESSION_NUMBERS list)")
    parser.add_argument("--all", action="store_true", help="analyse every session in the database")
    args = parser.parse_args()

    out, recordings = Path(args.out), Path(args.recordings)
    out.mkdir(parents=True, exist_ok=True)
    selected_session_numbers = None
    if args.all:
        ids = []
    elif args.sessions:
        ids = args.sessions
    else:
        selected_session_numbers = session_ids_for_numbers(recordings, SESSION_NUMBERS)
        ids = list(selected_session_numbers)
    turns, segments = load(args.db, [] if args.all else ids, recordings)
    if turns.empty:
        raise SystemExit("No turns found for the selected sessions.")
    turns = prepare(turns, selected_session_numbers)

    turns.drop(columns=["turn_id"]).to_csv(out / "turns_labeled.csv", index=False)
    overview, per_scenario = summary_tables(turns)
    overview.to_csv(out / "sessions_overview.csv", index=False)
    per_scenario.to_csv(out / "summary_by_scenario.csv", index=False)
    elicitation_by_emotion(turns).to_csv(out / "elicitation_by_scenario_emotion.csv", index=False)

    figures = [fig_label_distributions(turns, out), fig_overall_distribution(turns, out),
               fig_confusions(turns, out), fig_agreement_rates(turns, out),
               fig_intensity_confidence(turns, out), fig_timelines(turns, out),
               fig_content(turns, out), fig_top_words(turns, out)]
    speaking_fig, speaking = fig_speaking_time(segments, turns, recordings, out)
    if speaking_fig:
        figures.append(speaking_fig)
    build_report(turns, overview, per_scenario, speaking, figures, out)
    print(f"Analysis written to {out}/ ({len(turns)} turns, {turns['session_id'].nunique()} sessions)")


if __name__ == "__main__":
    main()
