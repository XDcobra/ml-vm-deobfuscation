"""Summarize E12 packs and available scores under a results root."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ml.eval.metrics import classification_metrics

from llm_compare.stage import sha256_file

PROGRAMS_PER_CONFIG = 4


def summarize(root: Path) -> dict:
    builds = []
    byte_rows = defaultdict(list)
    for path in root.rglob("pack.json"):
        pack = json.loads(path.read_text(encoding="utf-8"))
        row = {key: pack[key] for key in ("program", "config", "seed", "inputs_used", "runs_total",
                                          "coverage_selected", "coverage_all", "estimated_tokens",
                                          "bytes", "opcode_bytes", "truncated")}
        row["path"] = path.parent.relative_to(root).as_posix()
        score_path = path.with_name("score.json")
        row.update(accuracy=None, macro_f1=None, correct=None, total=None, unknown=None, status="unscored")
        if score_path.is_file():
            score = json.loads(score_path.read_text(encoding="utf-8"))
            prompt = path.with_name("prompt.md")
            if score["trace_sha256"] != pack["sha256"]:
                row["status"] = "stale score"
            elif "stale_answer" in score:
                row.update(status="stale answer", stale_answer=score["stale_answer"])
            elif score.get("prompt_sha256") != (sha256_file(prompt) if prompt.is_file() else None):
                row["status"] = "stale score"
            elif "parse_error" in score:
                row.update(status="parse error", parse_error=score["parse_error"])
            else:
                row.update({key: score[key] for key in ("accuracy", "macro_f1", "correct", "total", "unknown")})
                row["opcode_coverage"] = score.get("opcode_coverage")
                row["status"] = "scored"
                if "opcode_rows" in score:
                    byte_rows[row["config"]].append((row["program"], score["opcode_rows"]))
        builds.append(row)
    builds.sort(key=lambda row: (row["config"], row["program"], row["seed"], row["path"]))

    means = []
    pooled = []
    for config in sorted({row["config"] for row in builds}):
        rows = [row for row in builds if row["config"] == config]
        programs = {row["program"] for row in rows}
        scored = [row for row in rows if row["accuracy"] is not None]
        by_program = [[row for row in scored if row["program"] == program] for program in sorted(programs)]
        by_program = [rows for rows in by_program if rows]
        config_mean = {"config": config, "programs_scored": len(by_program), "programs_total": len(programs)}
        for metric in ("accuracy", "macro_f1"):
            program_means = [mean(row[metric] for row in rows) for rows in by_program]
            config_mean[metric] = mean(program_means) if program_means else None
        means.append(config_mean)

        build_rows = byte_rows[config]
        n_programs = len({program for program, _ in build_rows})
        pool = {"config": config, "programs_scored": n_programs, "programs_total": PROGRAMS_PER_CONFIG,
                "accuracy": None, "macro_f1": None, "rows": None}
        if len(build_rows) == n_programs == PROGRAMS_PER_CONFIG:
            combined = [item for _, items in build_rows for item in items]
            if combined:
                metrics = classification_metrics([item["true_op"] for item in combined],
                                                 [item["predicted_op"] for item in combined])
                pool.update(accuracy=metrics["accuracy"], macro_f1=metrics["macro_f1"], rows=len(combined))
        pooled.append(pool)
    return {"builds": builds, "means_by_config": means, "pooled_by_config": pooled}


def markdown(summary: dict) -> str:
    def percent(metric):
        return f"{metric:.2%}" if metric is not None else "—"

    def count(value):
        return str(value) if value is not None else "—"

    lines = ["# E12 results", "", "The build rows compare with T2’s per-program values.", "",
             "| Program | Config | Runs | Step coverage (selected / all) | Est. tokens | Accuracy | "
             "Macro-F1 | Correct/total | Unknown | Status |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in summary["builds"]:
        runs = f"{len(row['inputs_used'])}/{row['runs_total']}"
        coverage = f"{percent(row['coverage_selected'])} / {percent(row['coverage_all'])}"
        correct = f"{row['correct']}/{row['total']}" if row["total"] is not None else "—"
        lines.append(f"| {row['program']} | {row['config']} | {runs} | {coverage} | {row['estimated_tokens']:,} "
                     f"| {percent(row['accuracy'])} | {percent(row['macro_f1'])} | {correct} "
                     f"| {count(row['unknown'])} | {row['status']} |")

    lines.extend(["", "## Pooled over (build, byte) rows", "",
                  "Compare these values with T2’s headline. A pool requires one scored build per program.", "",
                  "| Config | Programs scored | Byte rows | Pooled accuracy | Pooled macro-F1 |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for row in summary["pooled_by_config"]:
        lines.append(f"| {row['config']} | {row['programs_scored']}/{row['programs_total']} | {count(row['rows'])} "
                     f"| {percent(row['accuracy'])} | {percent(row['macro_f1'])} |")

    lines.extend(["", "## Unweighted mean over scored programs", "",
                  "Each program contributes equally to the mean of the per-program values.", "",
                  "| Config | Programs scored | Mean accuracy | Mean macro-F1 |",
                  "| --- | ---: | ---: | ---: |"])
    for row in summary["means_by_config"]:
        lines.append(f"| {row['config']} | {row['programs_scored']}/{row['programs_total']} "
                     f"| {percent(row['accuracy'])} | {percent(row['macro_f1'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True, type=Path)
    root = parser.parse_args().results_root
    summary = summarize(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (root / "summary.md").write_text(markdown(summary), encoding="utf-8")
    print(f"Summarized {len(summary['builds'])} builds in {root}")
