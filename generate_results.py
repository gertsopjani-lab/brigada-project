from __future__ import annotations

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SCORECARD_PATH = HERE / "scorecard.json"
TABLE_PATH = HERE / "results_table.md"
OUTPUT_PATH = HERE / "results_output.txt"


def fmt_accuracy(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def fmt_ms(value: float | None, suffix: str = "") -> str:
    return "—" if value is None else f"{value:.2f}{suffix}"


def build_table(scorecard: dict) -> list[dict]:
    reference_ms = scorecard["baseline"]["comparison_latency_ms"]
    rows = []

    for model in scorecard["models"]:
        p50_ms = model["p50_ms"]
        speedup = None if p50_ms is None else reference_ms / p50_ms
        expected = model["speedup_vs_3400ms"]
        if expected is not None and round(speedup, 2) != expected:
            raise ValueError(f"Stored speedup disagrees for {model['name']}.")
        rows.append(
            {
                "name": model["name"],
                "golden_accuracy": model["golden_accuracy"],
                "p50_ms": p50_ms,
                "speedup": speedup,
                "latency_kind": model.get("p50_kind", "not measured"),
            }
        )

    baseline = scorecard["baseline"]
    rows.append(
        {
            "name": baseline["name"],
            "golden_accuracy": baseline["golden_accuracy"],
            "p50_ms": baseline["comparison_latency_ms"],
            "speedup": 1.0,
            "latency_kind": baseline["comparison_latency_kind"],
        }
    )
    rows.sort(
        key=lambda row: (
            row["speedup"] is None,
            -(row["speedup"] or 0),
        )
    )
    return rows


def contract_verdict(scorecard: dict) -> str:
    qlora = next(model for model in scorecard["models"] if model["stage"] == "qlora")
    reference_ms = scorecard["baseline"]["comparison_latency_ms"]
    speedup = reference_ms / qlora["p50_ms"]
    speed_ok = speedup >= scorecard["contract"]["minimum_speedup"]
    average_ok = qlora["average_ms"] <= scorecard["contract"]["maximum_average_latency_ms"]
    accuracy_known = scorecard["baseline"]["golden_accuracy"] is not None
    status = "PASS" if speed_ok and average_ok and accuracy_known else "FAIL"
    reasons = []
    if not speed_ok:
        reasons.append("below 10x speed target")
    if not average_ok:
        reasons.append("average latency above 340 ms")
    if not accuracy_known:
        reasons.append("14B accuracy comparison not measured")
    line = f"CONTRACT: {status} - {speedup:.1f}x faster; " + "; ".join(reasons)

    expected = scorecard["contract_verdict"]["line"]
    if line != expected:
        raise ValueError("Generated verdict disagrees with scorecard.json.")
    return line


def render_markdown(rows: list[dict], verdict: str) -> str:
    lines = [
        "| Candidate | Golden accuracy | p50 / reference latency (ms) | Speedup vs 14B reference |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        latency = fmt_ms(row["p50_ms"])
        if row["name"] == "Qwen3-14B-AWQ":
            latency += "†"
        speedup = "—" if row["speedup"] is None else f"{row['speedup']:.2f}x"
        lines.append(
            f"| {row['name']} | {fmt_accuracy(row['golden_accuracy'])} | {latency} | {speedup} |"
        )
    lines.extend(
        [
            "",
            verdict,
            "",
            "† The 3400 ms 14B value is a course-supplied approximate average, not a measured p50.",
            "SetFit's 7.14 ms is its recorded median; the distilled student's latency was not measured.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    scorecard = json.loads(SCORECARD_PATH.read_text(encoding="utf-8"))
    rows = build_table(scorecard)
    verdict = contract_verdict(scorecard)
    markdown = render_markdown(rows, verdict)
    TABLE_PATH.write_text(markdown, encoding="utf-8")
    OUTPUT_PATH.write_text(markdown, encoding="utf-8")
    print(markdown, end="")


if __name__ == "__main__":
    main()
