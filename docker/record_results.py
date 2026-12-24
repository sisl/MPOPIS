"""Summarize the results.csv written by docker/run_demo.jl, or add it to the results log.

    python3 docker/record_results.py summary results.csv     # print a Markdown table
    python3 docker/record_results.py comment results.csv LOG_CSV --commit SHA --run URL  # compare with main, for a PR
    python3 docker/record_results.py record results.csv LOG_DIR --commit SHA --ref BRANCH --event push --run URL

LOG_DIR is a checkout of the benchmark-results branch. `record` adds the rows to its results.csv (replacing any rows with
the same workflow run) and regenerates its README.md and history.svg, which needs Matplotlib.
"""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

RUN_FIELDS = ["time", "commit", "ref", "event", "run"]
MAX_RUNS = 30  # shown in the tables and plots; results.csv keeps every run
REPO = "https://github.com/sisl/MPOPIS"


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    fields = list(dict.fromkeys(RUN_FIELDS + [key for row in rows for key in row]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def number(text):
    value = float(text)
    return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.1f}"


def mean_ci(row):
    digits = 0 if abs(float(row["mean"])) >= 1000 else 1
    return f"{float(row['mean']):.{digits}f}" + (f" ± {float(row['ci95']):.{digits}f}" if row["ci95"] else "")


def label(row):
    samples = row["samples"] if row["ais_its"] == "1" else f"{row['samples']}x{row['ais_its']}"
    return f"{row['policy']} ({samples})"


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def versions(row):
    return f"Julia {row['julia']}, Python {row['python'] or '?'}, EnvPool {row['envpool'] or '?'}"


def summary(rows):
    first = rows[0]
    body = [
        [r["environment"], label(r), r["trials"], r["metric"], mean_ci(r), r["paper"], r["seconds_per_trial"]]
        for r in rows
    ]
    header = ["Environment", "Policy (samples)", "Trials", "Metric", "Mean ± 95% CI", "Paper", "Median s/trial"]
    return (
        f"### Demo results: {first['checks']} checks passed\n\n{table(header, body)}\n\n"
        f"{versions(first)}, {first['arch']}, {first['cpu'] or 'unknown CPU'}, {first['threads']} threads\n"
    )


def comment(rows, log_rows, commit, run):
    """A pull request comment that compares the results with the latest workflow run on main for each environment and policy."""
    log_rows = [row for row in log_rows if row["ref"] == "main" and "/actions/runs/" in row["run"]]
    latest = {key: found[-1] for key, found in series_of(log_rows).items()}
    body = []
    for key, (row, *_) in series_of(rows).items():
        main_result, change = "", ""
        if key in latest:
            base = latest[key]
            main_result = f"{mean_ci(base)} ([{base['commit'][:7]}]({base['run']}))"
            difference = float(row["mean"]) - float(base["mean"])
            change = "none" if difference == 0 else f"{100 * difference / abs(float(base['mean'])):+.1f}%"
        body.append([row["environment"], label(row), row["trials"], row["metric"], mean_ci(row), main_result, change,
                     row["paper"]])
    header = ["Environment", "Policy (samples)", "Trials", "Metric", "This run", "Latest on `main`", "Change", "Paper"]
    first = rows[0]
    return (
        f"### Demo results: {first['checks']} checks passed\n\n"
        f"[Run]({run}) for {commit}\n\n{table(header, body)}\n\n"
        "Mean ± 95% CI. Fewer steps and higher rewards are better. MountainCar normally repeats exactly, while car racing and "
        f"MuJoCo results vary between runs.\n\n{versions(first)}, {first['arch']}. "
        f"[Results log]({REPO}/tree/benchmark-results)\n"
    )


def group(rows, *keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    return groups


def series_of(rows):
    return group(rows, "environment", "metric", "num_steps", "policy", "samples", "ais_its")


def readme(rows):
    parts = [
        "# MPOPIS results log",
        "Results of the [Docker demo](https://github.com/sisl/MPOPIS/tree/main/docker) over time. "
        "The [Docker workflow](https://github.com/sisl/MPOPIS/actions/workflows/Docker.yml) adds a row per environment and "
        "policy to [results.csv](results.csv) for each run on `main` and each full demo started by hand. "
        "It also generates this page, so do not edit it.",
        "- Values are mean ± 95% CI. Fewer MountainCar and car racing steps are better, and a higher HalfCheetah-v4 reward is "
        "better.\n"
        "- The seeds are fixed. MountainCar has repeated exactly so far, so a change there is worth a look. "
        "Car racing and HalfCheetah-v4 vary between runs, so look at the spread and the intervals.\n"
        "- Run times in `results.csv` depend on the machine, and GitHub's machines vary.\n"
        "- Runs with the trigger `pull_request`, `local` or `contributor` were added by hand from logs. "
        "`local` runs used images built just before the listed commit was made, with HalfCheetah-v4 run separately from the "
        "rest.",
        "![Results of each GitHub Actions run](history.svg)",
    ]
    for (environment, metric, num_steps), env_rows in group(rows, "environment", "metric", "num_steps").items():
        columns = list(series_of(env_rows))
        names = {key: label(series_of(env_rows)[key][0]) for key in columns}
        header = ["Date", "Commit", "Branch", "Trigger", "Versions", "Arch", "Trials", "Checks", *names.values()]
        paper = [series_of(env_rows)[key][-1]["paper"] for key in columns]
        body = [["Paper", *[""] * 7, *paper]] if any(paper) else []
        runs = list(group(env_rows, *RUN_FIELDS).values())
        for run in reversed(runs[-MAX_RUNS:]):
            first = run[0]
            results = {key: mean_ci(found[0]) for key, found in series_of(run).items()}
            date = first["time"][:10]
            body.append([
                f"[{date}]({first['run']})" if first["run"] else date,
                f"[{first['commit'][:7]}]({REPO}/commit/{first['commit']})",
                f"`{first['ref']}`" if first["ref"] else "", first["event"], versions(first), first["arch"], first["trials"],
                first["checks"], *[results.get(key, "") for key in columns],
            ])
        parts.append(f"## {environment}, {metric} (up to {num_steps} steps)\n\n{table(header, body)}")
    return "\n\n".join(parts) + "\n"


def plot(rows, path):
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({
        "svg.hashsalt": "mpopis", "font.size": 9, "axes.edgecolor": "#e7e7e7", "axes.titlecolor": "#191919",
        "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    })
    # Only GitHub Actions runs, so that the points come from similar machines
    series = series_of([row for row in rows if "/actions/runs/" in row["run"]])
    limits = {}
    for key, points in series.items():
        points[:] = points[-MAX_RUNS:]
        ends = [float(p["mean"]) + sign * float(p["ci95"] or 0) for p in points for sign in (-1, 1)]
        ends += [float(p["paper"]) for p in points if p["paper"]]
        low, high = limits.get(key[0], (min(ends), max(ends)))
        limits[key[0]] = (min(low, *ends), max(high, *ends))

    columns = 3
    # Each environment starts on a new row
    cells = []
    for keys in group([dict(environment=key[0], key=key) for key in series], "environment").values():
        cells += [cell["key"] for cell in keys] + [None] * (-len(keys) % columns)
    n_rows = len(cells) // columns
    fig, axes = plt.subplots(n_rows, columns, figsize=(12, 2.7 * n_rows), squeeze=False, layout="constrained")
    for ax, key in zip(axes.flat, cells):
        if key is None:
            ax.axis("off")
            continue
        points = series[key]
        x = range(len(points))
        means = [float(p["mean"]) for p in points]
        if points[-1]["paper"]:
            paper = float(points[-1]["paper"])
            ax.axhline(paper, color="#666666", linewidth=1.5, dashes=(6, 4))
            ax.annotate(f"paper {number(paper)}", (1, paper), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", color="#666666", annotation_clip=False)
        ax.errorbar(x, means, [float(p["ci95"] or 0) for p in points], color="#257de0", linewidth=2, elinewidth=1,
                    marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1)
        low, high = limits[key[0]]
        margin = max(0.08 * (high - low), 0.03 * abs(high))  # so that tiny changes do not look large
        ax.set_ylim(low - margin, high + margin)
        ax.set_xlim(-0.5, max(len(points), 5) - 0.5)
        step = -(-len(points) // 8)
        ticks = list(x)[::-1][::step][::-1]  # always label the latest run
        ax.set_xticks(ticks, [points[i]["commit"][:7] for i in ticks], rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{key[0]}: {label(points[0])}", loc="left", fontsize=10)
        ax.set_ylabel(f"mean {key[1]}")
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, metadata={"Date": None}, facecolor="white")
    plt.close(fig)


def record(rows, log_dir, run_info):
    log = log_dir / "results.csv"
    old = read_rows(log) if log.exists() else []
    if run_info["run"]:
        old = [row for row in old if row["run"] != run_info["run"]]
    rows = sorted(old + [{**run_info, **row} for row in rows], key=lambda row: row["time"])
    write_rows(log, rows)
    rows = read_rows(log)
    (log_dir / "README.md").write_text(readme(rows), encoding="utf-8")
    plot(rows, log_dir / "history.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("summary")
    command.add_argument("results", type=Path)
    command = commands.add_parser("comment")
    command.add_argument("results", type=Path)
    command.add_argument("log_csv", type=Path)
    command.add_argument("--commit", required=True)
    command.add_argument("--run", required=True, help="URL of the workflow run")
    command = commands.add_parser("record")
    command.add_argument("results", type=Path)
    command.add_argument("log_dir", type=Path)
    command.add_argument("--commit", required=True)
    command.add_argument("--ref", default="")
    command.add_argument("--event", required=True)
    command.add_argument("--run", default="", help="URL of the workflow run")
    command.add_argument("--time", default=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    args = parser.parse_args()
    rows = read_rows(args.results)
    if args.command == "summary":
        print(summary(rows))
    elif args.command == "comment":
        print(comment(rows, read_rows(args.log_csv), args.commit, args.run))
    else:
        record(rows, args.log_dir, {field: getattr(args, field) for field in RUN_FIELDS})


if __name__ == "__main__":
    main()
