"""Contribution report from the git history: one table and one chart of weekly commits.

    python -m src.analysis.contributions

It counts every commit that is reachable from any branch, without merge commits. People are joined
by e-mail address (and by .mailmap when it has entries), so several spellings of one name count once.
Code lines are those of .py, .sh, .yaml, .yml, .toml, .cfg and .ini files; notebooks and all other
text files are listed separately, as the project brief asks.
"""
from __future__ import annotations

import csv
import subprocess
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
COLOURS = ["#257de0", "#eb6834", "#1f9d6b", "#8a5cc2", "#8c8b85", "#c9a227"]


def read_history() -> list[dict]:
    text = subprocess.check_output(
        ["git", "log", "--all", "--no-merges", "--numstat", "--date=short", "--format=@@%H|%aN|%aE|%ad|%(trailers:key=Co-Authored-By,valueonly,separator=%x2C)"],
        text=True)
    commits = []
    for line in text.splitlines():
        if line.startswith("@@"):
            sha, name, email, day, helpers = line[2:].split("|", 4)
            commits.append({"sha": sha, "name": name, "email": email, "day": date.fromisoformat(day),
                            "ai": "claude" in helpers.lower() or "copilot" in helpers.lower(), "files": []})
        elif line.strip():
            added, removed, path = line.split("\t")
            if added != "-":  # binary files have no line count
                commits[-1]["files"].append((int(added), int(removed), path))
    return commits


def summarise(commits: list[dict]) -> list[dict]:
    people: dict[str, list[dict]] = defaultdict(list)
    for c in commits:
        people[c["email"]].append(c)
    rows = []
    for own in people.values():
        name = Counter(c["name"] for c in own).most_common(1)[0][0]
        code, notebooks, other, main = [0, 0], [0, 0], [0, 0], Counter()
        for c in own:
            for added, removed, path in c["files"]:
                suffix = Path(path.rstrip("}")).suffix
                target = code if suffix in CODE else notebooks if suffix == ".ipynb" else other
                target[0] += added
                target[1] += removed
                if suffix in CODE:
                    main[path] += added + removed
        rows.append({"member": name, "commits": len(own), "active_days": len({c["day"] for c in own}),
                     "code_added": code[0], "code_removed": code[1], "notebook_added": notebooks[0], "notebook_removed": notebooks[1],
                     "other_added": other[0], "other_removed": other[1], "commits_with_ai_co_author": sum(c["ai"] for c in own),
                     "main_files": "; ".join(p for p, _ in main.most_common(4))})
    return sorted(rows, key=lambda r: -r["commits"])


def account_names(rows: list[dict]) -> dict[str, str]:
    """Neutral names in the order of the table; commits of the AI tool stay marked as such."""
    people = [r["member"] for r in rows if r["member"] != "Claude"]
    return {**{name: f"Account {i}" for i, name in enumerate(people, 1)}, "Claude": "AI tool (Claude)"}


def weekly_chart(commits: list[dict], rows: list[dict], path: Path, labels: dict | None = None) -> None:
    by_email = {}
    for c in commits:
        by_email.setdefault(c["email"], []).append(c)
    monday = lambda d: d - timedelta(days=d.weekday())  # noqa: E731
    first, last = min(monday(c["day"]) for c in commits), max(monday(c["day"]) for c in commits)
    weeks = [first + timedelta(weeks=i) for i in range((last - first).days // 7 + 1)]
    fig, axes = plt.subplots(len(rows), 1, figsize=(8.5, 1.05 * len(rows) + 0.6), sharex=True, sharey=True, squeeze=False)
    for ax, row, colour in zip(axes[:, 0], rows, COLOURS * 3):
        own = next(cs for cs in by_email.values() if Counter(c["name"] for c in cs).most_common(1)[0][0] == row["member"])
        counts = Counter(monday(c["day"]) for c in own)
        bars = ax.bar(range(len(weeks)), [counts[w] for w in weeks], color=colour, width=0.7)
        ax.bar_label(bars, [str(counts[w]) if counts[w] else "" for w in weeks], fontsize=8, padding=1)
        ax.set_ylabel((labels or {}).get(row["member"], row["member"]), rotation=0, ha="right", va="center", fontsize=9)
        ax.set_yticks([])
        ax.margins(y=0.3)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[-1, 0].set_xticks(range(len(weeks)), [w.strftime("%d %b") for w in weeks], fontsize=8)
    axes[-1, 0].set_xlabel("week starting on Monday", fontsize=9)
    fig.suptitle("Commits per week (merge commits left out)", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    commits = read_history()
    rows = summarise(commits)
    out = Path("results/tables/contributions.csv")
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    weekly_chart(commits, rows, Path("results/figures/contributions_weekly.png"))
    weekly_chart(commits, rows, Path("results/figures/contributions_weekly_no_names.png"), account_names(rows))  # for the report
    for row in rows:
        print({k: row[k] for k in ("member", "commits", "active_days", "code_added", "code_removed", "commits_with_ai_co_author")})


if __name__ == "__main__":
    main()
