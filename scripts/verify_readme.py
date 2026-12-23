"""Check that the README's results section is exactly what the result files render to."""

from __future__ import annotations

import sys

from update_readme_results import END, PROJECT_ROOT, README, START, build_section

SCREENSHOTS = (
    "runs-dashboard.png",
    "run-detail.png",
    "live-logs.png",
    "compare.png",
    "submit-run.png",
    "queue-health.png",
    "kubernetes-runs.png",
    "kubernetes-run-detail.png",
)


def main() -> int:
    text = README.read_text()
    section = START + text.partition(START)[2].partition(END)[0] + END
    if section != build_section():
        print("README results are out of date: run `make results`", file=sys.stderr)
        return 1
    for screenshot in SCREENSHOTS:
        if not (PROJECT_ROOT / "docs" / "screenshots" / screenshot).exists():
            print(f"MISSING screenshot: {screenshot}", file=sys.stderr)
            return 1
    print("README matches docs/results/*.json and all screenshots exist")
    return 0


if __name__ == "__main__":
    sys.exit(main())
