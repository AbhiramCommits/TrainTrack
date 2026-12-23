"""Render the README results section from docs/results/*.json.

Everything between the RESULTS markers is generated here. `verify_readme.py` checks
that the README still matches.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "docs" / "results"
README = PROJECT_ROOT / "README.md"
START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"
MIB = 1024 * 1024


def load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / name).read_text())


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def render_training(training: dict[str, Any]) -> list[str]:
    evaluation = training["eval_on_best"]
    rows = training["dataset_snapshot"]["row_count"]
    lines = [
        "### Training runs",
        "",
        f"{training['completed_runs']} runs of a small CNN on MNIST ({rows:,} images), submitted through "
        "the API and trained by the worker on the laptop's GPU "
        "([data](docs/results/training_runs.json)):",
        "",
        "| Run | Optimizer | Learning rate | Batch | Epochs | Wall time (s) | Val accuracy | Test accuracy |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in training["runs"]:
        hyper = run["hyperparams"]
        lines.append(
            f"| `{run['run_id'][:8]}` | {hyper['optimizer']} | {hyper['lr']} | {hyper['batch_size']} | "
            f"{run['epochs']} | {run['wall_clock_seconds']:.1f} | {percent(run['val_accuracy'])} | "
            f"{percent(run['test_accuracy'])} |"
        )
    artifacts = training["artifacts"]
    lines += [
        "",
        f"The run with the best validation accuracy, `{training['best_run']['run_id'][:8]}`, was scored "
        f"again by a separate evaluation job: {percent(evaluation['accuracy'])} accuracy and "
        f"{percent(evaluation['macro_f1'])} macro F1 on {evaluation['num_test_samples']:,} test images.",
        "",
        f"The store kept {artifacts['unique_artifacts']} artifacts in "
        f"{artifacts['stored_bytes'] / MIB:.2f} MiB. Storing identical files once saved "
        f"{percent(artifacts['dedupe_ratio'])} of the bytes written.",
        "",
    ]
    return lines


def render_k8s(k8s: dict[str, Any]) -> list[str]:
    lines = [
        "### Kubernetes",
        "",
        f"{len(k8s['runs'])} training runs as Kubernetes Jobs on a local kind cluster, on the CPU "
        "([data](docs/results/k8s_runs.json)). There was one worker, so the second run waited for the "
        "first:",
        "",
        "| Run | Waiting in queue (s) | Submit to pod running (s) | Pod running (s) | Total (s) "
        "| Test accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for run in k8s["runs"]:
        lines.append(
            f"| `{run['run_id'][:8]}` | {run['queue_wait_seconds']:.2f} | "
            f"{run['scheduling_latency_seconds']:.2f} | {run['pod_execution_seconds']:.2f} | "
            f"{run['end_to_end_seconds']:.2f} | {percent(run['test_accuracy'])} |"
        )
    valid = "accepted" if k8s["gpu_manifest_dry_run"]["validated"] else "rejected"
    lines += [
        "",
        "**NVIDIA GPU jobs are dry-run only.** The API server "
        f"{valid} the manifest that requests `nvidia.com/gpu`, but no job has run on such a node.",
        "",
    ]
    return lines


def render_benchmark(benchmark: dict[str, Any]) -> list[str]:
    parameters = benchmark["parameters"]
    lines = [
        "### Scheduler throughput",
        "",
        f"{parameters['runs_per_configuration']} jobs that do nothing, sent by "
        f"{parameters['submitters']} clients, then worked off by 1, 2 or 4 workers "
        "([data](docs/results/benchmark.json)). One pass each on a laptop, so treat these as rough:",
        "",
        "| Workers | Submitted per second | Submit p50 (ms) | Submit p95 (ms) | Finished per second |",
        "|---:|---:|---:|---:|---:|",
    ]
    for config in benchmark["configurations"]:
        latency = config["submission_latency_ms"]
        lines.append(
            f"| {config['workers']} | {config['submission_throughput_rps']:.1f} | "
            f"{latency['p50_ms']:.1f} | {latency['p95_ms']:.1f} | {config['drain_throughput_rps']:.1f} |"
        )
    lines.append("")
    return lines


def render_reliability(reliability: dict[str, Any]) -> list[str]:
    return [
        "### Failures",
        "",
        f"A job that always fails was tried {reliability['attempts_observed']} times, as configured, with "
        f"{reliability['observed_retry_delay_seconds']:.1f} s between the attempts. It ended as "
        f"`{reliability['status']}` with {reliability['dlq_messages']} message in the dead-letter queue "
        "([data](docs/results/reliability.json)).",
        "",
    ]


def build_section() -> str:
    lines = [START, "", "## Results", ""]
    lines += render_training(load("training_runs.json"))
    lines += render_k8s(load("k8s_runs.json"))
    lines += render_benchmark(load("benchmark.json"))
    lines += render_reliability(load("reliability.json"))
    lines.append(END)
    return "\n".join(lines)


def main() -> None:
    text = README.read_text()
    if START not in text or END not in text:
        raise SystemExit("README is missing RESULTS markers")
    before, _, remainder = text.partition(START)
    _, _, after = remainder.partition(END)
    README.write_text(before + build_section() + after)
    print("README results section updated from docs/results/*.json")


if __name__ == "__main__":
    main()
