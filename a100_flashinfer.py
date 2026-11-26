"""Run AutoKernel's single-kernel experiment loop for SM80 FlashInfer GEMM."""

import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT.parent.parent))

import orchestrate
from harness.provider import ModelError
from harness.run import CONTRACT, PROBE, git, init_workspace, main, proposal, workspace_commit


def probe(model):
    return model([{"role": "user", "content": PROBE}])


def throughput(result):
    rates = [2 * row["M"] * 2048**2 / (row["latency_us"] * 1e6) for row in result["rows"]]
    return math.exp(math.fsum(map(math.log, rates)) / len(rates))


def tune(run):
    workspace = run.directory / "workspace"
    init_workspace(workspace)
    source = workspace / "candidate.cu"
    program = (ROOT / "program.md").read_text().split("### B4. Single-kernel experiment loop", 1)[1]
    program = program.split("#### 8.", 1)[0]
    orchestrate.WORKSPACE = run.directory / "orchestration"
    orchestrate.STATE_PATH = orchestrate.WORKSPACE / "orchestration_state.json"
    orchestrate.RESULTS_DIR = orchestrate.WORKSPACE / "results"
    state = orchestrate._initialize_state_from_plan({
        "kernels_to_optimize": [{"file": "candidate.cu", "op_type": "gemm", "rank": 1}],
    })
    orchestrate.cmd_record(state, source.name, throughput(run.baseline), "keep", "Starter")
    timings = "\n".join(f"M={row['M']}: {row['latency_us']:.3f} us"
                        for row in run.baseline["rows"])
    while run.remaining:
        parent = git(workspace, "rev-parse", "HEAD")
        prompt = (
            f"AutoKernel's experiment loop for context:\n{program}\n"
            "Use the hypothesis and single-file edit steps. The runner will commit, evaluate, "
            "decide keep or revert using the seven-workload score with a 1% threshold, and "
            "record the result. A positive performance score is the normalized geometric mean "
            "speedup, not TFLOP/s. The experiment budget is fixed.\n"
            f"Starter timings:\n{timings}\nRecent experiments:\n{run.history()}\n"
            f"Current kept file:\n```cpp\n{source.read_text()}```\n"
            "Write a brief hypothesis followed by the complete candidate.cu in a single cpp fence."
        )
        try:
            notes, candidate = proposal(run.model([
                {"role": "system", "content": CONTRACT}, {"role": "user", "content": prompt},
            ]))
        except ModelError as exc:
            run.failure(exc)
            orchestrate.cmd_record(state, source.name, 0, "failed", str(exc))
            continue
        source.write_text(candidate)
        commit = workspace_commit(workspace, source.name, f"Experiment {len(run.records) + 1}")
        evaluation, result = run.submit(candidate, notes, commit, parent)
        if result["decision"] == "revert":
            subprocess.run(["git", "-C", str(workspace), "reset", "--keep", parent], check=True)
        status = result["decision"] if result["passed"] else "failed"
        rate = throughput(evaluation) if result["passed"] else 0
        orchestrate.cmd_record(state, source.name, rate, status, notes)


if __name__ == "__main__":
    sys.exit(main(only_agent="autokernel"))
