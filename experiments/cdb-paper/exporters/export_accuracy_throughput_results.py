r"""Export GSM8K accuracy, throughput, and exit-depth measurements for the paper figures.

Reads the lm-eval results produced by ``experiments/cdb-paper/ablations/accuracy_throughput.sh``.
Each result references its corresponding timing and exit-depth files.
Repeated evaluations with identical configurations are grouped together.

Example (Bash):
    shopt -s globstar
    uv run python experiments/cdb-paper/exporters/export_accuracy_throughput_results.py \
        outputs/ablations/accuracy-throughput/**/results_*.json \
        --output docs/paper/figs/accuracy/accuracy_throughput_loopsgl.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from _throughput import fingerprint, json_key, positive_int, sidecar_path

TASK = "gsm8k_cot"
ACCURACY = "exact_match,flexible-extract"
COUNTS = ("successful_requests", "total_input_tokens", "total_output_tokens", "num_retracted_reqs")
RATES = ("request_throughput", "input_throughput", "output_throughput", "total_throughput")


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def model_name(model_path: str) -> str:
    name = model_path.lower()
    for fragment, model in (
        ("ouro-1.4b-thinking", "ouro-thinking"),
        ("ouro-1.4b", "ouro"),
        ("huginn", "huginn"),
    ):
        if fragment in name:
            return model
    raise ValueError(f"Unsupported paper model: {model_path}")


def normalize(key: str, value: Any) -> Any:
    if key == "dtype":
        return str(value).removeprefix("torch.")
    if key == "json_model_override_args" and isinstance(value, str):
        return json.loads(value)
    return value


def check_model_args(args: dict[str, Any], timing: dict[str, Any]) -> None:
    config, adapter = timing["config"], timing["adapter_config"]
    for key, submitted in args.items():
        if key in {"timing_output", "exit_depth_output", "device", "startup_timeout"}:
            continue
        if key in {"loop_steps", "prefill_loop_steps", "exit_threshold"}:
            effective = config["loop_params"][key]
        elif key in {"refill", "min_coda_batch_size", "disable_lookahead_exit", "cpp_scheduler"}:
            effective = config["cdb_config"][key]
        elif key == "tp_size":
            effective = config["tp_info"]["size"]
        elif key in adapter:
            effective = adapter[key]
        else:
            mapped = {"pretrained": "model_path", "max_model_len": "max_seq_len_override"}.get(
                key, key
            )
            if mapped not in config:
                raise ValueError(f"Cannot verify submitted model argument {key}")
            effective = config[mapped]
        if submitted is None and key in {
            "loop_steps",
            "prefill_loop_steps",
            "max_model_len",
            "max_seq_len_override",
            "scheduler",
            "loop_cache_policy",
            "cuda_graph_max_bs_prefill",
        }:
            continue
        if key == "min_free_slots_delay" and submitted is not None:
            submitted = min(submitted, config["max_running_req"])
            submitted = submitted if submitted > 1 else None
        if normalize(key, submitted) != normalize(key, effective):
            raise ValueError(
                f"Model argument {key} disagrees with timing: {submitted!r} != {effective!r}"
            )


def check_measurement(row: dict[str, Any]) -> None:
    for key in COUNTS:
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError(f"Invalid measurement count: {key}={row[key]!r}")
    positive_int(row["successful_requests"], "successful_requests")
    elapsed = row["total_latency"]
    if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Generation time must be finite and positive")
    numerators = (
        row["successful_requests"],
        row["total_input_tokens"],
        row["total_output_tokens"],
        row["total_input_tokens"] + row["total_output_tokens"],
    )
    for key, numerator in zip(RATES, numerators, strict=True):
        if not math.isclose(row[key], numerator / elapsed, rel_tol=1e-9):
            raise ValueError(f"{key} disagrees with counts and elapsed time")


def load_run(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    result = read_json(path)
    if set(result["results"]) != {TASK}:
        raise ValueError(f"{path}: select one scored {TASK} evaluation")
    args = result["config"]["model_args"]
    timing_path = sidecar_path(path, args["timing_output"])
    depth_path = sidecar_path(path, args["exit_depth_output"])
    timing, depths = read_json(timing_path), read_json(depth_path)
    if timing["task"] != TASK or set(depths["tasks"]) != {TASK}:
        raise ValueError(f"{path}: measurement tasks disagree with the scored task")
    check_model_args(args, timing)
    if str(result["config"]["batch_size"]) != str(timing["adapter_config"]["batch_size"]):
        raise ValueError(f"{path}: evaluator batch size disagrees with timing")
    seed = result["config"].get("torch_seed")
    if seed is not None and seed != timing["warmup"]["seed"]:
        raise ValueError(f"{path}: evaluator seed disagrees with timing")
    total = timing["total"]
    check_measurement(total)
    if not timing["batches"]:
        raise ValueError("A timed evaluation must contain measured batches")
    for batch in timing["batches"]:
        check_measurement(batch)
    for key in (*COUNTS, "total_latency"):
        if not math.isclose(
            total[key], sum(batch[key] for batch in timing["batches"]), rel_tol=1e-9
        ):
            raise ValueError(f"Aggregate {key} disagrees with measured batches")
    expected = result["n-samples"][TASK]["effective"] * result["configs"][TASK].get("repeats", 1)
    if total["successful_requests"] != expected:
        raise ValueError(f"{path}: measured request count disagrees with the scored evaluation")
    depth = depths["tasks"][TASK]
    histogram = depth["exit_depth_counts"]
    cap = positive_int(timing["config"]["loop_params"]["loop_steps"], "loop_steps")
    for key, count in histogram.items():
        if str(int(key)) != key or not 1 <= int(key) <= cap or type(count) is not int or count < 0:
            raise ValueError(f"Invalid decode histogram entry {key}: {count}")
        if timing["config"]["loop_params"]["exit_threshold"] is None and count and int(key) != cap:
            raise ValueError(f"{path}: fixed-depth histogram disagrees with its loop count")
    tokens = sum(histogram.values())
    if (
        depth["decode_tokens"] != tokens
        or tokens != total["total_output_tokens"] - total["successful_requests"]
    ):
        raise ValueError(f"{path}: decode histogram disagrees with generated token counts")
    model = model_name(timing["config"]["model_path"])
    if (
        model.startswith("ouro")
        and timing["config"]["loop_params"]["exit_threshold"] is not None
        and histogram.get("1", 0)
    ):
        raise ValueError("Ouro early-exit evaluations must not exit at depth 1")
    accuracy = result["results"][TASK][ACCURACY]
    if (
        not isinstance(accuracy, (int, float))
        or not math.isfinite(accuracy)
        or not 0 <= accuracy <= 1
    ):
        raise ValueError(f"{path}: invalid scored accuracy")
    evaluation = {
        key: value
        for key, value in result["config"].items()
        if key not in {"model_args", "batch_sizes"}
    }
    for key in ("system_instruction", "fewshot_as_multiturn", "chat_template"):
        evaluation[key] = result.get(key)
    config = {key: normalize(key, value) for key, value in timing["config"].items()}
    config["loop_params"] = dict(config["loop_params"])
    config["loop_params"].setdefault("prefill_loop_steps", config["loop_params"]["loop_steps"])
    task_config = dict(result["configs"][TASK])
    # lm-eval copies model arguments, including output paths, into task metadata.
    task_config["metadata"] = {
        key: value
        for key, value in (task_config.get("metadata") or {}).items()
        if key not in args or value != args[key]
    }
    identity = {
        "model": model,
        "task": TASK,
        "task_config": task_config,
        "evaluation_config": evaluation,
        "measurement_config": {"config": config, "adapter_config": timing["adapter_config"]},
    }
    run = {
        **total,
        "metrics": result["results"][TASK],
        "decode_tokens": tokens,
        "exit_depth_counts": histogram,
        "mean_decode_depth": (
            sum(int(d) * n for d, n in histogram.items()) / tokens if tokens else None
        ),
        "warmup": timing["warmup"],
        "batches": timing["batches"],
        "sources": {
            "result": fingerprint(path),
            "timing": fingerprint(timing_path),
            "depths": fingerprint(depth_path),
        },
    }
    return identity, run


def build_results(paths: list[Path]) -> dict[str, Any]:
    if not paths:
        raise ValueError("Select at least one scored result")
    groups: dict[str, dict[str, Any]] = {}
    seen_results, seen_timing, seen_depths = set(), set(), set()
    sources: dict[str, dict[str, str]] = {}
    for path in paths:
        identity, run = load_run(path.resolve())
        refs = run["sources"]
        if (
            refs["result"]["sha256"] in seen_results
            or refs["timing"]["path"] in seen_timing
            or refs["depths"]["path"] in seen_depths
        ):
            raise ValueError(f"Duplicate evaluation input: {path}")
        seen_results.add(refs["result"]["sha256"])
        seen_timing.add(refs["timing"]["path"])
        seen_depths.add(refs["depths"]["path"])
        for ref in refs.values():
            sources[ref["path"]] = ref
        entry = groups.setdefault(json_key(identity), {**identity, "runs": []})
        entry["runs"].append(run)
    configurations = []
    for key in sorted(groups):
        entry = groups[key]
        runs = entry["runs"]
        means = [run["mean_decode_depth"] for run in runs]
        summary = {
            "repeats": len(runs),
            "accuracy": statistics.mean(run["metrics"][ACCURACY] for run in runs),
            "mean_decode_depth": None if None in means else statistics.mean(means),
        }
        for rate in RATES:
            values = [run[rate] for run in runs]
            summary[rate] = statistics.mean(values)
            summary[f"{rate}_std"] = statistics.stdev(values) if len(values) > 1 else None
        entry["summary"] = summary
        configurations.append(entry)
    return {
        "export_metadata": {
            "exported_utc": datetime.now(timezone.utc).isoformat(),
            "sources": list(sources.values()),
        },
        "configurations": configurations,
    }


def cli_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", nargs="+", type=Path, help="Explicitly selected lm-eval result JSON files."
    )
    parser.add_argument("--output", type=Path, required=True, help="Paper-format figure JSON.")
    args = parser.parse_args()
    export = build_results(args.results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(export, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(export['configurations'])} configurations to {args.output}")


if __name__ == "__main__":
    cli_main()
