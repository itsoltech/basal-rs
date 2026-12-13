"""Explore Mini 2.0 → Cortex Edge → Cortex Max → human thresholds on measured scores."""

import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

MODELS = ("mini", "edge", "max")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def check_key(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonblank string")
    value.encode("utf-8")  # Reject unpaired surrogates in JSON escapes.


def validate(row):
    fields = {"id", "group", "split", "gold", *MODELS}
    if not isinstance(row, dict) or row.keys() != fields:
        raise ValueError("expected exactly id, group, split, gold, mini, edge, max")
    for field in ("id", "group", "gold"):
        check_key(row[field], field)
    if row["split"] not in ("fit", "holdout"):
        raise ValueError("split must be fit or holdout")
    for model in MODELS:
        score = row[model]
        if not isinstance(score, dict) or score.keys() != {"choice", "confidence", "ms"}:
            raise ValueError(f"{model} must have exactly choice, confidence, ms")
        check_key(score["choice"], f"{model}.choice")
        for field in ("confidence", "ms"):
            value = score[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{model}.{field} must be a positive finite number")
        if score["confidence"] > 1:
            raise ValueError(f"{model}.confidence must not exceed 1")


def read_scores(path):
    splits = {"fit": [], "holdout": []}
    ids, groups = set(), {}
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for line_no, line in enumerate(source, 1):
            digest.update(line)
            try:
                row = json.loads(line.decode("utf-8"), object_pairs_hook=unique_object)
                validate(row)
                if row["id"] in ids:
                    raise ValueError("duplicate id")
                ids.add(row["id"])
                split = row["split"]
                if groups.setdefault(row["group"], split) != split:
                    raise ValueError("group appears in both splits")
                splits[split].append(row)
            except (ValueError, OverflowError, RecursionError) as exc:
                raise ValueError(f"scores.jsonl:{line_no}: {exc}") from exc
    if not all(splits.values()):
        raise ValueError("scores.jsonl must contain both fit and holdout rows")
    return splits, digest.hexdigest()


def candidates(rows, model):
    values = sorted({row[model]["confidence"] for row in rows})
    last = len(values) - 1
    return sorted({values[i * last // 8] for i in range(9)} | {1.0})


def replay(rows, thresholds, args):
    levels = {model: {"reached": 0, "accepted": 0, "errors": 0} for model in thresholds}
    error_groups = set()
    times = []
    for row in rows:
        for model, threshold in thresholds.items():
            score = row[model]
            level = levels[model]
            level["reached"] += 1
            times.append(score["ms"])
            if score["confidence"] >= threshold:
                level["accepted"] += 1
                if score["choice"] != row["gold"]:
                    level["errors"] += 1
                    error_groups.add(row["group"])
                break

    n = len(rows)
    for level in levels.values():
        level["accepted_share"] = level["accepted"] / n
        level["forwarded_share"] = (level["reached"] - level["accepted"]) / n
    automated = sum(level["accepted"] for level in levels.values())
    wrong = sum(level["errors"] for level in levels.values())
    error_rate = wrong / automated if automated else None
    human = n - automated
    model_ms = math.fsum(times)
    cost_ms = model_ms + args.review_ms * human
    if not math.isfinite(cost_ms):
        raise ValueError("total cost overflow")
    return {
        "automated": automated,
        "coverage": automated / n,
        "errors": wrong,
        "groups_with_errors": len(error_groups),
        "error_rate": error_rate,
        "accuracy": (automated - wrong) / automated if automated else None,
        "target_met": error_rate <= args.max_error if automated else None,
        "human": human,
        "human_share": human / n,
        "calls": len(times),
        "model_ms": model_ms,
        "cost_ms": cost_ms,
        "mean_cost_ms": cost_ms / n,
        "levels": levels,
    }


def select(rows, grid, args):
    best_rank = winner = None
    eligible = above_target = no_automation = 0
    for values in product(*grid.values()):
        thresholds = dict(zip(grid, values))
        result = replay(rows, thresholds, args)
        if not result["automated"]:
            no_automation += 1
        elif not result["target_met"]:
            above_target += 1
        else:
            eligible += 1
            rank = result["cost_ms"], result["calls"], values
            if best_rank is None or rank < best_rank:
                best_rank, winner = rank, thresholds
    return {
        "thresholds": winner,
        "eligible": eligible,
        "above_target": above_target,
        "no_automation": no_automation,
    }


def summarize(rows, search, args):
    result = {"rows": len(rows), "groups": len({row["group"] for row in rows})}
    for model in MODELS:
        result[f"always_{model}"] = replay(rows, {model: 0}, args)
    for name, selection in search.items():
        thresholds = selection["thresholds"]
        result[name] = replay(rows, thresholds, args) if thresholds else None
    if result["cascade"]:
        baseline = result["always_max"]["model_ms"]
        cascade = result["cascade"]
        cascade["model_ms_ratio_to_always_max"] = cascade["model_ms"] / baseline
        cascade["cost_ms_ratio_to_always_max"] = cascade["cost_ms"] / baseline
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measurement-artifacts", type=Path, required=True, help="directory with scores.jsonl"
    )
    parser.add_argument("--out", type=Path, required=True, help="new JSON report")
    parser.add_argument(
        "--max-error",
        type=float,
        default=0.1,
        help="empirical error target among automated answers (default 0.1)",
    )
    parser.add_argument(
        "--review-ms", type=float, default=0.0, help="penalty per human review in ms (default 0)"
    )
    args = parser.parse_args()
    if not 0 < args.max_error < 1:
        parser.error("--max-error must be in (0, 1)")
    if not math.isfinite(args.review_ms) or args.review_ms < 0:
        parser.error("--review-ms must be finite and nonnegative")
    try:
        splits, digest = read_scores(args.measurement_artifacts / "scores.jsonl")
        fit = splits["fit"]
        grid = {model: candidates(fit, model) for model in MODELS}
        search = {"cascade": select(fit, grid, args)}
        for model in MODELS:
            search[f"{model}_review"] = select(fit, {model: grid[model]}, args)
        report = {
            "analysis": "exploratory",
            "certified": False,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "scores_sha256": digest,
            "parameters": {
                "models": MODELS,
                "max_error": args.max_error,
                "review_ms": args.review_ms,
                "grid": grid,
            },
            "search": search,
            "fit": summarize(fit, search, args),
            "holdout": summarize(splits["holdout"], search, args),
        }
        data = json.dumps(report, indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(data + "\n")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
