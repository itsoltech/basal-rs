"""Compare offline Mini → Edge → Max → human policies on grouped predictions."""

import argparse
import hashlib
import json
import math
from bisect import bisect_right
from itertools import product
from pathlib import Path

MODELS = ("mini", "edge", "max")
MEASURES = ("confidence", "margin", "entropy")
POLICIES = {"cascade": MODELS, **{f"{model}_review": (model,) for model in MODELS}}
OPTIONS = 10
MASS_TOLERANCE = (OPTIONS + 2) * 2**-23  # FP32, as in cascade_answer.rs
PRIMARY = {"max_error": 0.05, "review_ms": 1000}
PENALTIES_MS = (PRIMARY["review_ms"], 0, 100, 10000)
LIMITS = {
    "max_error": (PRIMARY["max_error"], 0.01, 0.10),
    "max_human_share": (0, 0.01, 0.05, 0.10, 0.20),
    "max_mean_cost_ms": (10, 25, 50, 100, 250, 500),
}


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
    if not isinstance(row, dict) or row.keys() != {"id", "group", "split", "gold", *MODELS}:
        raise ValueError("expected exactly id, group, split, gold, mini, edge, max")
    for field in ("id", "group", "gold"):
        check_key(row[field], field)
    if row["split"] not in ("fit", "holdout"):
        raise ValueError("split must be fit or holdout")

    fields = {"choice", "confidence", "ms", "probs"}
    options = None
    for model in MODELS:
        score = row[model]
        if not isinstance(score, dict) or score.keys() != fields:
            raise ValueError(f"{model} must have exactly choice, confidence, ms, probs")
        check_key(score["choice"], f"{model}.choice")
        for field in ("confidence", "ms"):
            value = score[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{model}.{field} must be a positive finite number")

        probs = score["probs"]
        if not isinstance(probs, dict) or len(probs) != OPTIONS:
            raise ValueError(f"{model}.probs must have {OPTIONS} options")
        if options is None:
            options = tuple(probs)
        elif tuple(probs) != options:
            raise ValueError(f"{model}.probs differs in option keys or order")
        if row["gold"] not in probs:
            raise ValueError("gold must be an option")
        for key, p in probs.items():
            check_key(key, f"{model}.probs key")
            if type(p) not in (int, float) or not 0 <= p <= 1:
                raise ValueError(f"{model}.probs values must be numbers in [0, 1]")
        if abs(math.fsum(probs.values()) - 1) > MASS_TOLERANCE:
            raise ValueError(f"{model}.probs must sum to 1 within FP32 tolerance")
        first = max(probs, key=probs.get)
        if score["choice"] != first or score["confidence"] != probs[first]:
            raise ValueError(f"{model} choice and confidence must match the first maximum")


def measures(score, gold):
    probabilities = sorted(score["probs"].values(), reverse=True)
    mass = math.fsum(probabilities)
    normalized = (p / mass for p in probabilities if p > 0)
    entropy = -math.fsum(p * math.log(p) for p in normalized)
    # A uniform distribution has exactly zero confidence under this measure.
    uniform = probabilities[0] == probabilities[-1]
    return {
        "ms": score["ms"],
        "error": score["choice"] != gold,
        "confidence": score["confidence"],
        "margin": probabilities[0] - probabilities[1],
        "entropy": 0.0 if uniform else max(0.0, 1 - entropy / math.log(OPTIONS)),
    }


def read_predictions(path):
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
                scores = {model: measures(row[model], row["gold"]) for model in MODELS}
                splits[split].append({"group": row["group"], **scores})
            except (ValueError, OverflowError, RecursionError) as exc:
                raise ValueError(f"predictions.jsonl:{line_no}: {exc}") from exc
    if not all(splits.values()):
        raise ValueError("predictions.jsonl must contain both fit and holdout rows")
    return splits, digest.hexdigest()


def candidates(rows, model, measure):
    values = sorted({row[model][measure] for row in rows})
    last = len(values) - 1
    return sorted({values[i * last // 8] for i in range(9)} | {1.0})


def route(row, measure, thresholds, times):
    for model, threshold in thresholds:
        score = row[model]
        times.append(score["ms"])
        if score[measure] >= threshold:
            return model
    return None


def totals(n, model_ms, calls, human, errors):
    automated = n - human
    return {
        "automated": automated,
        "coverage": automated / n,
        "errors": errors,
        "error_rate": errors / automated if automated else None,
        "accuracy": (automated - errors) / automated if automated else None,
        "human": human,
        "human_share": human / n,
        "calls": calls,
        "model_ms": model_ms,
        "mean_model_ms": model_ms / n,
    }


def trials(rows, measure, models, grid):
    # The final threshold changes only acceptance, never the models called.
    last = models[-1]
    limits = grid[last]
    for prefix in product(*(grid[model] for model in models[:-1])):
        fixed = tuple(zip(models[:-1], prefix))
        accept_all = fixed + ((last, 0),)
        rejected = [0] * (len(limits) + 1)
        rejected_errors = [0] * len(rejected)
        times = []
        errors = 0
        for row in rows:
            model = route(row, measure, accept_all, times)
            score = row[model]
            errors += score["error"]
            if model == last:
                # First threshold strictly above the score, or the never-rejected bin.
                index = bisect_right(limits, score[measure])
                rejected[index] += 1
                rejected_errors[index] += score["error"]
        model_ms = math.fsum(times)
        human = 0
        for index, threshold in enumerate(limits):
            human += rejected[index]
            errors -= rejected_errors[index]
            result = totals(len(rows), model_ms, len(times), human, errors)
            yield fixed + ((last, threshold),), result


def cost_and_target(result, point):
    cost = result["model_ms"] + point["review_ms"] * result["human"]
    if not math.isfinite(cost):
        raise ValueError("total cost overflow")
    mean = cost / (result["automated"] + result["human"])
    if not result["automated"]:
        met = None
    elif "max_error" in point:
        met = result["error_rate"] <= point["max_error"]
    elif "max_human_share" in point:
        met = result["human_share"] <= point["max_human_share"]
    else:
        met = mean <= point["max_mean_cost_ms"]
    return {"cost_ms": cost, "mean_cost_ms": mean, "target_met": met}


def select(results, point):
    best_rank = winner = None
    eligible = above_target = no_automation = 0
    for thresholds, result in results:
        metrics = cost_and_target(result, point)
        if not result["automated"]:
            no_automation += 1
        elif not metrics["target_met"]:
            above_target += 1
        else:
            eligible += 1
            rank = metrics["cost_ms"], result["calls"], thresholds
            if "max_error" not in point:
                rank = (result["error_rate"], *rank)
            if best_rank is None or rank < best_rank:
                best_rank, winner = rank, dict(thresholds)
    return {
        **point,
        "thresholds": winner,
        "eligible": eligible,
        "above_target": above_target,
        "no_automation": no_automation,
    }


def fit(rows, measure):
    grid = {model: candidates(rows, model, measure) for model in MODELS}
    points = [
        {limit: value, "review_ms": penalty}
        for penalty in PENALTIES_MS
        for limit, values in LIMITS.items()
        for value in values
    ]
    policies = {}
    for name, models in POLICIES.items():
        results = list(trials(rows, measure, models, grid))
        policies[name] = [select(results, point) for point in points]
    return {"grid": grid, "policies": policies}


def group_risk(groups, automated, errors):
    rates = [wrong / count for count, wrong in groups.values() if count]
    affected = sum(rate > 0 for rate in rates)
    sensitivity = None
    if len(rates) >= 2:
        # Delete a whole group, including any questions sent to human review.
        omitted = [(errors - wrong) / (automated - count) for count, wrong in groups.values()]
        n = len(omitted)
        mean = math.fsum(omitted) / n
        sensitivity = {
            "min": min(omitted),
            "max": max(omitted),
            "jackknife_se": math.sqrt((n - 1) / n * math.fsum((v - mean) ** 2 for v in omitted)),
        }
    return {
        "groups_with_automation": len(rates),
        "groups_with_errors": affected,
        "affected_group_share": affected / len(rates) if rates else None,
        "mean_group_error_rate": math.fsum(rates) / len(rates) if rates else None,
        "leave_one_group_out_error_rate": sensitivity,
    }


def replay(rows, measure, thresholds):
    levels = {model: {"accepted": 0, "errors": 0} for model, _ in thresholds}
    times, groups = [], {}
    for row in rows:
        # Keep [automated, errors] even for groups routed entirely to review.
        group = groups.setdefault(row["group"], [0, 0])
        model = route(row, measure, thresholds, times)
        if model is not None:
            error = row[model]["error"]
            group[0] += 1
            group[1] += error
            levels[model]["accepted"] += 1
            levels[model]["errors"] += error
    n = len(rows)
    remaining = n
    for level in levels.values():
        level["reached"] = remaining
        remaining -= level["accepted"]
        level["accepted_share"] = level["accepted"] / n
        level["forwarded_share"] = remaining / n
    errors = sum(level["errors"] for level in levels.values())
    return {
        **totals(n, math.fsum(times), len(times), remaining, errors),
        **group_risk(groups, n - remaining, errors),
        "levels": levels,
    }


def add_results(report, split, rows):
    summary = {"rows": len(rows), "groups": len({row["group"] for row in rows})}
    for model in MODELS:
        result = replay(rows, "confidence", ((model, 0),))
        summary[f"always_{model}"] = {**result, **cost_and_target(result, PRIMARY)}
    report[split] = summary
    baseline = summary["always_max"]["model_ms"]
    for measure, comparison in report["measures"].items():
        cache = {}
        for points in comparison["policies"].values():
            for point in points:
                if point["thresholds"] is None:
                    point[split] = None
                    continue
                rule = tuple(point["thresholds"].items())
                if rule not in cache:
                    cache[rule] = replay(rows, measure, rule)
                result = cache[rule]
                metrics = cost_and_target(result, point)
                point[split] = {
                    **result,
                    **metrics,
                    "model_ms_ratio_to_always_max": result["model_ms"] / baseline,
                    "cost_ms_ratio_to_always_max": metrics["cost_ms"] / baseline,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measurement-artifacts", type=Path, required=True, help="directory with predictions.jsonl"
    )
    parser.add_argument("--out", type=Path, required=True, help="new JSON report")
    args = parser.parse_args()
    try:
        splits, digest = read_predictions(args.measurement_artifacts / "predictions.jsonl")
        report = {
            "analysis": "exploratory",
            "certified": False,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "predictions_sha256": digest,
            "parameters": {
                "models": MODELS,
                "options": OPTIONS,
                "primary": PRIMARY,
                "penalties_ms": PENALTIES_MS,
                "limits": LIMITS,
            },
            "measures": {measure: fit(splits["fit"], measure) for measure in MEASURES},
        }
        for split, rows in splits.items():
            add_results(report, split, rows)
        data = json.dumps(report, indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(data + "\n")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
