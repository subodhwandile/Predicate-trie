"""Repeat the ordering study across independently seeded rule and event sets."""

import argparse
import itertools
import json
import random
import statistics
import time
from pathlib import Path

from benchmarks import unified as u


WORKLOADS = {
    "diverse": u.generate_diverse,
    "clustered": u.generate_clustered,
    "mixed": u.generate_mixed,
}
LABELS = {
    "k-index": "Counting",
    "attr-alpha": "Gryphon-style alphabetical",
    "fixed": "Gryphon-style configured",
    "range-first": "Range-first",
    "random": "Random",
    "canonical": "Canonical alphabetical",
    "canonical-freq": "Frequency",
    "canonical-sel": "Selectivity",
}
FOCUS = ("canonical", "canonical-freq", "canonical-sel")
ALIASES = ("latency", "alatency", "zlatency")
FIXED_ORDERS = tuple(itertools.permutations(("region", "cpu", "latency")))


def seeded(generator, seed, size):
    state = random.getstate()
    try:
        random.seed(seed)
        return generator(size)
    finally:
        random.setstate(state)


def brute_force(predicates):
    conditions = [
        [(attr, u._OPS_DOLLAR[op], value)
         for attr, spec in rule.items()
         for op, value in (spec if isinstance(spec, dict) else {"$eq": spec}).items()]
        for rule in predicates
    ]

    def match(event):
        return [pid for pid, rule in enumerate(conditions)
                if all(attr in event and test(event[attr], value)
                       for attr, test, value in rule)]
    return match


def build(index, predicates):
    for rule in predicates:
        index.add(rule)
    return index


def validate(index, events, expected, label):
    for event_id, (event, reference) in enumerate(zip(events, expected)):
        if sorted(index.match(event)) != reference:
            raise ValueError(f"{label}: match mismatch on event {event_id}")


def measure(index, events, expected, label):
    validate(index, events, expected, label)
    return ({"visited": u.count_nodes_visited(index, events), "nodes": index.node_count()}
            if isinstance(index, u.VariantTrie) else {})


def canonical(predicates, sample):
    return {
        "canonical": u.VariantTrie("canonical"),
        "canonical-freq": u.VariantTrie("canonical-freq", freq_map=u.compute_freq_map(predicates)),
        "canonical-sel": u.VariantTrie("canonical-sel", sel_map=u.estimate_pass_rates(predicates, sample)),
    }


def timing(methods, events, repetitions, seed):
    order = list(methods)
    rng = random.Random(seed)
    times = {key: [] for key in order}
    for _ in range(repetitions):
        rng.shuffle(order)
        for key in order:
            match = methods[key]
            start = time.perf_counter()
            for event in events:
                match(event)
            times[key].append(time.perf_counter() - start)
    return times


def diagnostics(predicates, events, sample, expected):
    def renamed(rows, alias):
        return [{alias if k == "latency" else k: v for k, v in row.items()} for row in rows]

    def inspect(name, index, rules=predicates, observations=events):
        return measure(build(index, rules), observations, expected, name)["visited"]

    enumeration = {
        "-".join(order): inspect("-".join(order), u.VariantTrie(
            "gryphon-best", {attr: rank for rank, attr in enumerate(order)}))
        for order in FIXED_ORDERS
    }
    renaming = {}
    for alias in ALIASES:
        rules = renamed(predicates, alias)
        observations = renamed(events, alias)
        renaming[alias] = {
            name: inspect(f"{alias}/{name}", index, rules, observations)
            for name, index in canonical(rules, renamed(sample, alias)).items()
        }
    split = {tier: inspect(tier, u.VariantTrie("canonical-rev-" + tier))
             for tier in ("EQ", "range")}
    return {"enumeration": enumeration, "renaming": renaming, "split_tier": split}


def trial(workload, size, n_events, repetitions, predicate_seed, event_seed, sample_seed,
          include_diagnostics=False):
    predicates = seeded(WORKLOADS[workload], predicate_seed, size)
    events = seeded(u.generate_events, event_seed, n_events)
    sample = seeded(u.generate_events, sample_seed, u.SEL_SAMPLE_SIZE)
    reference = brute_force(predicates)
    expected = [reference(event) for event in events]
    priority = u._GRYPHON_BEST_CLUSTERED if workload == "clustered" else u._GRYPHON_BEST_MIXED
    methods = {
        "k-index": u.KIndexCounting(),
        "attr-alpha": u.VariantTrie("attr-alpha"),
        "fixed": u.VariantTrie("gryphon-best", priority),
        "range-first": u.VariantTrie("range-first"),
        "random": u.VariantTrie("random"),
        **canonical(predicates, sample),
    }
    metrics = {name: measure(build(index, predicates), events, expected, name)
               for name, index in methods.items()}
    times = timing({"brute-force": reference, **{key: index.match for key, index in methods.items()}},
                   events, repetitions, event_seed)
    row = {"methods": metrics, "seconds": times,
           "mean_matches": statistics.mean(map(len, expected))}
    if include_diagnostics:
        row.update(diagnostics(predicates, events, sample, expected))
    return row


def run(sizes, n_events, repetitions, seed_count):
    triplets = [(42, 99, 7), *(tuple(range(i, i + 3)) for i in range(100, 100 + 3 * (seed_count - 1), 3))]
    seeds = [dict(zip(("predicate_seed", "event_seed", "sample_seed"), t)) for t in triplets]
    results = {"hardware": u.hardware_info(), "commit": u.git_commit_hash(),
               "sizes": sizes, "events": n_events, "repetitions": repetitions,
               "sample_size": u.SEL_SAMPLE_SIZE, "seeds": seeds, "workloads": {}}
    print(json.dumps({k: v for k, v in results.items() if k != "workloads"}), flush=True)
    for workload in WORKLOADS:
        results["workloads"][workload] = {}
        for size in sizes:
            rows = []
            for s in seeds:
                row = trial(workload, size, n_events, repetitions, **s,
                            include_diagnostics=workload == "mixed" and size == sizes[-1])
                rows.append(row)
                print(json.dumps({"workload": workload, "size": size, **s,
                                  "correctness": "OK", **row}), flush=True)
            results["workloads"][workload][str(size)] = rows
    return results


def speedups(rows, method):
    return [base / measured for row in rows
            for base, measured in zip(row["seconds"]["brute-force"], row["seconds"][method])]


def spread(values, digits=1):
    return f"{min(values):,.{digits}f}--{max(values):,.{digits}f}"


def values(rows, method, field):
    return [row["methods"][method][field] for row in rows]


def exports(results, out):
    sizes = results["sizes"]
    max_size = sizes[-1]
    data = results["workloads"]
    macro = {"seeds": len(results["seeds"]), "sizes": " and ".join(f"{n:,}" for n in sizes),
             "maxsize": f"{max_size:,}", "events": f"{results['events']:,}",
             "repetitions": results["repetitions"], "sample": f"{results['sample_size']:,}",
             **results["hardware"]}
    part = {"visits": [], "speedups": [], "diagnostics": []}
    for workload, by_size in data.items():
        for size, rows in by_size.items():
            lead = f"{workload.capitalize()} & {u.latex_int(int(size))}"
            cell = []
            for method in FOCUS:
                counts = values(rows, method, "visited")
                cell.append(f"{statistics.mean(counts):,.1f} $\\pm$ {statistics.stdev(counts):,.1f}")
            part["visits"].append(" & ".join([lead, *cell]))
            part["speedups"].append(" & ".join(
                [lead, *(spread(speedups(rows, method), 2) for method in LABELS)]))
    rows = data["mixed"][str(max_size)]
    frequency = values(rows, "canonical-freq", "visited")
    best = [min(row["enumeration"].values()) for row in rows]
    macro["fixedties"] = sum(a == b for a, b in zip(frequency, best))
    macro["fixedorders"] = len(FIXED_ORDERS)
    macro["freqselecties"] = sum(a == b for a, b in zip(frequency, values(rows, "canonical-sel", "visited")))
    for alias in ALIASES:
        part["diagnostics"].append(" & ".join([
            u.latex_escape(alias), *(spread([row["renaming"][alias][m] for row in rows]) for m in FOCUS)]))
    part["diagnostics"].append("Best fixed order & " + spread(best) + " & -- & --")
    for tier in ("EQ", "range"):
        part["diagnostics"].append(f"Reverse {tier} & " + spread([row["split_tier"][tier] for row in rows])
                                   + " & -- & --")
    clustered = data["clustered"][str(max_size)]
    macro["clusteredreduction"] = spread([100 * (1 - b / a) for a, b in zip(
        values(clustered, "canonical-freq", "visited"), values(clustered, "canonical-sel", "visited"))])
    write_tex(out / "results_macros.tex", [
        r"\expandafter\def\csname result@" + key + r"\endcsname{" + u.latex_escape(str(value)) + "}"
        for key, value in macro.items()] + [r"\newcommand{\R}[1]{\csname result@#1\endcsname}"])
    for name, rows in part.items():
        write_tex(out / f"table_{name}_rows.tex", [row + r" \\" for row in rows])


def write_tex(path, lines):
    path.write_text("% Generated by benchmarks.multiseed; do not edit.\n" + "\n".join(lines) + "\n")


def chart(results, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(WORKLOADS), figsize=(9, 2.8), sharey=True)
    for workload, ax in zip(WORKLOADS, axes):
        for method, color in zip(FOCUS, ("#30638e", "#d1495b", "#606c38")):
            x = results["sizes"]
            sets = [speedups(results["workloads"][workload][str(size)], method) for size in x]
            center = [statistics.median(s) for s in sets]
            ax.errorbar(x, center, yerr=[[c - min(s) for c, s in zip(center, sets)],
                                         [max(s) - c for c, s in zip(center, sets)]],
                        marker="o", capsize=3, label=LABELS[method], color=color)
        ax.set_title(workload.capitalize())
        ax.set_xlabel("Rules")
        ax.set_xticks(results["sizes"])
    axes[0].set_ylabel("Speedup over brute force")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(FOCUS))
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(out / "speedup_chart.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "speedup_chart.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--from-json", type=Path)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000])
    parser.add_argument("--events", type=int, default=300)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.seeds < 5 or min(*args.sizes, args.events, args.repetitions) < 1:
        parser.error("use at least five seeds and positive sizes, events, and repetitions")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.from_json:
        results = json.loads(args.from_json.read_text())
    else:
        results = run(sorted(set(args.sizes)), args.events, args.repetitions, args.seeds)
        (args.outdir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    exports(results, args.outdir)
    chart(results, args.outdir)


if __name__ == "__main__":
    main()
