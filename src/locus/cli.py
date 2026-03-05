from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

from . import analysis, evaluate, metrics, retrievers
from . import mine as mining
from . import tasks as task_store

COLUMNS = ["hit@1", "hit@5", "hit@10", "recall@10", "mrr"]
SYSTEMS = [*retrievers.NAMES, "agent"]


def load_config(path: Path, name: str) -> mining.RepoConfig:
    with path.open("rb") as handle:
        return mining.RepoConfig(name=name, **tomllib.load(handle)[name])


def mine(args: argparse.Namespace) -> None:
    config = load_config(args.config, args.repo)
    tasks, funnel = mining.mine(config, args.clone, args.cache, args.read_descriptions)
    out = args.tasks / f"{config.name}.jsonl"
    task_store.save(tasks, out)
    for stage, count in funnel.items():
        print(f"{count:>7}  {stage.replace('_', ' ')}")
    print(f"wrote {out}")


def build(name: str, args: argparse.Namespace, config: mining.RepoConfig) -> retrievers.Retriever:
    cache = args.index_cache / config.name
    if name != "agent":
        return retrievers.build(name, args.clone, cache, args.model)

    from .agent import Agent
    from .llm import ChatClient

    if not args.llm_model:
        raise SystemExit("the agent needs --llm-model and LOCUS_LLM_BASE_URL")
    return Agent(args.clone, ChatClient(args.llm_model), retrievers.build("path+bm25-file", args.clone, cache))


def run(args: argparse.Namespace) -> None:
    config = load_config(args.config, args.repo)
    tasks = evaluate.select(task_store.load(args.tasks / f"{config.name}.jsonl"), args.recent)
    for name in args.system:
        out = args.results / config.name / f"{name}.jsonl"
        evaluate.run(tasks, build(name, args, config), args.clone, config.source_suffixes, out)


def covered(results: dict[str, dict], ids: list[str]) -> dict[str, dict]:
    wanted = set(ids)
    complete = {name: rows for name, rows in results.items() if wanted <= rows.keys()}
    for name in results.keys() - complete.keys():
        print(f"(leaving out {name}: it has not been run on all {len(ids)} of these tasks)")
    return complete


def print_table(title: str, results: dict[str, dict], ids: list[str]) -> None:
    print(f"\n### {title}, n={len(ids)}\n")
    print("| System | " + " | ".join(COLUMNS) + " |")
    print("|---|" + "---|" * len(COLUMNS))
    summaries = {name: evaluate.table(rows, ids) for name, rows in results.items()}
    for name in sorted(summaries, key=lambda name: summaries[name]["hit@10"][0]):
        cells = [f"{mean:.3f} [{low:.3f}, {high:.3f}]" for mean, (low, high) in (summaries[name][c] for c in COLUMNS)]
        print(f"| {name} | " + " | ".join(cells) + " |")


def report(args: argparse.Namespace) -> None:
    config = load_config(args.config, args.repo)
    test = evaluate.select(task_store.load(args.tasks / f"{config.name}.jsonl"), args.recent)
    ids = [task.id for task in test]
    results = covered(
        {path.stem: evaluate.outcomes(path) for path in sorted((args.results / config.name).glob("*.jsonl"))}, ids
    )

    scope = f"the {args.recent} most recent test tasks" if args.recent else "all test tasks"
    print_table(f"{config.slug}: {scope}", results, ids)
    unnamed = [task.id for task in test if not task.names_gold_file]
    print_table(f"{config.slug}: report does not name a fixed file", results, unnamed)

    spenders = {name: rows for name, rows in results.items() if "prompt_tokens" in next(iter(rows.values()))}
    for name, rows in spenders.items():
        chosen = [rows[i] for i in ids]
        prompt = metrics.mean([row["prompt_tokens"] for row in chosen])
        completion = metrics.mean([row["completion_tokens"] for row in chosen])
        dollars = (prompt * args.input_price + completion * args.output_price) / 1_000_000
        print(f"\n{name}: {metrics.mean([row['steps'] for row in chosen]):.1f} steps, "
              f"{prompt:,.0f} prompt and {completion:,.0f} completion tokens, "
              f"{metrics.mean([row['seconds'] for row in chosen]):.1f} s, ${dollars:.4f} per task; "
              f"submitted an answer on {metrics.mean([float(row['submitted']) for row in chosen]):.0%} of tasks")

    if args.compare:
        ours, theirs = args.compare
        print(f"\n### {ours} minus {theirs}, paired over {len(ids)} tasks\n")
        print("| Measure | Difference | 95% interval | Resamples with the sign flipped |")
        print("|---|---|---|---|")
        for column in COLUMNS:
            a = [metrics.measures(metrics.Outcome(i, results[ours][i]["gold_ranks"]))[column] for i in ids]
            b = [metrics.measures(metrics.Outcome(i, results[theirs][i]["gold_ranks"]))[column] for i in ids]
            delta, (low, high), flipped = metrics.paired_difference(a, b)
            print(f"| {column} | {delta:+.3f} | [{low:+.3f}, {high:+.3f}] | {flipped:.3f} |")


def analyze(args: argparse.Namespace) -> None:
    config = load_config(args.config, args.repo)
    test = evaluate.select(task_store.load(args.tasks / f"{config.name}.jsonl"), args.recent)
    results = covered(
        {path.stem: evaluate.outcomes(path) for path in sorted((args.results / config.name).glob("*.jsonl"))},
        [task.id for task in test],
    )
    analysis.print_report(config.slug, test, results, args.system, args.clone)


def trace(args: argparse.Namespace) -> None:
    config = load_config(args.config, args.repo)
    tasks = {task.id: task for task in task_store.load(args.tasks / f"{config.name}.jsonl")}
    rows = evaluate.outcomes(args.results / config.name / f"{args.system}.jsonl")
    task_id = args.task if args.task in rows else f"{config.name}-{args.task}"
    if task_id not in rows:
        raise SystemExit(f"{args.system} has no result for {args.task}")
    task, row = tasks[task_id], rows[task_id]

    print(f"#{task.issue} {task.title.strip()}")
    print(f"fixed in: {', '.join(task.gold_files)}\n")
    for call in row.get("trace", []):
        arguments = ", ".join(f"{key}={value!r}" for key, value in call["arguments"].items())
        lines = f"  -> {call['output_lines']} lines" if "output_lines" in call else ""
        print(f"step {call['step']:>2}  {call['tool']}({arguments}){lines}")
    if "trace" not in row:
        print("(this run was made before traces were recorded)")
    print(f"\nanswered: {', '.join(row['top']) or 'nothing'}")
    print(f"ranks of the fixed files in that answer: {row['gold_ranks']}")


def common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("repo")
    parser.add_argument("--config", type=Path, default=Path("repos.toml"))
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks"))
    parser.add_argument("--results", type=Path, default=Path("results"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="locus")
    commands = parser.add_subparsers(required=True)

    miner = commands.add_parser("mine", help="build tasks from a repository's fixed bug reports")
    common(miner)
    miner.add_argument("--clone", type=Path, required=True)
    miner.add_argument("--cache", type=Path, default=Path(".cache/github"))
    miner.add_argument("--read-descriptions", action="store_true",
                       help="also read pull request descriptions for issue links (one search page per 100 pull requests)")
    miner.set_defaults(handler=mine)

    runner = commands.add_parser("run", help="rank files for every test task with one or more systems")
    common(runner)
    runner.add_argument("--clone", type=Path, required=True)
    runner.add_argument("--system", nargs="+", choices=SYSTEMS, required=True)
    runner.add_argument("--recent", type=int, help="only the N most recently fixed test tasks")
    runner.add_argument("--model", help="embedding model for dense and hybrid systems")
    runner.add_argument("--llm-model", help="chat model for the agent")
    runner.add_argument("--index-cache", type=Path, default=Path(".cache/index"))
    runner.set_defaults(handler=run)

    reporter = commands.add_parser("report", help="print result tables")
    common(reporter)
    reporter.add_argument("--recent", type=int)
    reporter.add_argument("--compare", nargs=2, metavar=("OURS", "THEIRS"))
    reporter.add_argument("--input-price", type=float, default=0.0, help="dollars per million prompt tokens")
    reporter.add_argument("--output-price", type=float, default=0.0, help="dollars per million completion tokens")
    reporter.set_defaults(handler=report)

    analyzer = commands.add_parser("analyze", help="show which kinds of task a system misses")
    common(analyzer)
    analyzer.add_argument("--clone", type=Path, required=True)
    analyzer.add_argument("--system", required=True)
    analyzer.add_argument("--recent", type=int)
    analyzer.set_defaults(handler=analyze)

    tracer = commands.add_parser("trace", help="show the tool calls an agent made on one task")
    common(tracer)
    tracer.add_argument("task", help="a task id such as ruff-31798, or just the issue number")
    tracer.add_argument("--system", default="agent")
    tracer.set_defaults(handler=trace)

    args = parser.parse_args()
    args.handler(args)
