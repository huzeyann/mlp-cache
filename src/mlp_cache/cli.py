"""Command line: `mlp-cache download | run | capture | build | evaluate`."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .models import BASE_MODEL

REPOSITORY = "huzey/Qwen3.5-9B-MLP-Cache"
REVISION = "v1.1"
TABLES = {1: "cache_1gib", 4: "cache_4gib"}  # tau = 0.001 and tau = 0.003


def download(args) -> None:
    from huggingface_hub import snapshot_download

    layers = [f"{index:02d}" for index in args.layers] if args.layers else ["*"]
    patterns = ["configs/*"]
    for layer in layers:
        patterns += [f"routers/layer_{layer}/*"]
        if not args.routers_only:
            patterns += [f"{TABLES[budget]}/layer_{layer}/*" for budget in args.budget]
    path = snapshot_download(args.repo, revision=args.revision, allow_patterns=patterns, local_dir=args.output)
    print(path)


def run(args) -> None:
    from .models import generate, load_model, set_deterministic
    from .runtime import attach

    if args.deterministic:
        set_deterministic()
    model, processor = load_model(args.model, device=args.device)
    with attach(model, args.cache, table=args.table, layers=args.layers, support_width=args.support_width, verify=args.verify) as handle:
        tokens = generate(model, processor, args.question, image=args.image, max_new_tokens=args.max_new_tokens, repeat=args.repeat)
        stats = handle.stats()
    result = {"answer": processor.decode(tokens, skip_special_tokens=True), "generated_token_ids": tokens, "hit_rate": stats}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)


def capture(args) -> None:
    from .build.activations import capture as run_capture, read_questions
    from .models import load_model

    model, processor = load_model(args.model, device=args.device)

    def progress(done: int, rows: int) -> None:
        if done % 100 == 0:
            print(f"{done:,} questions, {rows:,} rows", flush=True)

    result = run_capture(model, processor, read_questions(args.data), layer=args.layer, output=args.output, limit=args.rows, max_new_tokens=args.max_new_tokens, progress=progress)
    print(f"Captured {result.rows:,} rows in {args.output}")


def build(args) -> None:
    import torch

    from .build.activations import Activations
    from .build.table_builder import build_table, evaluate
    from .build.train_router import RouterSettings, train_routers
    from .router import MODALITY_NAMES, load_routers

    activations = Activations(args.activations)
    layer_name = f"layer_{activations.layer:02d}"
    output = Path(args.output)
    router_dir = output / "routers" / layer_name
    train_rows, held_rows = activations.split(args.holdout)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    if args.router:
        source = Path(args.router)
        router_dir.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            shutil.copy2(item, router_dir / item.name)
    else:
        train_routers(activations, train_rows, router_dir, settings=RouterSettings(anchors=args.anchors, epochs=args.epochs), device=device)
    routers = load_routers(router_dir, device=device)
    manifest = json.loads((router_dir / "manifest.json").read_text())
    thresholds = manifest.get("support_thresholds")
    if args.support_from:
        thresholds = json.loads(Path(args.support_from).read_text())["learned_gate"]["class_thresholds"]
    if args.no_support_score:
        thresholds = None
    if thresholds is None and not args.no_support_score:
        raise SystemExit("These Routers have no support thresholds. Pass --support-from or --no-support-score.")
    table = build_table(
        activations,
        train_rows,
        routers,
        output / "cache" / layer_name,
        error_budget=args.tau,
        budget_gib=args.budget_gib,
        support_width=args.support_width,
        thresholds={key: thresholds[key] for key in MODALITY_NAMES.values()} if thresholds else None,
        device=device,
    )
    report = {"table": table.manifest["construction"], "bytes": table.manifest["serialized_cpu_bytes"], "regions": len(table)}
    if len(held_rows):
        report["held_out"] = evaluate(table, routers, activations, held_rows, device=device)
    (output / f"report_{layer_name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if len(held_rows) and report["held_out"]["residual_nmse"] > args.tau:
        print(f"Note: held-out error is above --tau {args.tau}. To stay under it on new data, build with a smaller --tau.")


def evaluate_table(args) -> None:
    import torch

    from .build.activations import Activations
    from .build.table_builder import evaluate
    from .router import load_routers
    from .runtime import find_table_dir
    from .table import Table

    activations = Activations(args.activations)
    layer_name = f"layer_{activations.layer:02d}"
    cache = Path(args.cache)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    routers = load_routers(cache / "routers" / layer_name, device=device)
    table = Table.load(find_table_dir(cache, args.table) / layer_name)
    _, held_rows = activations.split(args.holdout)
    rows = held_rows if args.holdout else None
    if rows is None:
        import numpy as np

        rows = np.arange(activations.rows)
    print(json.dumps(evaluate(table, routers, activations, rows, device=device, support_width=args.support_width), indent=2))


def parse_layers(text: str) -> list[int]:
    return [int(item) for item in text.split(",")]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="mlp-cache", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("download", help="Download trained Routers and tables")
    p.add_argument("--output", required=True)
    p.add_argument("--budget", type=int, nargs="+", choices=sorted(TABLES), default=[1], help="1 is tau=0.001; 4 is tau=0.003")
    p.add_argument("--layers", type=parse_layers, help="Comma-separated layers. Default: all 32")
    p.add_argument("--routers-only", action="store_true")
    p.add_argument("--repo", default=REPOSITORY)
    p.add_argument("--revision", default=REVISION)
    p.set_defaults(run=download)

    p = commands.add_parser("run", help="Answer one question with a cache attached")
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--cache", required=True)
    p.add_argument("--table", help="Table directory inside --cache, such as cache_1gib")
    p.add_argument("--question", required=True)
    p.add_argument("--image")
    p.add_argument("--layers", type=parse_layers)
    p.add_argument("--support-width", type=float)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--verify", action="store_true", help="Check file checksums first")
    p.add_argument("--output")
    p.set_defaults(run=run)

    p = commands.add_parser("capture", help="Record one layer's MLP calls")
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--data", required=True, help="JSONL with `question` and optionally `image`")
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--rows", type=int, default=1_000_000)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", required=True)
    p.set_defaults(run=capture)

    p = commands.add_parser("build", help="Build one layer's table from activations")
    p.add_argument("--activations", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--router", help="Existing Router directory. Default: train new Routers")
    p.add_argument("--support-from", help="Table manifest that holds support thresholds for --router")
    p.add_argument("--no-support-score", action="store_true")
    p.add_argument("--tau", type=float, default=0.003, help="Error budget")
    p.add_argument("--budget-gib", type=float, default=4.0, help="Predictor memory budget")
    p.add_argument("--support-width", type=float, default=1.25)
    p.add_argument("--anchors", type=int, default=50_000, help="Anchors per modality when training Routers")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--holdout", type=float, default=0.1, help="Fraction of image groups kept for evaluation")
    p.add_argument("--device", default="cuda:0")
    p.set_defaults(run=build)

    p = commands.add_parser("evaluate", help="Measure a table's hit rate and error on activations")
    p.add_argument("--activations", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--table")
    p.add_argument("--holdout", type=float, default=0.1, help="Use the same held-out split as build. 0 uses all rows")
    p.add_argument("--support-width", type=float, help="Override the table's support width")
    p.add_argument("--device", default="cuda:0")
    p.set_defaults(run=evaluate_table)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
