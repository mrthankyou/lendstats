"""Command-line interface.

Four subcommands::

    lendstats describe --config configs/universe.yaml --start 2023-01-01 --out summary.parquet
    lendstats quality  --config configs/universe.yaml
    lendstats validate --config configs/universe.yaml --truth ground_truth.csv
    lendstats cache    --config configs/universe.yaml --clear

Every command accepts ``--offline`` to run entirely from the parquet cache, and
``--log-level`` to control logging. Output goes to stdout unless ``--out`` is given,
in which case the format is inferred from the extension (``.parquet``, ``.csv``,
``.json``).

Exit codes: ``0`` success, ``1`` a configuration or data-source error (the message
explains which), ``2`` a usage error from ``argparse``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from . import __version__
from .errors import LendstatsError
from .panel import FAMILIES
from .universe import Universe
from .validate import load_ground_truth, validate_utilisation

__all__ = ["build_parser", "main"]

_LOG = logging.getLogger("lendstats.cli")


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Exposed so the CLI can be tested without a subprocess and so downstream
        tools can embed it.
    """
    parser = argparse.ArgumentParser(
        prog="lendstats",
        description=(
            "Descriptive statistics for stablecoin lending markets, from DefiLlama's "
            "free API. A measurement tool: it reports statistics, it does not "
            "recommend anything."
        ),
    )
    parser.add_argument("--version", action="version", version=f"lendstats {__version__}")
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging verbosity (default: WARNING)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def _common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--config", required=True, help="path to the universe YAML")
        sub.add_argument("--offline", action="store_true", help="use only the parquet cache")
        sub.add_argument("--cache-dir", default=None, help="override the cache directory")

    describe = subparsers.add_parser("describe", help="one row per market, metrics as columns")
    _common(describe)
    describe.add_argument("--start", default=None, help="inclusive window start (YYYY-MM-DD)")
    describe.add_argument("--end", default=None, help="inclusive window end (YYYY-MM-DD)")
    describe.add_argument(
        "--families",
        nargs="*",
        default=None,
        choices=list(FAMILIES),
        help=f"metric families to compute (default: all of {list(FAMILIES)})",
    )
    describe.add_argument(
        "--notional",
        type=float,
        default=None,
        help="position size in USD; adds liquidity coverage statistics",
    )
    describe.add_argument("--keys", nargs="*", default=None, help="restrict to these market keys")
    describe.add_argument(
        "--out", default=None, help="write to this path (.parquet, .csv or .json)"
    )

    quality = subparsers.add_parser(
        "quality", help="per-market data-quality report; read this before the metrics"
    )
    _common(quality)
    quality.add_argument("--start", default=None, help="inclusive window start (YYYY-MM-DD)")
    quality.add_argument("--end", default=None, help="inclusive window end (YYYY-MM-DD)")
    quality.add_argument("--out", default=None, help="write JSON to this path")

    validate = subparsers.add_parser(
        "validate", help="measure the utilisation reconstruction against ground truth"
    )
    _common(validate)
    validate.add_argument(
        "--truth", required=True, help="ground-truth CSV: key,date,utilisation[,source]"
    )
    validate.add_argument(
        "--out", default=None, help="write the per-observation frame to this path"
    )

    cache = subparsers.add_parser("cache", help="inspect or clear the parquet cache")
    _common(cache)
    cache.add_argument("--clear", action="store_true", help="delete every cached payload")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Parameters
    ----------
    argv
        Argument list; ``None`` uses ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.command == "describe":
            return _cmd_describe(args)
        if args.command == "quality":
            return _cmd_quality(args)
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "cache":
            return _cmd_cache(args)
    except LendstatsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.error(f"unknown command {args.command!r}")  # pragma: no cover


# ------------------------------------------------------------------- commands


def _open_universe(args: argparse.Namespace) -> Universe:
    return Universe.from_config(
        args.config, offline=args.offline, cache_dir=getattr(args, "cache_dir", None)
    )


def _cmd_describe(args: argparse.Namespace) -> int:
    with _open_universe(args) as universe:
        panel = universe.load(start=args.start, end=args.end, keys=args.keys)
        summary = panel.describe(families=args.families, notional_usd=args.notional)
    _emit_frame(summary, args.out)
    return 0


def _cmd_quality(args: argparse.Namespace) -> int:
    with _open_universe(args) as universe:
        panel = universe.load(start=args.start, end=args.end)
        payload = {key: pool.data.to_dict() for key, pool in panel.items()}
    text = json.dumps(payload, indent=2, allow_nan=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    truth = load_ground_truth(args.truth)
    with _open_universe(args) as universe:
        panel = universe.load(start=truth["date"].min(), end=truth["date"].max())
        report = validate_utilisation(panel, truth)
    print(report.summary_text())
    if args.out:
        _emit_frame(report.observations, args.out)
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    from .cache import ParquetCache
    from .config import UniverseConfig

    config = UniverseConfig.from_yaml(args.config)
    cache_config = config.cache
    if args.cache_dir:
        cache_config = cache_config.model_copy(update={"directory": Path(args.cache_dir)})
    store = ParquetCache(cache_config)
    if args.clear:
        removed = store.clear()
        print(f"removed {removed} cached payload(s) from {cache_config.directory}")
        return 0
    root = cache_config.directory
    entries = store.entries()
    total_bytes = sum(p.stat().st_size for p in entries)
    print(f"cache directory : {root}")
    print(f"cached payloads : {len(entries)}")
    print(f"total size      : {total_bytes / 1e6:.2f} MB")
    return 0


# -------------------------------------------------------------------- output


def _emit_frame(frame: pd.DataFrame, out: str | None) -> None:
    """Write a frame to ``out`` (format inferred from the suffix) or print it."""
    if out is None:
        with pd.option_context("display.width", 200, "display.max_columns", 40):
            print(frame.to_string())
        return
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        frame.to_parquet(path)
    elif suffix == ".csv":
        frame.to_csv(path)
    elif suffix == ".json":
        path.write_text(frame.to_json(orient="table", indent=2), encoding="utf-8")
    else:
        raise LendstatsError(
            f"unsupported output extension {suffix!r}; use .parquet, .csv or .json"
        )
    print(f"wrote {path} ({len(frame)} rows x {len(frame.columns)} columns)")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
