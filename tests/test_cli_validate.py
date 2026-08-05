"""CLI and the utilisation-validation module."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from lendstats import cli
from lendstats.errors import ConfigError
from lendstats.panel import PoolPanel
from lendstats.validate import load_ground_truth, validate_utilisation

SINGLE = "aave-v3-usdc-ethereum"
ISOLATED = "morpho-blue-steakusdc-ethereum"


# ---------------------------------------------------------------------- validate


def _truth_csv(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "truth.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_ground_truth_accepts_decimal_and_percent(tmp_path: Path) -> None:
    path = _truth_csv(
        tmp_path,
        [
            {"key": "a", "date": "2024-03-01", "utilisation": 0.92, "source": "app"},
            {"key": "b", "date": "2024-03-01", "utilisation": 92.0, "source": "app"},
        ],
    )
    truth = load_ground_truth(path)
    assert truth["utilisation"].tolist() == pytest.approx([0.92, 0.92])
    assert truth["date"].iloc[0] == pd.Timestamp("2024-03-01")


def test_load_ground_truth_reports_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("key,date\na,2024-01-01\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing column"):
        load_ground_truth(path)


def test_load_ground_truth_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_ground_truth(tmp_path / "absent.csv")


def test_validate_measures_error_against_the_reconstruction(panel: PoolPanel) -> None:
    """A perfect ground truth must produce zero error; an offset must be recovered."""
    date = panel[SINGLE].data.utilisation.dropna().index[-10]
    exact = float(panel[SINGLE].data.utilisation.loc[date])
    truth = pd.DataFrame(
        [
            {"key": SINGLE, "date": date, "utilisation": exact, "source": "self"},
            {"key": SINGLE, "date": date, "utilisation": exact - 0.05, "source": "offset"},
        ]
    )
    report = validate_utilisation(panel, truth)
    assert report.n_observations == 2
    assert report.mean_error == pytest.approx(0.025, abs=1e-9)
    assert report.mean_abs_error == pytest.approx(0.025, abs=1e-9)
    assert report.max_abs_error == pytest.approx(0.05, abs=1e-9)
    assert set(report.observations.columns) >= {"truth", "reconstructed", "error", "abs_error"}


def test_validate_splits_by_reserve_model(panel: PoolPanel) -> None:
    """The table that tests the library's central claim about granularity."""
    rows = []
    for key in (SINGLE, ISOLATED):
        series = panel[key].data.utilisation.dropna()
        for date in series.index[-5:]:
            rows.append({"key": key, "date": date, "utilisation": float(series.loc[date])})
    report = validate_utilisation(panel, pd.DataFrame(rows))
    assert set(report.by_reserve_model.index) == {"single", "isolated"}
    assert report.by_reserve_model.loc["single", "n"] == 5
    assert "single" in report.summary_text()


def test_validate_counts_unmatched_rows(panel: PoolPanel) -> None:
    truth = pd.DataFrame(
        [
            {"key": "not-configured", "date": "2024-03-01", "utilisation": 0.9},
            {"key": SINGLE, "date": "1999-01-01", "utilisation": 0.9},
        ]
    )
    truth["date"] = pd.to_datetime(truth["date"])
    report = validate_utilisation(panel, truth)
    assert report.n_observations == 0
    assert report.n_unmatched == 2
    assert any("not in the loaded panel" in note for note in report.notes)


def test_validate_report_serialises(panel: PoolPanel) -> None:
    series = panel[SINGLE].data.utilisation.dropna()
    truth = pd.DataFrame(
        [{"key": SINGLE, "date": d, "utilisation": float(series.loc[d])} for d in series.index[-4:]]
    )
    report = validate_utilisation(panel, truth)
    assert isinstance(report.to_dict(), dict)
    assert "matched observations" in report.summary_text()


# --------------------------------------------------------------------------- CLI


def _run(argv: list[str]) -> int:
    return cli.main(argv)


def test_parser_exposes_the_documented_commands() -> None:
    parser = cli.build_parser()
    help_text = parser.format_help()
    for command in ("describe", "quality", "validate", "cache"):
        assert command in help_text


def test_describe_writes_parquet(tmp_path: Path, monkeypatch, universe) -> None:
    monkeypatch.setattr(cli, "_open_universe", lambda args: universe)
    out = tmp_path / "summary.parquet"
    assert _run(["describe", "--config", "x", "--families", "yield", "--out", str(out)]) == 0
    frame = pd.read_parquet(out)
    assert "realized_yield_30d" in frame.columns
    assert "granularity" in frame.columns
    assert len(frame) == len(universe.config.markets)


def test_describe_writes_csv_and_json(tmp_path: Path, monkeypatch, universe) -> None:
    monkeypatch.setattr(cli, "_open_universe", lambda args: universe)
    for suffix in ("csv", "json"):
        out = tmp_path / f"summary.{suffix}"
        assert _run(["describe", "--config", "x", "--families", "yield", "--out", str(out)]) == 0
        assert out.exists()


def test_describe_rejects_an_unknown_extension(tmp_path: Path, monkeypatch, universe) -> None:
    monkeypatch.setattr(cli, "_open_universe", lambda args: universe)
    out = tmp_path / "summary.xlsx"
    assert _run(["describe", "--config", "x", "--families", "yield", "--out", str(out)]) == 1


def test_describe_prints_to_stdout(monkeypatch, universe, capsys) -> None:
    monkeypatch.setattr(cli, "_open_universe", lambda args: universe)
    assert _run(["describe", "--config", "x", "--families", "yield", "--keys", SINGLE]) == 0
    assert SINGLE in capsys.readouterr().out


def test_quality_emits_valid_json(tmp_path: Path, monkeypatch, universe) -> None:
    monkeypatch.setattr(cli, "_open_universe", lambda args: universe)
    out = tmp_path / "quality.json"
    assert _run(["quality", "--config", "x", "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload[SINGLE]["granularity"] == "pool"
    assert payload[ISOLATED]["is_approximation"] is True


def test_validate_command_prints_a_summary(tmp_path: Path, monkeypatch, universe, capsys) -> None:
    monkeypatch.setattr(cli, "_open_universe", lambda args: universe)
    panel = universe.load()
    series = panel[SINGLE].data.utilisation.dropna()
    path = _truth_csv(
        tmp_path,
        [
            {"key": SINGLE, "date": str(d.date()), "utilisation": float(series.loc[d])}
            for d in series.index[-6:]
        ],
    )
    out = tmp_path / "observations.csv"
    assert _run(["validate", "--config", "x", "--truth", str(path), "--out", str(out)]) == 0
    assert "mean abs error" in capsys.readouterr().out
    assert out.exists()


def test_cache_command_reports_and_clears(tmp_path: Path, capsys, config, monkeypatch) -> None:
    config_path = tmp_path / "universe.yaml"
    import yaml

    payload = config.model_dump(mode="json")
    payload["cache"]["directory"] = str(tmp_path / "cachedir")
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    assert _run(["cache", "--config", str(config_path)]) == 0
    assert "cached payloads : 0" in capsys.readouterr().out
    assert _run(["cache", "--config", str(config_path), "--clear"]) == 0
    assert "removed 0" in capsys.readouterr().out


def test_config_errors_exit_with_code_one(tmp_path: Path) -> None:
    assert _run(["describe", "--config", str(tmp_path / "absent.yaml")]) == 1


def test_version_flag_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as excinfo:
        _run(["--version"])
    assert excinfo.value.code == 0
