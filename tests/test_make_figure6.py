import pandas as pd
import pytest

from make_figure6 import main, per_generator_auroc


def made_up_errors():
    rows = []
    for run_id in ["big500koi-atto-s0", "big500koi-atto-s1", "big500koi-base-s0-lr5e5"]:
        for test_set in ["openfake", "commfor_eval"]:  # commfor_eval rows must be ignored
            for condition in ["clean", "jpeg50"]:  # jpeg50 rows must be ignored
                for group, auroc in [("gen-a", 0.9), ("gen-b", 0.6)]:
                    rows.append({"run_id": run_id, "test_set": test_set, "condition": condition,
                                 "group": group, "kind": "generator", "auroc": auroc})
                rows.append({"run_id": run_id, "test_set": test_set, "condition": condition,
                             "group": "LAION", "kind": "real_source", "auroc": None})
    return pd.DataFrame(rows)


def test_per_generator_auroc_means_over_runs_and_keeps_only_clean_openfake_generators():
    auroc = per_generator_auroc(made_up_errors())
    assert set(auroc.index) == {"gen-a", "gen-b"}
    assert auroc["gen-a"] == pytest.approx(0.9) and auroc["gen-b"] == pytest.approx(0.6)


def test_main_writes_a_figure(tmp_path):
    errors_path = tmp_path / "errors.csv"
    made_up_errors().to_csv(errors_path, index=False)
    dates = pd.DataFrame([
        {"dataset": "openfake", "generator": "gen-a", "release_date": "2025-01-01", "date_status": "verified"},
        {"dataset": "openfake", "generator": "gen-b", "release_date": None, "date_status": "unverified"},
    ])
    dates_path = tmp_path / "dates.csv"
    dates.to_csv(dates_path, index=False)
    out = tmp_path / "figure6.png"

    main(["--errors", str(errors_path), "--dates", str(dates_path), "--out", str(out)])
    assert out.exists() and out.stat().st_size > 0


def test_main_rejects_a_generator_missing_from_the_dates_file(tmp_path):
    errors_path = tmp_path / "errors.csv"
    made_up_errors().to_csv(errors_path, index=False)
    dates = pd.DataFrame([{"dataset": "openfake", "generator": "gen-a", "release_date": "2025-01-01", "date_status": "verified"}])
    dates_path = tmp_path / "dates.csv"
    dates.to_csv(dates_path, index=False)

    with pytest.raises(SystemExit, match="gen-b"):
        main(["--errors", str(errors_path), "--dates", str(dates_path), "--out", str(tmp_path / "figure6.png")])
