"""aigi.stats against aigi.metrics, on made-up scores where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from aigi import stats
from aigi.metrics import auroc, bootstrap_auroc, fixed_fpr_threshold, fnr_at_threshold, fpr_at_threshold


def made_up(n=400, shift=1.5, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    labels = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    scores = rng.normal(size=n) + shift * labels
    return labels, np.round(scores, 1) if ties else scores


# ---- the AUROC of a resample


@pytest.mark.parametrize("ties", [False, True])
def test_auroc_of_the_images_as_they_are_matches_metrics(ties):
    labels, scores = made_up(ties=ties)
    as_they_are = next(stats.resample_counts(labels, 0, seed=0))
    assert stats.Ranking(scores).auroc(*as_they_are) == pytest.approx(auroc(labels, scores), abs=1e-12)


@pytest.mark.parametrize("ties", [False, True])
def test_auroc_of_a_resample_matches_metrics_on_the_repeated_images(ties):
    labels, scores = made_up(ties=ties)
    ranking = stats.Ranking(scores)
    resamples = list(stats.resample_counts(labels, 5, seed=1))[1:]
    for fake_counts, real_counts in resamples:
        times = (fake_counts + real_counts).astype(int)
        assert times.sum() == len(labels) and fake_counts.sum() == labels.sum()  # each class keeps its size
        want = auroc(np.repeat(labels, times), np.repeat(scores, times))
        assert ranking.auroc(fake_counts, real_counts) == pytest.approx(want, abs=1e-12)


def test_the_interval_agrees_with_metrics_bootstrap():
    labels, scores = made_up(n=2000, shift=1.0)
    aurocs = stats.bootstrap_aurocs(labels, scores[:, None], n_resamples=1000, seed=0)["all"]
    ours, theirs = stats.interval(aurocs[1:, 0]), bootstrap_auroc(labels, scores, n_resamples=1000, seed=0)
    assert ours == pytest.approx(theirs, abs=0.004)  # two different random streams
    assert aurocs[0, 0] == pytest.approx(auroc(labels, scores))


def test_every_vector_sees_the_same_resample():
    labels, scores = made_up()
    twice = np.stack([scores, scores], axis=1)
    aurocs = stats.bootstrap_aurocs(labels, twice, n_resamples=50, seed=0)["all"]
    assert np.array_equal(aurocs[:, 0], aurocs[:, 1])
    assert aurocs[1:, 0].std() > 0


def test_a_group_of_fakes_is_scored_against_every_real():
    labels, scores = made_up()
    in_group = np.zeros(len(labels), bool)
    in_group[np.flatnonzero(labels == 1)[:50]] = True
    got = stats.bootstrap_aurocs(labels, scores[:, None], n_resamples=0, fake_groups={"some": in_group, "none": ~labels.astype(bool)})
    keep = (labels == 0) | in_group
    assert got["some"][0, 0] == pytest.approx(auroc(labels[keep], scores[keep]))
    assert "none" not in got  # a group with no fake is left out


# ---- rule 4


def test_compare_gives_each_of_the_three_outcomes():
    centered = np.linspace(-0.004, 0.004, 1000)
    assert stats.compare([0.05, 0.06, 0.04], 0.05 + centered)["outcome"] == "difference"
    assert stats.compare([-0.05, -0.06, -0.04], -0.05 + centered)["outcome"] == "difference"
    assert stats.compare([0.003, -0.002, 0.001], centered)["outcome"] == "no meaningful difference"
    assert stats.compare([0.03, 0.05, 0.01], 0.03 + 10 * centered)["outcome"] == "open"  # the interval crosses zero


def test_a_difference_needs_all_three_conditions():
    centered = np.linspace(-0.004, 0.004, 1000)
    # the interval excludes zero and the seeds agree, but the estimate is under 0.02
    assert stats.compare([0.01, 0.012, 0.011], 0.011 + centered)["outcome"] == "no meaningful difference"
    # large and clear of zero, but one seed has the other sign
    assert stats.compare([0.10, 0.09, -0.01], 0.06 + centered)["outcome"] == "open"
    # clear of zero and between the two thresholds: neither a difference nor inside 0.02
    assert stats.compare([0.019, 0.018, 0.019], 0.0187 + centered)["outcome"] == "open"


def test_within_limit():
    assert stats.within_limit(0.01, 0.09) == "inside"
    assert stats.within_limit(0.11, 0.15) == "over"
    assert stats.within_limit(0.08, 0.12) == "open"


# ---- a made-up ladder, end to end


def test_parse_run():
    assert stats.parse_run("ladder-atto") == ("atto", 0)
    assert stats.parse_run("fix-big500k-base-s1-lr5e5") == ("base", 1)
    assert stats.parse_run("big500koi-pico-s2") == ("pico", 2)
    with pytest.raises(ValueError):
        stats.parse_run("big500k-s0")


def ladder_scores(n=600, seeds=(0, 1, 2), test_sets=("commfor_eval",), base_shift=3.0, seed=0):
    """Scores with planted answers. Base separates the classes better than the other three,
    which are equal. JPEG 50 changes nothing. Downscale wipes out Atto and leaves the rest."""
    rng = np.random.default_rng(seed)
    rows = []
    for test_set in test_sets:
        labels = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
        ids = [f"{test_set}-{i:04d}" for i in range(n)]
        for model in stats.MODELS:
            for s in seeds:
                clean = rng.normal(size=n) + (base_shift if model == "base" else 1.0) * labels
                by_condition = {"clean": clean, "jpeg50": clean, "downscale": rng.normal(size=n) if model == "atto" else clean}
                for condition, scores in by_condition.items():
                    rows.append(pd.DataFrame({"run_id": f"made-{model}-s{s}", "test_set": test_set, "condition": condition,
                                              "id": ids, "label": labels, "score": scores}))
    return pd.concat(rows, ignore_index=True)


def test_the_tables_find_the_planted_answers():
    scores = ladder_scores()
    got = stats.tables(scores, n_resamples=300)

    means = got["aurocs"].set_index(["model", "condition"])
    for model in stats.MODELS:
        per_seed = [auroc(g["label"], g["score"]) for _, g in
                    scores[scores.run_id.str.contains(model) & (scores.condition == "clean")].groupby("run_id")]
        assert means.loc[(model, "clean"), "auroc"] == pytest.approx(np.mean(per_seed))

    size = got["clean_size_effect"].set_index(["model", "against"])
    assert size.loc[("atto", "base"), "outcome"] == "difference" and size.loc[("atto", "base"), "estimate"] < 0
    assert len(size) == 6  # every pair of sizes

    drop = got["damage_drop"].set_index(["model", "condition"])
    # Identical scores under JPEG 50: the drop is exactly zero in every resample.
    assert (drop.xs("jpeg50", level="condition")[["estimate", "low", "high"]] == 0).all().all()
    assert (drop.xs("jpeg50", level="condition")["outcome"] == "no meaningful difference").all()
    assert drop.loc[("atto", "downscale"), "outcome"] == "difference"
    assert drop.loc[("atto", "downscale"), "against_0.10_limit"] == "over"
    assert drop.loc[("pico", "downscale"), "against_0.10_limit"] == "inside"
    assert not drop["red_flag_damage_helps"].any()

    difference = got["drop_difference"].set_index(["model", "against", "condition"])
    assert difference.loc[("atto", "base", "downscale"), "outcome"] == "difference"
    assert difference.loc[("pico", "base", "downscale"), "estimate"] == 0

    answer = got["how_small"].set_index("condition")["smallest_model_inside"]
    assert answer["downscale"] == "pico"
    assert answer["jpeg50"] == "at least as small as atto, the smallest we tested"
    assert got["novelty"].empty and got["cross_dataset"].empty  # no manifest given, one test set


def test_damage_that_helps_raises_the_red_flag():
    scores = ladder_scores()
    better = (scores.condition == "jpeg50") & scores.run_id.str.contains("nano")
    scores.loc[better, "score"] += 2.0 * scores.loc[better, "label"]
    drop = stats.tables(scores, n_resamples=200)["damage_drop"].set_index(["model", "condition"])
    assert drop.loc[("nano", "jpeg50"), "red_flag_damage_helps"] and drop.loc[("nano", "jpeg50"), "estimate"] < 0
    assert drop["red_flag_damage_helps"].sum() == 1


def test_novelty_is_blank_without_a_seen_generator_and_measured_for_same_family(tmp_path):
    scores = ladder_scores()
    ids = scores[scores.run_id == "made-atto-s0"].drop_duplicates("id")
    fakes = ids[ids.label == 1].id.tolist()
    generator = {i: ("old" if k < 100 else "new") for k, i in enumerate(fakes)}
    # Fakes of the same-family generator are made easy for every model, in every condition.
    easy = scores.id.map(generator) == "old"
    scores.loc[easy, "score"] += 5.0
    manifest = ids[["id", "label"]].assign(generator=ids.id.map(generator).fillna("coco"))
    (tmp_path / "commfor_eval").mkdir()
    manifest.to_parquet(tmp_path / "commfor_eval" / "manifest_clean.parquet", index=False)
    status = pd.DataFrame({"dataset": "commfor_eval", "generator": ["old", "new"], "v8_training_status": ["same_family", "absent"]})

    novelty = stats.tables(scores, n_resamples=200, manifests=tmp_path, generators=status)["novelty"]
    seen = novelty[novelty.fakes == "in_training"]
    assert seen.outcome.eq("blank: the test set has no in_training generator").all() and seen.estimate.isna().all()
    family = novelty[(novelty.fakes == "same_family") & (novelty.model == "pico") & (novelty.condition == "clean")].iloc[0]
    assert family.outcome == "difference" and family.estimate > 0 and (family.n_generators, family.n_generators_minus) == (1, 1)
    # the same number from aigi.metrics, seed by seed
    reals = set(ids[ids.label == 0].id)
    want = []
    for s in range(3):
        run = scores[(scores.run_id == f"made-pico-s{s}") & (scores.condition == "clean")]
        part = {name: run[run.id.isin(reals) | (run.id.map(generator) == name)] for name in ["old", "new"]}
        want.append(auroc(part["old"].label, part["old"].score) - auroc(part["new"].label, part["new"].score))
    assert family.estimate == pytest.approx(np.mean(want))


def test_cross_dataset_and_the_checks_on_the_input():
    scores = ladder_scores(n=300, test_sets=("commfor_eval", "openfake"))
    cross = stats.tables(scores, n_resamples=100)["cross_dataset"]
    assert set(zip(cross.test_set, cross.minus_test_set)) == {("commfor_eval", "openfake")} and len(cross) == 4 * 3

    with pytest.raises(ValueError, match="same seeds"):
        stats.tables(scores[scores.run_id != "made-nano-s2"], n_resamples=10)
    with pytest.raises(ValueError, match="every image"):
        stats.tables(scores.drop(scores[(scores.run_id == "made-pico-s1") & (scores.condition == "jpeg50")].index[:5]), n_resamples=10)


def test_main_writes_the_tables(tmp_path, capsys):
    folder = tmp_path / "results"
    folder.mkdir()
    ladder_scores(n=200).to_parquet(folder / "scores.parquet", index=False)
    stats.main(["--scores", str(folder), "--runs", "^made-", "--name", "made-up", "--order", "input",
                "--out", str(tmp_path / "out"), "--resamples", "50"])
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == ["aurocs.csv", "clean_size_effect.csv", "damage_drop.csv", "drop_difference.csv", "how_small.csv"]
    table = pd.read_csv(tmp_path / "out" / "damage_drop.csv")
    assert (table.ladder == "made-up").all() and (table.order == "input").all() and len(table) == 4 * 2
    assert "12 runs" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no run id"):
        stats.main(["--scores", str(folder), "--runs", "^nothing", "--name", "x", "--order", "input", "--out", str(tmp_path / "o")])


def test_only_the_shared_generators_of_one_test_set(tmp_path, capsys):
    scores = ladder_scores(n=200, test_sets=("commfor_eval", "openfake"))
    folder = tmp_path / "results"
    folder.mkdir()
    scores.to_parquet(folder / "scores.parquet", index=False)
    ids = scores[(scores.run_id == "made-atto-s0") & (scores.condition == "clean") & (scores.test_set == "openfake")]
    fakes = ids[ids.label == 1].id.tolist()
    generator = {i: ("kept" if k < 60 else "gone") for k, i in enumerate(fakes)}
    manifest = ids[["id", "label"]].assign(generator=ids.id.map(generator).fillna("imagenet"))
    (tmp_path / "manifests" / "openfake").mkdir(parents=True)
    manifest.to_parquet(tmp_path / "manifests" / "openfake" / "manifest_clean.parquet", index=False)
    second = pd.DataFrame({"id": ["x", "y"], "label": [1, 0], "generator": ["kept", "imagenet"]})
    second.to_parquet(tmp_path / "second.parquet", index=False)

    common = ["--scores", str(folder), "--runs", "^made-", "--name", "made-up", "--order", "input", "--resamples", "20"]
    got = stats.main(common + ["--out", str(tmp_path / "a"), "--test-sets", "openfake", "--manifests", str(tmp_path / "manifests"),
                               "--only-generators-in", str(tmp_path / "second.parquet")])
    assert "openfake: 40 fakes of 1 generators left out: gone" in capsys.readouterr().out
    assert set(got["aurocs"].test_set) == {"openfake"}
    # the same AUROC from aigi.metrics on the reals and the kept fakes
    keep = set(ids[ids.label == 0].id) | {i for i, g in generator.items() if g == "kept"}
    want = [auroc(g.label, g.score) for _, g in scores[scores.id.isin(keep) & scores.run_id.str.contains("pico") & (scores.condition == "clean")].groupby("run_id")]
    row = got["aurocs"][(got["aurocs"].model == "pico") & (got["aurocs"].condition == "clean")].iloc[0]
    assert row.auroc == pytest.approx(np.mean(want))

    with pytest.raises(SystemExit, match="needs --manifests"):
        stats.main(common + ["--out", str(tmp_path / "b"), "--only-generators-in", str(tmp_path / "second.parquet")])
    with pytest.raises(SystemExit, match="none of the test sets"):
        stats.main(common + ["--out", str(tmp_path / "c"), "--test-sets", "practice"])
    nothing_shared = pd.DataFrame({"id": ["x"], "label": [1], "generator": ["other"]})
    nothing_shared.to_parquet(tmp_path / "third.parquet", index=False)
    with pytest.raises(ValueError, match="no fake would be left"):
        stats.main(common + ["--out", str(tmp_path / "d"), "--test-sets", "openfake", "--manifests", str(tmp_path / "manifests"),
                             "--only-generators-in", str(tmp_path / "third.parquet")])


# ---- error rates, architecture groups, and one ladder against another


def test_error_rates_use_each_runs_practice_threshold():
    scores = ladder_scores(n=400, test_sets=("commfor_eval", "practice"))
    got = stats.tables(scores, n_resamples=100)["error_rates"]
    for model, condition in [("pico", "clean"), ("atto", "downscale"), ("base", "jpeg50")]:
        fprs, fnrs = [], []
        for s in range(3):
            run = scores[scores.run_id == f"made-{model}-s{s}"]
            practice = run[(run.test_set == "practice") & (run.condition == "clean")]
            threshold = fixed_fpr_threshold(practice.label, practice.score, 0.05)
            test = run[(run.test_set == "commfor_eval") & (run.condition == condition)]
            fprs.append(fpr_at_threshold(test.score[test.label == 0], threshold))
            fnrs.append(fnr_at_threshold(test.score[test.label == 1], threshold))
        row = got[(got.test_set == "commfor_eval") & (got.model == model) & (got.condition == condition)].iloc[0]
        assert row.fpr == pytest.approx(np.mean(fprs)) and row.fnr == pytest.approx(np.mean(fnrs))
        assert row.fpr_low <= row.fpr <= row.fpr_high and row.fnr_low <= row.fnr <= row.fnr_high
    # On the practice split itself the threshold gives the 5% it was set for.
    on_practice = got[(got.test_set == "practice") & (got.condition == "clean")]
    assert len(on_practice) == 4 and (on_practice.fpr - 0.05).abs().max() < 0.006
    # Downscale wipes out Atto: at a threshold that passes 5% of reals it misses about 95% of the fakes.
    atto = got[(got.test_set == "commfor_eval") & (got.model == "atto") & (got.condition == "downscale")].iloc[0]
    assert atto.fnr > 0.85
    assert stats.tables(ladder_scores(n=200), n_resamples=20)["error_rates"].empty  # no practice split, no table


def test_auroc_by_architecture_group(tmp_path):
    scores = ladder_scores(n=400)
    ids = scores[scores.run_id == "made-atto-s0"].drop_duplicates("id")
    fakes = ids[ids.label == 1].id.tolist()
    architecture = {i: ("GAN" if k < 80 else "LatDiff") for k, i in enumerate(fakes)}
    generator = {i: f"gen{k % 4}" if a == "GAN" else f"gen{4 + k % 2}" for k, (i, a) in enumerate(architecture.items())}
    manifest = ids[["id", "label"]].assign(generator=ids.id.map(generator).fillna("coco"), architecture=ids.id.map(architecture).fillna("Real"))
    (tmp_path / "commfor_eval").mkdir()
    manifest.to_parquet(tmp_path / "commfor_eval" / "manifest_clean.parquet", index=False)

    got = stats.tables(scores, n_resamples=50, manifests=tmp_path)["by_architecture"]
    assert set(got.architecture) == {"GAN", "LatDiff"}
    gan = got[(got.architecture == "GAN") & (got.model == "nano") & (got.condition == "clean")].iloc[0]
    assert (gan.n_generators, gan.n_fakes) == (4, 80)
    reals = set(ids[ids.label == 0].id)
    want = []
    for s in range(3):
        run = scores[(scores.run_id == f"made-nano-s{s}") & (scores.condition == "clean")]
        part = run[run.id.isin(reals) | (run.id.map(architecture) == "GAN")]
        want.append(auroc(part.label, part.score))
    assert gan.auroc == pytest.approx(np.mean(want))


def test_one_ladder_against_another_on_the_same_images():
    ours = ladder_scores(n=400, test_sets=("commfor_eval", "practice"))
    same = ours.assign(run_id=ours.run_id.str.replace("made-", "copy-"))
    got = stats.tables(ours, n_resamples=100, against=same, against_name="copy")["ladder_difference"]
    assert (got.against == "copy").all() and len(got) == 2 * 4 * 3
    assert (got[["estimate", "low", "high", "fpr_minus", "fnr_minus"]] == 0).all().all()
    assert (got.outcome == "no meaningful difference").all()

    # A second ladder whose Base is no better than its small models: ours leads on Base only.
    weaker = ladder_scores(n=400, test_sets=("commfor_eval", "practice"), base_shift=1.0, seed=1)
    weaker["run_id"] = weaker.run_id.str.replace("made-", "weak-")
    got = stats.tables(ours, n_resamples=200, against=weaker, against_name="weak")["ladder_difference"]
    base = got[(got.test_set == "commfor_eval") & (got.model == "base") & (got.condition == "clean")].iloc[0]
    assert base.outcome == "difference" and base.estimate > 0 and base.auroc > base.auroc_against
    assert base.estimate == pytest.approx(base.auroc - base.auroc_against)
    assert base.fnr_minus < 0  # at the same 5% of reals, our Base misses fewer fakes
    pico = got[(got.test_set == "commfor_eval") & (got.model == "pico") & (got.condition == "clean")].iloc[0]
    assert pico.outcome != "difference"

    other_images = ladder_scores(n=300, test_sets=("commfor_eval", "practice"))
    with pytest.raises(ValueError, match="same images"):
        stats.tables(ours, n_resamples=10, against=other_images)


def test_main_with_a_second_ladder(tmp_path):
    for name, prefix in [("ours", "made-"), ("theirs", "copy-")]:
        folder = tmp_path / name
        folder.mkdir()
        scores = ladder_scores(n=200, test_sets=("commfor_eval", "practice"))
        scores.assign(run_id=scores.run_id.str.replace("made-", prefix)).to_parquet(folder / "scores.parquet", index=False)
    common = ["--scores", str(tmp_path / "ours"), "--runs", "^made-", "--name", "made-up", "--order", "input", "--resamples", "20"]
    stats.main(common + ["--out", str(tmp_path / "out"), "--against-scores", str(tmp_path / "theirs"), "--against-runs", "^copy-",
                         "--against-name", "copy"])
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert "ladder_difference.csv" in written and "error_rates.csv" in written
    with pytest.raises(SystemExit, match="needs --against-runs"):
        stats.main(common + ["--out", str(tmp_path / "o"), "--against-scores", str(tmp_path / "theirs")])

