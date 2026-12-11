"""The log reading and the table text of scripts/run_table.py, on a made-up training log."""

import pandas as pd

import run_table

LOG = """\
v2-atto-s0: atto (3.4M params) on cuda, 47498 images, 2 epochs
epoch 1/2  loss 0.5000  100s
resuming v2-atto-s0 at epoch 2, step 30
v2-atto-s0: atto (3.4M params) on cuda, 47498 images, 2 epochs
epoch 2/2  loss 0.2500  120s
some other line
v2-pico-s0: pico (8.5M params) on cuda, 47498 images, 2 epochs
epoch 1/2  loss 0.4000  200s
epoch 2/2  loss 0.3000  210s
resuming v2-pico-s0 at epoch 3, step 0
"""


def test_read_logs_gathers_each_runs_losses_seconds_and_resumes(tmp_path):
    (tmp_path / "train.log").write_text(LOG)
    runs = run_table.read_logs([tmp_path / "train.log"])
    assert runs["v2-atto-s0"] == {"losses": [0.5, 0.25], "seconds": 220, "resumes": [(2, 30)], "epochs": 2}
    assert runs["v2-pico-s0"] == {"losses": [0.4, 0.3], "seconds": 410, "resumes": [(3, 0)], "epochs": 2}


def test_a_second_log_adds_to_the_runs_of_the_first(tmp_path):
    (tmp_path / "a.log").write_text(LOG)
    (tmp_path / "b.log").write_text("v2-atto-s0: atto (3.4M params) on cuda, 47498 images, 2 epochs\nepoch 2/2  loss 0.1000  50s\n")
    runs = run_table.read_logs([tmp_path / "a.log", tmp_path / "b.log"])
    assert runs["v2-atto-s0"]["losses"] == [0.5, 0.25, 0.1]
    assert runs["v2-atto-s0"]["seconds"] == 270


def test_resumed_text():
    never = {"resumes": [], "epochs": 2}
    mid_epoch = {"resumes": [(1, 500), (2, 30)], "epochs": 2}
    after_the_end = {"resumes": [(3, 0)], "epochs": 2}
    assert run_table.resumed_text(never, 1485) == "no"
    assert run_table.resumed_text(mid_epoch, 1485) == "yes, at step 30 of 1,485 in epoch 2"
    assert run_table.resumed_text(after_the_end, 1485) == "no (restarted after it had finished; nothing was retrained)"


def test_markdown_has_one_row_per_run():
    table = pd.DataFrame(
        [{"ladder": "50K", "run_id": "v2-atto-s0", "final_loss": 0.25, "auroc_practice": 0.9731, "auroc_commfor_eval": 0.6884,
          "auroc_openfake": 0.5961, "train_seconds": 220, "machine": "desktop RTX 4070 Ti", "commit": "abc1234", "resumed": "no"}]
    )  # fmt: skip
    lines = run_table.to_markdown(table).splitlines()
    assert len(lines) == 3 and lines[1].count("---") == 10
    assert lines[2] == "| 50K | `v2-atto-s0` | 0.2500 | 0.973 | 0.688 | 0.596 | 4 min | desktop RTX 4070 Ti | `abc1234` | no |"
    assert run_table.minutes(2160) == "36 min"
