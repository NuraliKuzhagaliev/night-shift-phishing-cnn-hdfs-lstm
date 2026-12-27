"""Fast checks of the shared code and of predict.py (no dataset needed)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

import nightshift as ns
from predict import read_table, score_table


def test_normalise_url_removes_only_the_format():
    assert ns.normalise_url("HTTPS://WWW.Site.org/") == "site.org"
    assert ns.normalise_url("http://a.www.org/www.x") == "a.www.org/www.x"


def test_parse_events_accepts_both_notations():
    assert ns.parse_events("[E5,E22]") == ns.parse_events("e5 e22") == ["E5", "E22"]


def test_encode_pads_cuts_and_marks_unknown_tokens():
    vocab = ns.build_vocab(["ab"])
    x, lengths = ns.encode(["a", "abab", "z", ""], vocab, 3)
    assert x.tolist() == [[2, 0, 0], [2, 3, 2], [1, 0, 0], [0, 0, 0]]
    assert lengths.tolist() == [1, 3, 1, 1]


def test_threshold_has_the_highest_f1():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    score = np.round(rng.random(300) * 0.7 + y * 0.3, 2)
    best = max(ns.evaluate(y, score, t)["F1"] for t in np.unique(score))
    assert ns.evaluate(y, score, ns.best_f1_threshold(y, score))["F1"] == pytest.approx(best)


def test_lstm_ignores_padding():
    ns.set_seed()
    model = ns.LogLSTM(6)
    short, long = (ns.encode(["abc"], ns.build_vocab(["abcd"]), size) for size in (3, 30))
    assert ns.predict_scores(model, *short) == pytest.approx(ns.predict_scores(model, *long))


def test_parameter_counts_match_the_architecture():
    assert ns.count_parameters(ns.CharCNN(73)) == 73 * 32 + (5 * 32 + 1) * 128 + 129
    assert ns.count_parameters(ns.LogLSTM(31)) == 31 * 16 + 4 * 64 * (16 + 64 + 2) + 65


@pytest.mark.parametrize(
    "column, values", [("URL", ["https://www.site.org", "http://site.org/a"]), ("events", ["E5 E22", "[E5,E99]"])]
)
def test_score_table_keeps_rows_and_adds_two_columns(column, values):
    table = pd.DataFrame({"id": [7, 8], column: values})
    result, threshold = score_table(table)
    assert list(result.columns) == ["id", column, "score", "alert"]
    assert result["score"].between(0, 1).all()
    assert (result["alert"] == (result["score"] >= threshold)).all()


def test_score_does_not_depend_on_the_other_rows():
    events = ["E5 E22", "E5 E5 E5 E22 E11 E9 E11 E9 E11 E9 E26 E26 E26 E23 E23 E23 E21 E21 E21"]
    together = score_table(pd.DataFrame({"events": events}))[0]["score"]
    alone = [score_table(pd.DataFrame({"events": [e]}))[0]["score"][0] for e in events]
    assert together.tolist() == pytest.approx(alone)
    assert together[0] > 0.9 and together[1] < 0.1


@pytest.mark.parametrize(
    "content, encoding, expected",
    [
        ("events\n[E5,E22,E7]\nE5 E22", "utf-8", ["[E5,E22,E7]", "E5 E22"]),
        ('id,events\n007,[E5,E22]\n8,"E5,E7"\n', "utf-8-sig", ["[E5,E22]", "E5,E7"]),
        ("url;intent\nhttps://www.a.com/x,y;legitimate\n", "utf-8", ["https://www.a.com/x,y"]),
        ("URL\nhttps://www.a.com/x,y\n", "utf-16", ["https://www.a.com/x,y"]),
        ("sep=;\nurl;note\nhttps://a.com;x\n", "utf-8", ["https://a.com"]),
        ("\n\nurl\rhttps://a.com\rhttps://b.com\r", "utf-8", ["https://a.com", "https://b.com"]),
        ("метка\turl\nнет\thttps://a.com\n", "cp1251", ["https://a.com"]),
    ],
)
def test_read_table_keeps_the_input_text(tmp_path, content, encoding, expected):
    source = tmp_path / "in.csv"
    source.write_bytes(content.encode(encoding))
    table = read_table(source)
    column = next(name for name in table.columns if name.lower() in ("url", "events"))
    assert table[column].tolist() == expected
    if "id" in table:
        assert table["id"].tolist() == ["007", "8"]


@pytest.mark.parametrize(
    "content, message",
    [
        ("events,id\nE5,E22,7\n", "row 2"),
        ("events,id\nE5,E22\n", "row 2"),
        ('url,n\nhttps://a.com,1\n"https://b.com,2\nhttps://c.com,3\n', "quotes"),
        ("PK\x03\x04", "Excel"),
    ],
)
def test_ambiguous_or_damaged_file_is_rejected(tmp_path, content, message):
    source = tmp_path / "in.csv"
    source.write_text(content)
    with pytest.raises(ValueError, match=message):
        read_table(source)


def test_old_scores_are_replaced_and_two_inputs_are_reported(capsys):
    table = pd.DataFrame({"score": ["1"], "events": ["E5 E22"], "url": ["https://a.com"], "alert": ["0"]})
    result, _ = score_table(table)
    assert list(result.columns) == ["events", "url", "score", "alert"]
    assert "only url is scored" in capsys.readouterr().err


def test_unreadable_row_gets_no_score():
    result, _ = score_table(pd.DataFrame({"events": ["E5 E22", "", "nothing here"]}))
    assert result["score"].isna().tolist() == [False, True, True]
    assert result["alert"].tolist() == [1, 0, 0]


def test_wrong_file_gives_a_clear_error(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text("name\nx\n")
    done = subprocess.run(
        [sys.executable, "predict.py", source, tmp_path / "o.csv"],
        cwd=ns.ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0 and "needs a column" in done.stderr and "Traceback" not in done.stderr


def test_checkpoints_load_without_pickled_code():
    for name in ("url_cnn.pt", "log_lstm.pt"):
        assert {"state", "vocab", "max_len", "threshold"} <= set(torch.load(ns.MODELS / name, weights_only=True))
