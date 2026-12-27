"""Score new URLs or new log sequences with the saved detectors.

Usage:
    python predict.py input.csv output.csv

The input needs a column `url` (character CNN) or a column `events` (LSTM), for
example "E5 E22 E5 E11". The output has the same rows and two new columns:
score (probability of phishing or anomaly, 0 to 1) and alert (0 or 1).
URLs are only read as text and are never opened.
"""

import argparse
import sys

import pandas as pd
import torch

import nightshift as ns

DETECTORS = {
    "url": ("url_cnn.pt", ns.CharCNN, lambda text: text.strip()),
    "events": ("log_lstm.pt", ns.LogLSTM, ns.parse_events),
}


def load_detector(column):
    """Rebuild the model of this input type from its checkpoint."""
    filename, model_class, parse = DETECTORS[column]
    checkpoint = torch.load(ns.MODELS / filename, weights_only=True)
    model = model_class(vocab_size=len(checkpoint["vocab"]) + 2)
    model.load_state_dict(checkpoint["state"])
    return model, checkpoint, parse


def score_table(table):
    """Return a copy of the table with the columns score and alert."""
    names = {str(name).strip().lower(): name for name in table.columns}
    column = next((name for name in DETECTORS if name in names), None)
    if column is None:
        raise ValueError(f"the CSV needs a column 'url' or 'events', found: {list(table.columns)}")
    model, checkpoint, parse = load_detector(column)
    sequences = [parse(str(value)) for value in table[names[column]].fillna("")]
    empty = sum(not sequence for sequence in sequences)
    if empty:
        print(f"warning: {empty} row(s) have no readable {column}, do not trust their score", file=sys.stderr)
    cut = sum(len(sequence) > checkpoint["max_len"] for sequence in sequences)
    if cut:
        print(f"note: {cut} row(s) are longer than {checkpoint['max_len']}, the rest is not read", file=sys.stderr)
    x, lengths = ns.encode(sequences, checkpoint["vocab"], checkpoint["max_len"])
    score = ns.predict_scores(model, x, lengths) if len(table) else []
    result = table.copy()
    result["score"] = score
    result["alert"] = (result["score"] >= checkpoint["threshold"]).astype(int)
    return result, checkpoint["threshold"]


def main():
    parser = argparse.ArgumentParser(description="Score URLs or HDFS event sequences.")
    parser.add_argument("input", help="CSV with a column url or events")
    parser.add_argument("output", help="where to write the scored CSV")
    arguments = parser.parse_args()
    try:
        result, threshold = score_table(pd.read_csv(arguments.input))
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")
    result.to_csv(arguments.output, index=False)
    print(
        f"{len(result)} rows scored, {result['alert'].sum()} alerts (threshold {threshold:.4f}) -> {arguments.output}"
    )


if __name__ == "__main__":
    main()
