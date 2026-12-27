"""Score new URLs or new log sequences with the saved detectors.

Usage:
    python predict.py input.csv output.csv

The input needs a column `url` (character CNN) or a column `events` (LSTM), for
example "E5 E22 E5 E11". The output has the same rows and two new columns:
score (probability of phishing or anomaly, 0 to 1) and alert (0 or 1). A row
without a readable input gets an empty score and a warning.
URLs are only read as text and are never opened.
"""

import argparse
import csv
import io
import re
import sys
from pathlib import Path

import pandas as pd
import torch

import nightshift as ns

DETECTORS = {
    "url": ("url_cnn.pt", ns.CharCNN, lambda text: text.strip()),
    "events": ("log_lstm.pt", ns.LogLSTM, ns.parse_events),
}


def find_column(names):
    """Position of the first column called url or events, or None."""
    cleaned = [str(name).strip().lower() for name in names]
    return next((cleaned.index(name) for name in DETECTORS if name in cleaned), None)


def parse_csv(text, delimiter):
    """All rows of the text; an unclosed quote is an error and never swallows rows."""
    try:
        return list(csv.reader(io.StringIO(text), delimiter=delimiter, strict=True)) or [[]]
    except csv.Error as error:
        raise ValueError(f"the CSV is damaged ({error}), check the quotes") from error


def read_table(path):
    """Read a CSV as text, with any common delimiter and encoding.

    An unquoted comma list such as [E5,E22] makes a row longer than the header.
    The extra fields are joined again if the input column is the last one;
    otherwise the row is ambiguous and the file is rejected.
    """
    raw = Path(path).read_bytes()
    if raw[:4] == b"PK\x03\x04":
        raise ValueError("this is an Excel workbook, save it as CSV first")
    encodings = ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1251")
    for encoding in encodings:
        try:
            text = raw.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("cannot read the text encoding of the file")
    text = re.sub(r"\Asep=.\s+", "", text, flags=re.IGNORECASE)  # a hint line that Excel writes
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for delimiter in ",;\t|":
        header, *rows = parse_csv(text, delimiter)
        position = find_column(header)
        if position is not None:
            break
    else:
        raise ValueError(f"the CSV needs a column 'url' or 'events', the first line is: {text.splitlines()[:1]}")
    width = len(header)
    for number, row in enumerate(rows, start=2):
        if len(row) > width:
            if position != width - 1:
                raise ValueError(
                    f"row {number} has more fields than the header, put quotes around the {header[position]}"
                )
            row[width - 1 :] = [delimiter.join(row[width - 1 :])]
        following = row[position + 1] if position + 1 < len(row) else ""
        if header[position].strip().lower() == "events" and re.fullmatch(r"\s*E\d+\]?\s*", following, re.IGNORECASE):
            raise ValueError(f"row {number} has an unquoted event list, put quotes around the events")
        row.extend([""] * (width - len(row)))
    return pd.DataFrame(rows, columns=header, dtype=str)


def load_detector(column):
    """Rebuild the model of this input type from its checkpoint."""
    filename, model_class, parse = DETECTORS[column]
    checkpoint = torch.load(ns.MODELS / filename, weights_only=True)
    model = model_class(vocab_size=len(checkpoint["vocab"]) + 2)
    model.load_state_dict(checkpoint["state"])
    return model, checkpoint, parse


def score_table(table):
    """Return a copy of the table with the columns score and alert."""
    position = find_column(table.columns)
    if position is None:
        raise ValueError(f"the CSV needs a column 'url' or 'events', found: {list(table.columns)}")
    column = str(table.columns[position]).strip().lower()
    present = {str(name).strip().lower() for name in table.columns}
    if set(DETECTORS) <= present:
        print(f"warning: the file has url and events, only {column} is scored", file=sys.stderr)
    table = table.drop(columns=["score", "alert"], errors="ignore")
    position = find_column(table.columns)
    model, checkpoint, parse = load_detector(column)
    sequences = [parse(str(value)) for value in table.iloc[:, position].fillna("")]
    readable = [bool(sequence) for sequence in sequences]
    if not all(readable):
        print(f"warning: {readable.count(False)} row(s) have no readable {column} and get no score", file=sys.stderr)
    cut = sum(len(sequence) > checkpoint["max_len"] for sequence in sequences)
    if cut:
        print(f"note: {cut} row(s) are longer than {checkpoint['max_len']}, the rest is not read", file=sys.stderr)
    x, lengths = ns.encode(sequences, checkpoint["vocab"], checkpoint["max_len"])
    score = ns.predict_scores(model, x, lengths) if len(table) else []
    result = table.copy()
    result["score"] = score
    result["score"] = result["score"].where(readable)
    result["alert"] = (result["score"] >= checkpoint["threshold"]).astype(int)
    return result, checkpoint["threshold"]


def main():
    parser = argparse.ArgumentParser(description="Score URLs or HDFS event sequences.")
    parser.add_argument("input", help="CSV with a column url or events")
    parser.add_argument("output", help="where to write the scored CSV")
    arguments = parser.parse_args()
    try:
        result, threshold = score_table(read_table(arguments.input))
        result.to_csv(arguments.output, index=False)
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")
    print(
        f"{len(result)} rows scored, {result['alert'].sum()} alerts (threshold {threshold:.4f}) -> {arguments.output}"
    )


if __name__ == "__main__":
    main()
