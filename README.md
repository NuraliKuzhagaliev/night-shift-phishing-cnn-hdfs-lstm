# Operation Night Shift: phishing URLs and HDFS log anomalies

Two detectors for a security operations centre (Deep Learning in Cybersecurity, Assignment 2):

- a **character-level CNN** that scores URLs (1 = phishing, 0 = legitimate);
- an **LSTM** that scores the event sequence of an HDFS block (1 = anomaly, 0 = normal).

Both are compared with simple baselines, attacked or stress-tested, and shipped as one command-line tool, `predict.py`.

## Setup

Python 3.12 or newer (developed on 3.13; the pinned packages do not support older versions). A CPU is enough.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Datasets

The datasets are not part of this repository. Create the folder `data/` and put four files into it:

| File | Source |
|---|---|
| `PhiUSIIL_Phishing_URL_Dataset.csv` | [UCI, dataset 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) |
| `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` | [Loghub on Zenodo](https://zenodo.org/records/8196385), `HDFS_v1.zip`, folder `preprocessed` |

## Run order

| Notebook | Content |
|---|---|
| `notebooks/01_urls_baseline.ipynb` | classes, split by domain, TF-IDF baseline, format check |
| `notebooks/02_char_cnn.ipynb` | character CNN and the test table |
| `notebooks/03_redteam.ipynb` | ten red-team URLs against the CNN |
| `notebooks/04_hdfs_rnn.ipynb` | HDFS sample, count baseline, LSTM, order test, examples |
| `notebooks/05_handover.ipynb` | `predict.py` on both files, forecast, CISO brief |

Run them in this order: each one reads files that an earlier one wrote. Seed 42 is fixed everywhere.

## Scoring new data

```
python predict.py input.csv output.csv
```

The input needs a column `url` or a column `events` (`E5 E22 E5 E11` or `[E5,E22,E5,E11]`; put quotes around a comma list if another column follows). Comma, semicolon and tab files work. The output has the same rows plus `score` (0 to 1) and
`alert` (0 or 1, at the threshold chosen on validation). The datasets are not needed for this step. URLs are treated as text and never opened.

## Files

```
nightshift.py      encoding, both models, training loop, metrics (imported by everything else)
predict.py         command-line tool
models/            url_cnn.pt, log_lstm.pt (weights, vocabulary, length, threshold), url_tfidf.joblib, log_counts.joblib
                   (the threshold of the TF-IDF baseline is in results/task1.json)
results/           metrics as JSON, 20 test blocks and their scores
figures/           plots used in the report
redteam_urls.csv   red-team list; redteam_scored.csv is its scored output
tests/             fast checks without the datasets: python -m pytest
```
