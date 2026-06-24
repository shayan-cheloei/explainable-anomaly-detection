# Data

This project uses the **UNSW-NB15** dataset. The data is not included in this
repository because of its size and licensing terms — please download it from the
official source.

## Download

UNSW-NB15 is published by the Australian Centre for Cyber Security (UNSW Canberra):

- Official page: https://research.unsw.edu.au/projects/unsw-nb15-dataset

Download the CSV files and place them in this `data/` directory. The preprocessing
notebook ([`../notebooks/data_preprocessing_and_baselines.ipynb`](../notebooks/data_preprocessing_and_baselines.ipynb))
expects the raw CSVs here.

## Classes used

The study focuses on the six most represented classes — normal traffic plus five
attack categories:

| Class | Samples | Share |
|---|---:|---:|
| Normal | 93,000 | 37.1% |
| Generic | 58,871 | 23.5% |
| Exploits | 44,525 | 17.7% |
| Fuzzers | 24,246 | 9.7% |
| DoS | 16,353 | 6.5% |
| Reconnaissance | 13,987 | 5.6% |

The strong class imbalance — Normal is roughly seven times larger than
Reconnaissance — is one of the central challenges in the results, and it explains
why the rarer classes (especially DoS) were the hardest for every model.

## Preprocessing

The notebook handles loading, cleaning, encoding of categorical features, scaling,
and the train/test split (80/20). Run it first; it also trains the classical and
MLP baselines and saves their results to `../results/metrics/`.
