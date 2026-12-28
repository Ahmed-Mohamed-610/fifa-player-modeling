# FIFA player data — validation-first evaluation

[![Automated verification](https://github.com/Ahmed-Mohamed-610/fifa-player-modeling/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Ahmed-Mohamed-610/fifa-player-modeling/actions/workflows/ci.yml)

A portfolio extension to Ahmed Khater's original machine-learning coursework using a tabular FIFA game dataset. It compares player market-value regression and overall-rating tier classification. This is an analysis of video-game metadata, **not** actual football player performance, transfer valuation or scouting advice.

The original notebook selected some hyperparameters and compared candidate models on its test split, so those scores are not independent holdout estimates. This extension uses group-disjoint train/validation/test splits (grouping by player name, excluded as a model input), preprocessing within each fitted estimator, training-only rating quartiles and validation-only selection. The selected models alone are refitted on train + validation and evaluated against an untouched holdout. Rating and market value are excluded from classification; future potential and total stats may still be related to the game's rating algorithm, so this is contemporaneous tier estimation rather than forecasting.

## Run

Use Python 3.12. Install the packages in requirements.txt and supply the original Fifa.csv from an authorized source, with these columns: Name, Country, Position, Age, Overall_Rating, Future Potential, Team, Value Per M$, Total_Stats Score.

    python -m pip install -r requirements.txt
    python -m unittest -v
    python evaluate.py /path/to/Fifa.csv

The original game data file, coursework report, player-level predictions and original notebook outputs are deliberately not included because redistribution rights have not been verified. The CLI prints only aggregate model metrics; no player names or row-level results are emitted.

## Reproduced local evaluation

On the supplied 19,667 rows, the split was 11,801 training, 3,931 validation, and 3,935 test. Validation RMSE selected ridge alpha=10; holdout RMSE 4.851 million dataset dollars (median baseline 7.348), R² .535, and MAE 2.560 (median baseline 2.178, so not an improvement on MAE). Validation macro-F1 selected KNN k=63; held-out macro-F1 .827 and accuracy .825 (majority baseline .108 and .274). Names are grouped since no unique player ID is available, but this cannot establish independent player identity; no time or out-of-season evaluation is available.

The target is the dataset's game value, not real transfer price. Source/edition and licensing need confirmation before releasing any raw data or original team coursework. The original coursework is retained separately; this is a validation-methodology revision.

## Second pass: reproducible synthetic smoke test and input hardening

Run the complete CLI without obtaining any real game data:

    python evaluate.py --synthetic

The built-in fixture generates **240 entirely fictional rows**, seed 123. Its synthetic metrics exercise the pipeline only; they are not real FIFA evidence, player rankings or an independently validated model. Source, split counts, tier counts, group counts and candidate/selected metrics are emitted as aggregate JSON. For an authorized local CSV, the CLI also includes a SHA-256 fingerprint for reproducibility. Optional `--output results.json` saves the same aggregate JSON. Use a separate output path. The CLI rejects the input CSV and links to it as output destinations.

The second pass normalizes name groups conservatively using Unicode NFKC, whitespace and case folding; this reduces accidental duplicate-player leakage but cannot uniquely identify players. It rejects missing player groups and invalid target ranges, coerces nonfinite predictor values to missing values for in-pipeline imputation, excludes oversized KNN candidates when training is small, and reports macro-F1 over all four fixed training-defined tiers even if a tier is absent in evaluation. Constant-target R² is represented as null, not a fabricated number. The historical supplied-data results above predate these changes; they have not been rerun on the private data for this pass.

[Measured fictional-fixture smoke-test report](docs/synthetic-evaluation.json).
