# Member 2: Sinhala-English Language Processing

## Steps
Put the dataset files in the `data/` folder (do not commit them), then run from the repository root:

    pip install -r requirements.txt
    cd data
    python ../src/merge_split.py      # clean, normalize, deduplicate, split
    python ../src/language_step.py    # add language column
    python ../src/tokenize_data.py    # tokenize (xlm-roberta-base, max_length=128)

## Results
- 48,809 comments: train 34,113 / val 7,376 / test 7,320
- 43 rows with conflicting labels and 145 duplicates removed

## Datasets (not included)
OLID, HateXplain, CCMS sentence-level annotation, two synthetic datasets.
Add the source link and usage terms for each one.

## Limitations
- Language identification is rule-based; accuracy not yet measured.
- Synthetic data repeats phrases across train and test.
