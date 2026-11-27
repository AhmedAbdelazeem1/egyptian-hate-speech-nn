# data/

No raw data is committed to git. Download it with:

```bash
python data/download_data.py
```

This writes `data/raw/train.csv` and `data/raw/test.csv` from the Hugging Face dataset
`IbrahimAmin/egyptian-arabic-hate-speech` (MIT licence). Columns: `text`, `label`.

Official split: train 6,535 rows, test 1,634 rows. There is no validation split: cut one from train in `src/data.py`.

Cite the source in the report and README (see the root README).
