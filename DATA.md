# Data and attribution

The original solo capstone used [Social Media User Analysis](https://www.kaggle.com/datasets/rockyt07/social-media-user-analysis) by **rockyt07** on Kaggle. The project author identified this dataset as the source of the archived download.

## Identifying the input

The archive contains two similarly named files. The full analysis uses `instagram_users_lifestyle.csv` (1,547,896 rows, 439,385,617 bytes). The other file, `instagram_usage_lifestyle.csv`, was excluded.

The SHA-256 digest of the extracted CSV used for the rerun is `4583faa16dbe1ccfc6848ab18e2690823d9f2b3de56588d2a6ffe80c3568dc04`. Compare it with your local file before trying to reproduce the reported numbers.

```powershell
Get-FileHash -Algorithm SHA256 .\data\instagram_users_lifestyle.csv
```

The Kaggle version number, license for the archived release and engagement score formula remain unverified. The current download may differ from the archived copy. This repository contains no records from the source dataset.

## Run on an authorized local copy

Place the file under `data/` and use the active environment.

```bash
python main.py --input data/instagram_users_lifestyle.csv
python ablation.py
```

Supply at least 5,000 complete numeric rows with all 13 fields in [COLUMNS](synthetic.py), distinct score quantiles and enough variation for five clusters. Other fields are skipped. The pipeline writes an analysis cache and plots to `outputs/`. Each run replaces files with matching names. Run the comparison before switching datasets.

## Public demo

The synthetic generator draws counts from a shared activity rate and adds noise to a score constructed from likes, posts, reels and minutes. The lifestyle fields are sampled separately. This deliberately builds in associations. The fixture illustrates code behavior only.
