# Data and attribution

The original solo capstone used a Kaggle download named `instagram_users_lifestyle.csv`. The uploader, exact release URL, license and how the engagement score was generated remain unverified. No row-level data is distributed here. Do not infer that these records were collected directly from Instagram.

## Run on an authorized local copy

Place the file under `data/` and use the active environment.

```bash
python main.py --input data/instagram_users_lifestyle.csv
python ablation.py
```

Supply at least 5,000 complete numeric rows with all 13 fields in [COLUMNS](synthetic.py), distinct score quantiles and enough variation for five clusters. Other fields are skipped. The pipeline writes an analysis cache and plots to `outputs/`. Each run replaces files with matching names. Run the comparison before switching datasets.

## Public demo

The synthetic generator draws counts from a shared activity rate and adds noise to a score constructed from likes, posts, reels and minutes. The lifestyle fields are sampled separately. This deliberately builds in associations. The fixture illustrates code behavior only.
