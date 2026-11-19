# Data

Everything in this folder except this file is ignored by Git.

The build data comes from the public [MugenMonkey](https://mugenmonkey.com/) API and is
**not redistributed** in this repository. Recreate it locally:

```bash
uv run python -m ds3_build_advisor.data.catalog               # item catalog
uv run python -m ds3_build_advisor.data.sample --n-pages 10   # exploration sample
```

Author names and user IDs are removed by the API client **before** anything is written,
so they never appear in any of these folders.

| Folder              | Content                                                       |
|---------------------|---------------------------------------------------------------|
| `raw/planner/`      | The planner's JavaScript bundle (source of the item catalog)  |
| `raw/sample/`       | Sample pages of builds, as returned by the API                |
| `interim/catalog/`  | Item tables: weapons, weapon infusions, armor, rings, spells  |
| `processed/`        | Cleaned datasets and train / validation / test splits         |
