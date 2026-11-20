# Data

Everything in this folder except this file is ignored by Git.

The build data comes from the public [MugenMonkey](https://mugenmonkey.com/) API and is
**not redistributed** in this repository. Recreate it locally:

```bash
uv run python -m ds3_build_advisor.data.catalog               # item catalog
uv run python -m ds3_build_advisor.data.collect               # all builds (~2h40, resumable)
uv run python -m ds3_build_advisor.dataset                    # cleaned dataset + split
uv run python -m ds3_build_advisor.data.sample --n-pages 10   # optional: small sample
uv run python -m ds3_build_advisor.data.bosses                # boss pages (Fandom wiki)
```

The boss pages come from the [Dark Souls Wiki on Fandom](https://darksouls.fandom.com/)
(CC BY-SA 3.0), read through its API one page at a time. Only the table built from them
is committed, in `src/ds3_build_advisor/resources/bosses.json`, under the same license.

Author names and user IDs are removed by the API client **before** anything is written,
so they never appear in any of these folders.

| Folder              | Content                                                       |
|---------------------|---------------------------------------------------------------|
| `raw/planner/`      | The planner's JavaScript bundle (source of the item catalog)  |
| `raw/builds/`       | Every page of builds, as returned by the API (minus personal fields), plus `_summary.json` |
| `raw/sample/`       | Sample pages of builds, for quick exploration and smoke tests |
| `raw/bosses/`       | Wikitext of the 25 boss pages (and two pages on Friede's fight) |
| `interim/catalog/`  | Item tables: weapons, weapon infusions, armor, rings, spells, classes |
| `processed/`        | `builds.parquet` (cleaned builds with targets, tokens and split), `cleaning_report.json`, `test_ranks.parquet` (rank of the hidden weapon for every model and test build) |
