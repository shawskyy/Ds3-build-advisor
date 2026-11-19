# DS3 Build Advisor

A recommender system that suggests weapons for a *Dark Souls III* character from its
stats, starting class and the rest of its equipment. It is trained on roughly 250,000
real player builds.

> **Status: work in progress.** This README will present the final results.

## Idea

Each training example is a real build with its main weapon hidden. The model must
recover the hidden weapon from everything else: stats, class, level, armor, rings,
spells and other weapons. Several approaches are compared on a time-based split:

- popularity baseline
- item co-occurrence
- matrix factorization
- supervised and neural models

Metrics: Recall@10 and NDCG@10.

## Roadmap

- [x] Project setup
- [x] API exploration ([notebook](notebooks/01_api_exploration.ipynb))
- [ ] Data collection
- [ ] Cleaning and exploratory analysis
- [ ] Evaluation protocol
- [ ] Baselines
- [ ] Matrix factorization and supervised models
- [ ] Neural model
- [ ] Weapon embeddings: stat-based vs usage-based similarity
- [ ] FastAPI service
- [ ] Streamlit demo
- [ ] Docker and CI
- [ ] Deployment

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv and install dependencies
uv run pytest           # run the tests
uv run ruff check .     # lint
```

## Data and privacy

Build data comes from the public [MugenMonkey](https://mugenmonkey.com/) API. It is
collected slowly (one request at a time, with pauses), author names and user IDs are
removed at ingestion, and the raw data is not redistributed in this repository.

## License

Code released under the [MIT License](LICENSE). Dark Souls III is a trademark of
FromSoftware / Bandai Namco; this project is not affiliated with them or with MugenMonkey.
