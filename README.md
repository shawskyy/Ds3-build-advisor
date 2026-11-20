# DS3 Build Advisor

[![CI](https://github.com/shawskyy/Ds3-build-advisor/actions/workflows/ci.yml/badge.svg)](https://github.com/shawskyy/Ds3-build-advisor/actions/workflows/ci.yml)

A recommender system for *Dark Souls III* characters: from a starting class, stats,
play style and, optionally, some equipment, it suggests the main weapon and its
infusion, and completes the whole build (weapons, armor, rings, spells) within the
game's rules. It is built on **213,456 real player builds** collected from the public
MugenMonkey build planner, and evaluated on builds made *after* the training data, with
ranking metrics and confidence intervals.

**Results on the newest 10% of builds** (21,346 builds made after every training
example):

* the best model (LightGBM) puts the player's actual main weapon in its top 10 for
  **79.2%** of builds and first for **43.3%** (NDCG@10 0.603), against 24.5% in the
  top 10 when recommending the most popular weapons;
* from the profile alone (class, stats, style, no equipment), the weapon is still in
  the top 10 for **67.3%** of builds;
* the infusion the player chose is the first suggestion **62.8%** of the time (top 3:
  88.5%);
* weapon vectors learned from usage agree only partly with in-game stats: a weapon's
  10 nearest neighbours overlap by 38% between the two spaces;
* a second network completes the whole build (weapons, armor, rings, spells) within the
  game's rules. It beats co-occurrence on every slot (mean NDCG@10 0.578 vs 0.510), and
  the builds it generates fill their slots like real ones;
* the build can be prepared for any of the 25 bosses: armor and rings lean toward
  protection from what the boss deals (fire, frost, dark...), the infusion toward its
  weaknesses, using a boss table built from the Dark Souls Wiki.

![Model comparison](reports/figures/model_comparison.png)

## Contents

1. [The task](#the-task)
2. [Data](#data)
3. [Models](#models)
4. [Results](#results)
5. [Weapon embeddings: similar by stats vs similar by usage](#weapon-embeddings-similar-by-stats-vs-similar-by-usage)
6. [Full builds: every slot, under the game's rules](#full-builds-every-slot-under-the-games-rules)
7. [Builds against a boss](#builds-against-a-boss)
8. [Serving: API, demo, Docker](#serving-api-demo-docker)
9. [Reproduce everything](#reproduce-everything)
10. [Project structure](#project-structure)
11. [Data and privacy](#data-and-privacy)
12. [Limitations and next steps](#limitations-and-next-steps)

## The task

Each example is a real build with its **main weapon (right hand 1) hidden**. A model
sees everything else and must rank the 223 candidate weapons (every weapon in the game
except shields) so that the hidden one comes first.

Every model gets the same inputs, in two forms (see
[`features.py`](src/ds3_build_advisor/features.py)):

* **tokens**, a bag of discrete facts: `class=Knight`, `covenant=...`, `two_hand`,
  `strength=40-49`, `level=120-125`, `armor=...`, `ring=...`, `spell=...`, the other
  weapons (`rh=...` for right hands 2–3, `lh=...` for the left hand), and **style tags**
  such as `tag=pvp` or `tag=faith` found in the build's title and description;
* **12 numeric features**: the nine stats, level, hollowing and two-handing, scaled
  with fixed constants (nothing fitted, so nothing leaks from the test set).

Two evaluation scenarios use the same test builds:

| Scenario | Inputs | Why |
|---|---|---|
| **Full build** | everything except the main weapon | the classic "complete the build" task |
| **Profile only** | class, stats, level, two-handing, style tags | what a visitor of the demo usually types |

**Metrics** (see [`evaluation.py`](src/ds3_build_advisor/evaluation.py)): Recall@10
(is the hidden weapon in the top 10?), NDCG@10 (how high is it?), MRR, Recall@1 and
Coverage@10 (share of the 223 weapons that appear in at least one top 10, a check
against models that only recommend popular weapons). Ties are given their average
rank, so a model cannot look good by giving many weapons the same score. Brackets are
95% bootstrap confidence intervals over test builds.

## Data

**Collection** ([`data/collect.py`](src/ds3_build_advisor/data/collect.py)). The 2,526
pages of the public API (252,559 builds, April 2016 to November 2026) were downloaded
one request at a time with a 3-second pause, resumably, with retries that respect
`Retry-After`. The item catalog (286 weapons with damage and scaling for each of the
16 infusions, 361 armor pieces, 116 rings, 106 spells, 10 starting classes) is parsed
from the planner's own JavaScript bundle, without executing it
([`data/js_literal.py`](src/ds3_build_advisor/data/js_literal.py)).

**Cleaning** ([`dataset.py`](src/ds3_build_advisor/dataset.py),
[notebook 02](notebooks/02_dataset.ipynb)):

| Step | Removed | Remaining |
|---|---:|---:|
| Raw builds | | 252,559 |
| Impossible stats (below the class minimum or above 99) | 2,078 | 250,481 |
| Untouched starting class (empty template) | 2,723 | 247,758 |
| No main weapon | 17,405 | 230,353 |
| Main weapon is a shield | 7,963 | 222,390 |
| Unknown item id | 1 | 222,389 |
| Exact duplicate of an earlier build | 8,933 | **213,456** |

**Split by time**, not at random: the oldest 80% of builds train the models, the next
10% tune them, the newest 10% test them, once.

| Split | Builds | Period |
|---|---:|---|
| Train | 170,765 | Apr 2016 – May 2020 |
| Validation | 21,345 | May 2020 – Aug 2021 |
| Test | 21,346 | Aug 2021 – Nov 2026 |

A random split would be optimistic: the community's favourite weapons drift. Sellsword
Twinblades, for example, go from 1.5% of training builds to 3.1% of test builds, while
Astora Straight Sword falls from 1.1% to 0.3%.

The 223 candidates are all used at least once; the 10 most common make up only 22.9%
of builds, and 23% of builds have at least one style tag. 54.6% of main weapons are
infusable (the rest are boss and unique weapons), which is the population of the
second task, infusion prediction.

## Models

All models implement the same two methods, `fit(train)` and `score(builds)` returning
one score per candidate weapon ([`models/`](src/ds3_build_advisor/models)).

| Model | Idea |
|---|---|
| Popularity | Most used weapons first, the same list for everyone |
| Popularity + requirements | The same, but weapons the build can actually wield come first (two-handing multiplies strength by 1.5, as in the game) |
| Co-occurrence | Counts of each token with each weapon, turned into scores either by averaging P(weapon \| token) over the build's tokens or as naive Bayes, log P(weapon) + Σ log P(token \| weapon); the variant and the smoothing are chosen on validation |
| Matrix factorization (ALS) | Implicit-feedback ALS on the build × (token + weapon) matrix; a new build's vector is computed exactly by least squares ("fold-in"), checked against the `implicit` library in the tests |
| Logistic regression | Multinomial logistic regression on tokens + numeric features |
| Gradient boosting (LightGBM) | Multiclass LightGBM on the same features, with early stopping |
| Neural network | Mean of learned token embeddings + numeric features → MLP → dot product with a learned vector per weapon. Trained on the GPU; 25% of training builds have their equipment tokens removed at each epoch, so the model also works when only the profile is known |

**Protocol** ([`train.py`](src/ds3_build_advisor/train.py)): every model's
hyperparameters are chosen on the validation set (grid in `model_specs`), the chosen
configuration is refitted on train + validation, and the test set is scored once. The
full run takes about 20 minutes on a desktop PC with a consumer GPU.

## Results

Test set: the 21,346 newest builds (August 2021 to November 2026), scored once, after
tuning. Every tuning run is listed in [notebook 03](notebooks/03_model_comparison.ipynb)
and [`reports/results.json`](reports/results.json).

**Full build known** (everything except the main weapon):

| Model | Recall@10 | NDCG@10 | MRR | Recall@1 | Coverage@10 |
|---|---|---|---|---|---:|
| Popularity | 0.245 [0.239, 0.250] | 0.131 [0.127, 0.134] | 0.119 | 0.045 | 0.04 |
| Popularity + requirements | 0.440 [0.434, 0.447] | 0.238 [0.234, 0.242] | 0.199 | 0.092 | 0.38 |
| Co-occurrence | 0.637 [0.630, 0.643] | 0.436 [0.430, 0.441] | 0.388 | 0.269 | 1.00 |
| Matrix factorization (ALS) | 0.599 [0.593, 0.605] | 0.404 [0.399, 0.409] | 0.357 | 0.241 | 0.80 |
| Logistic regression | 0.738 [0.733, 0.744] | 0.536 [0.531, 0.541] | 0.484 | 0.360 | 0.97 |
| **Gradient boosting (LightGBM)** | **0.792** [0.787, 0.798] | **0.603** [0.598, 0.608] | **0.553** | **0.433** | 1.00 |
| Neural network (served) | 0.775 [0.770, 0.781] | 0.577 [0.572, 0.582] | 0.525 | 0.402 | 1.00 |

**Profile only** (class, stats, level, two-handing, style tags):

| Model | Recall@10 | NDCG@10 | MRR | Recall@1 | Coverage@10 |
|---|---|---|---|---|---:|
| Popularity | 0.245 [0.239, 0.250] | 0.131 [0.127, 0.134] | 0.119 | 0.045 | 0.04 |
| Popularity + requirements | 0.440 [0.434, 0.447] | 0.238 [0.234, 0.242] | 0.199 | 0.092 | 0.38 |
| Co-occurrence | 0.575 [0.569, 0.582] | 0.365 [0.360, 0.370] | 0.317 | 0.196 | 0.88 |
| Matrix factorization (ALS) | 0.505 [0.499, 0.511] | 0.322 [0.317, 0.327] | 0.282 | 0.174 | 0.73 |
| Logistic regression | 0.602 [0.596, 0.609] | 0.384 [0.379, 0.389] | 0.333 | 0.211 | 0.91 |
| **Gradient boosting (LightGBM)** | **0.673** [0.666, 0.679] | **0.457** [0.452, 0.462] | **0.403** | **0.277** | 1.00 |
| Neural network (served) | 0.657 [0.651, 0.664] | 0.440 [0.435, 0.446] | 0.388 | 0.261 | 0.98 |

**What the numbers say:**

* **Game rules alone go a long way, learning goes further.** Keeping only the weapons a
  build can wield nearly doubles popularity's Recall@10 (24.5% → 44.0%); the best model
  adds another 35 points.
* **LightGBM wins in both scenarios**, then the neural network, then logistic
  regression; the confidence intervals do not overlap. Co-occurrence and ALS, which see
  stats only as ranges, are well behind.
* **The models do not just recommend the meta.** On builds whose main weapon is *not*
  one of the 20 most used, popularity + requirements finds it in the top 10 for 13.9% of
  builds, LightGBM for 69.9% (91.8% for the top 20). With the full build, every model
  except ALS (80%) and the popularity baselines puts at least 97% of the 223 weapons in
  some build's top 10.
* **Equipment matters**: without it, LightGBM drops from 0.603 to 0.457 NDCG@10. The
  neural network, trained with randomly dropped equipment for this case, narrows its gap
  to LightGBM (0.016 instead of 0.026) but does not close it.
* **Hardest cases**: light weapons that most builds can wield (daggers, piercing
  swords: 61–64% Recall@10 for the served model) against 85% for ultra greatswords,
  which only 39% of test builds can wield.

**Which model is served, and why.** The API and the demo use the neural network, which
is 0.026 NDCG@10 behind LightGBM on full builds and 0.016 from the profile alone. It
exports to 0.5 MB of NumPy arrays and runs with NumPy only, whereas the LightGBM model
has 34,342 trees (154 rounds × 223 classes) and would add LightGBM to every runtime
image. Its weapon vectors are also the usage space of the weapon explorer below.

**Example** (served model, a level-120 Sorcerer with 60 intelligence, style "sorcery"):
Court Sorcerer's Staff 25.8%, Longsword (crystal) 25.5%, Scholar's Candlestick 15.9%,
Estoc (crystal) 8.4%, Heysel Pick 6.7% (2 strength missing). The model never sees a
weapon's requirements or damage; it learned from players that sorcerers carry a staff
and crystal-infused swords. More examples in notebook 03.

**Infusion.** For the 11,987 test builds whose main weapon can be infused, a
multinomial logistic regression (stats, weapon type, and how often each infusion was
chosen for that weapon) suggests the player's actual infusion first 62.8% of the time
and in its top 3 88.5% of the time, against 37.4% for the most common infusion for that
weapon and 11.4% for no infusion.

## Weapon embeddings: similar by stats vs similar by usage

[`embeddings.py`](src/ds3_build_advisor/embeddings.py),
[notebook 04](notebooks/04_weapon_embeddings.ipynb). Two ways to say that two weapons
are similar:

* **by stats**: each weapon's catalog numbers for its uninfused version (weight,
  requirements, base damage and scaling, status effects), standardized; the weapon type
  is not an input;
* **by usage**: the weapon vectors of the neural model's last layer; two weapons are
  close when the model recommends them to the same builds.

Over the 222 weapons used as a main weapon in at least 30 training builds:

| | |
|---|---:|
| Average overlap of the 10 nearest neighbours (random lists: 4.5%) | 37.6% |
| Spearman correlation between the two similarity matrices | 0.45 |
| Neighbours of the same weapon type, by stats | 24.7% |
| Neighbours of the same weapon type, by usage | 28.0% |

![Weapon maps](reports/figures/weapon_maps.png)

The stats map runs from light weapons (daggers, curved swords) to heavy ones (great
hammers, ultra greatswords), with catalysts and weapons with magic, fire or lightning
damage apart. The usage map is organised by build instead: strength weapons on one side,
dexterity weapons on the other, staffs together.

* **Longsword**: by stats, its neighbours are mostly axes of similar weight and
  requirements; by usage, other straight and thrusting swords (Estoc, Rapier, Dark Sword).
* **Uchigatana**: by stats, other bleed weapons of every type (Carthus Shotel, Great
  Scythe, Bloodlust); by usage, the dexterity weapons players pick instead (Sellsword
  Twinblades, Crow Quills).
* **Usage twins** whose stats are unrelated: Scholar's Candlestick, a melee weapon that
  also casts sorceries, is closest by usage to Sage's Crystal Staff.

The usage space holds what a stats calculator cannot know: which weapons players treat
as alternatives. The demo shows both neighbour lists for any weapon.

## Full builds: every slot, under the game's rules

The second model completes a whole build: four hand slots, four armor pieces, up to
four rings and up to ten spells ([`slots.py`](src/ds3_build_advisor/slots.py)). Any
slot can stay empty, and rings and spells end with "no more" (END).

**Model** ([`models/completion.py`](src/ds3_build_advisor/models/completion.py)). The
same architecture as the main-weapon network, with one output per (slot, item). It is
trained the way it is used: at every epoch, a random part of every build is hidden, and
the network must predict a missing item of each undecided slot (or END) from the
profile and the visible items. Two details make the generated builds realistic; both
were found by comparing generated builds with real ones, and both have regression
tests:

* **"Not decided yet" tokens.** Without them, an armor slot that is simply not chosen
  yet looked like a deliberately empty one, and generated builds came out naked.
* **Calibrated ring and spell sets.** Training goes through the same intermediate states
  as generation (0, 1, 2... items already chosen), each counting once per build.
  Otherwise "no spell chosen yet" looked like "this caster uses no spells".

**Rules** ([`rules.py`](src/ds3_build_advisor/rules.py)), read from the planner's code
like the item catalog:

* **Equip load:** vitality + 40, multiplied by ring effects (Havel's Ring, Ring of
  Favor). Burden is the total weight (armor, rings, weapons) over that load.
* **Burden limit:** 70% by default, the default of the planner's armor optimizer.
  Players aim for it too: the median real build sits at 68%.
* **Attunement slots:** they depend on attunement and rings, and each spell uses its own
  number of slots.
* **Rings:** one ring per name (no Havel's Ring with Havel's Ring+1).
* **Strength:** two-handing gives the 1.5 strength bonus; bows always get it, paired
  weapons (twinblades, claws) never do.

[`generate.py`](src/ds3_build_advisor/generate.py) fills weapons, rings, spells, then
armor, which uses the weight budget that is left. For weapons, rings and spells it takes
the network's best item among those the rules allow; leaving a slot empty competes with
all of them together. Items the user locks are kept, and every later choice takes them
into account.

**The armor is chosen as a set.** The four pieces share one weight budget: chosen one at
a time, the likeliest chest could use it up and leave odd pieces for the rest (a base
Warrior got Havel's Armor with a Loincloth the network gives 0%; a Mercenary got no
leggings at all). A beam search keeps the 8 best partial sets, scored by the sum of the
log probabilities of their pieces, and returns the best complete set. The width was
chosen on validation builds: exact matches with the player's own pieces cannot separate
widths 1, 4 and 8 (within one standard error), and 8 has the fewest odd pieces. On the
test builds:

| Armor (1,000 test profiles) | Real builds | One piece at a time | **As a set** |
|---|---:|---:|---:|
| All four pieces | 86.1% | 91.7% | **99.2%** |
| One complete set | 27.9% | 35.3% | **77.3%** |
| A piece the network gives < 1% | | 27.8% | **5.6%** |
| Player's own piece | | 7.9% | **8.4%** |

Players mix sets far more than the generator does: the search returns the single most
likely outfit, while a real outfit is one of many likely ones.

**Results** on the same 21,346 test builds. In each build, one item of a slot is hidden
and ranked among that slot's candidates, with the rest of the build visible or with the
profile only (NDCG@10; per-slot confidence intervals in
[notebook 05](notebooks/05_full_builds.ipynb), none of which overlap between the network
and co-occurrence):

| Slot | Builds | Popularity | Co-occurrence | **Network** | Co-occurrence | **Network** |
|---|---:|---:|---:|---:|---:|---:|
| | | *rest of build* | *rest of build* | *rest of build* | *profile only* | *profile only* |
| Main weapon (right 1) | 21,346 | 0.131 | 0.439 | **0.523** | 0.367 | **0.444** |
| Right hand 2 | 10,000 | 0.246 | 0.325 | **0.389** | 0.283 | **0.334** |
| Left hand 1 | 19,183 | 0.292 | 0.445 | **0.515** | 0.371 | **0.410** |
| Left hand 2 | 11,240 | 0.300 | 0.400 | **0.476** | 0.379 | **0.417** |
| Head | 18,571 | 0.144 | 0.572 | **0.602** | 0.248 | **0.278** |
| Chest | 19,103 | 0.144 | 0.632 | **0.687** | 0.226 | **0.257** |
| Hands | 18,885 | 0.163 | 0.608 | **0.659** | 0.219 | **0.244** |
| Legs | 19,128 | 0.188 | 0.637 | **0.691** | 0.235 | **0.264** |
| Rings | 20,560 | 0.435 | 0.532 | **0.661** | 0.462 | **0.546** |
| Spells | 12,625 | 0.228 | 0.512 | **0.577** | 0.423 | **0.484** |
| **Mean** | | 0.227 | 0.510 | **0.578** | 0.321 | **0.368** |

* **Armor:** once the other pieces are known, armor is the easiest to complete, since
  players wear sets. From the profile alone it is the hardest: many sets suit the same
  stats.
* **Rings and spells** are well predicted even from the profile: stats and style decide
  them.
* **The main weapon:** from the profile alone, the full-build network matches the
  dedicated main-weapon network (0.444 vs 0.440).

**Whole generated builds vs real ones** (1,000 test profiles; single slots: share of
builds with the slot filled; rings and spells: items per build):

| | Main | Right 2 | Left 1 | Left 2 | Head | Chest | Hands | Legs | Rings | Spells |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real builds | 100.0% | 45.0% | 89.2% | 53.0% | 88.0% | 89.5% | 89.3% | 89.9% | 3.80 | 1.63 |
| Generated | 100.0% | 31.8% | 99.6% | 47.2% | 99.6% | 99.6% | 99.4% | 99.2% | 4.00 | 1.68 |

The median burden is 62% for generated builds and 68% for real ones. Generation takes
the most likely choice at every step, so slots that most players fill are always
filled, and slots that most leave empty are filled less often.

**Example** (a level-120 Sorcerer with 60 intelligence and 35 attunement, style
"sorcery"):
* **Weapons:** Court Sorcerer's Staff and Scholar's Candlestick.
* **Armor:** Crown of Dusk and the Sorcerer set.
* **Rings:** Bellowing Dragoncrest, Young Dragon, Sage Ring+2 and Magic Clutch.
* **Spells:** five sorceries in five attunement slots (Crystal Soul Spear, Homing
  Crystal Soulmass...).
* **Burden:** 33%.

![Full-build comparison](reports/figures/full_build_comparison.png)

## Builds against a boss

Some bosses burn, some freeze, some shrug off fire. The full build can be prepared for
any of the 25 bosses of the base game and both DLCs
([`boss.py`](src/ds3_build_advisor/boss.py), [notebook 06](notebooks/06_boss_builds.ipynb)).
This part is game knowledge, not a learned model: only 118 builds name the single boss
they are made for ("vs Midir", "Friede killer"), far too few to learn from.

**Boss table** ([`resources/bosses.json`](src/ds3_build_advisor/resources/bosses.json),
built by [`data/bosses.py`](src/ds3_build_advisor/data/bosses.py)): what hurts each
boss (weak, resistant or immune, per damage type, from the enemy box of its wiki page)
and the damage types it deals (read from each article, with a note on the evidence).
Source: the [Dark Souls Wiki on Fandom](https://darksouls.fandom.com/), CC BY-SA 3.0,
read through its API one page at a time. The Fextralife wiki was not used: its terms
forbid automated collection.

**Matchups:**
* **Armor and rings**: protection against the damage types the boss deals (absorption
  for physical, magic, fire, lightning and dark; resistance for bleed, poison, frost and
  curse), standardized among a slot's candidates. Old Demon King: Flame Stoneplate
  Ring+2 and Ring of Steel Protection+3; Sister Friede: Chillbite Ring; Midir: the Dark
  and Flame Stoneplate rings.
* **Infusion of the main weapon**: the share of each damage type in the weapon's base
  damage times the boss's defense against it. For a Longsword: lightning against Yhorm
  (immune to fire, bleed and poison), dark or deep against Old Demon King (resists
  fire, weak to dark), chaos or fire against Aldrich (weak to fire and lightning).

The generator tilts the network's probabilities toward good matchups,
p'(item) ∝ p(item) · exp(focus · score), while whether a slot is filled stays the
network's decision. Builds still look like what players wear, leaning toward the fight.

**Do players who build for a boss gear up for it?** Not measurably. Compared with 2,000
builds that name no boss (each paired with a random boss), their armor scores no better
against their boss (0.18 [0.05, 0.32] vs 0.15 [0.12, 0.18], in standard deviations).
Fitting the focus that best explains their real pieces gives 0.05 [-0.15, 0.28] for
armor, and 0.34 for rings but 0.23 for the control builds too: the ring score also
captures a general taste for protective rings. So the data cannot set the focus; it is
a setting, 1 by default. At focus 1 the generated armor goes from +0.19 to +0.49
standard deviations of protection against the boss, the rings from -0.10 to +0.55, and
about half of the armor and rings change (set distance 0.47; 0.64 at focus 2).

**Example** (a Mercenary with 40 dexterity, Sellsword Twinblades): the Fallen Knight set
without a boss; against Old Demon King the Faraam set at focus 1 and the Black Iron set,
known for its fire absorption, at focus 2, with the Ring of Steel Protection+3; against
Friede at focus 2, the Millwood Knight set. The infusion model is very sure that
Twinblades are infused Sharp (82%), so the boss rarely overturns it; dark (Old Demon
King) and lightning (Yhorm) rise into the top three at focus 2.

![Boss focus](reports/figures/boss_focus.png)

## Serving: API, demo, Docker

The served models are the two neural networks (main weapon, full build). They are
exported to plain NumPy arrays, so the API, the demo and the Docker image need neither
PyTorch nor the training libraries.
[`serving.py`](src/ds3_build_advisor/serving.py) validates a build like the game would
(stats between the class minimum and 99, known item names) and returns, for each
recommended weapon, its probability, its requirements, the stat points still missing,
and the three most likely infusions.

**API** ([`api.py`](src/ds3_build_advisor/api.py), FastAPI):

```bash
uv run uvicorn ds3_build_advisor.api:app --reload   # docs at http://127.0.0.1:8000/docs
```

| Endpoint | |
|---|---|
| `GET /health` | status, served model and training date |
| `GET /model` | model, hyperparameters, training data and test metrics |
| `GET /options` | classes with base stats, style tags, item names, bosses |
| `POST /recommend` | ranked weapons for a build (422 for an impossible build) |
| `POST /build` | a complete build within the rules; locked items are kept; optionally prepared for a boss |
| `GET /bosses` | every boss: damage dealt, weaknesses, resistances, immunities, wiki page |
| `GET /weapons/{id}/similar?space=usage\|stats` | nearest weapons in either space |

```bash
curl -X POST http://127.0.0.1:8000/recommend -H "Content-Type: application/json" -d '{
  "build": {"starting_class": "Knight", "two_hand": true, "style": ["pvp"],
            "stats": {"vigor": 27, "attunement": 10, "endurance": 20, "vitality": 15,
                      "strength": 40, "dexterity": 13, "intelligence": 9, "faith": 9, "luck": 7}},
  "k": 5}'
```

`POST /build` takes the same `build`, plus optional `weapons` to keep in given hands
(`{"right1": "Claymore"}`), a `burden_limit` (default 0.70), and optionally a `boss` and
a `boss_focus` (default 1). Any armor, rings and spells in the build are kept; the model
chooses the rest. It returns every slot with its item, the model's probability, the
next best allowed alternatives and, for the main weapon, infusions; plus the weight,
equip load, burden and attunement slots used, and the boss's summary. Weapons and build
items also carry an `image` link to their picture on the wiki (see below).

**Demo** ([`app/streamlit_app.py`](app/streamlit_app.py), Streamlit): pick a class,
set the stats and style; optionally lock armor, rings, spells and other weapons you
already use. Four tabs: the top main weapons with their requirements and infusions; a
complete build shown as an equipment screen (weapons, armor, rings and spells, all
chosen by the model unless locked, with the model's main weapon or one you pick, an
adjustable weight limit, equip load and attunement gauges, and an optional boss to
prepare for); the weapon explorer, which compares any weapon's neighbours by stats and
by usage; and notes on the models. The look is inspired by the game's menus: a theme
in [`.streamlit/config.toml`](.streamlit/config.toml) (Cinzel and EB Garamond from
Google Fonts) and HTML components in [`app/components.py`](app/components.py). Items
are shown with their in-game pictures, *linked* from the Dark Souls Wiki on Fandom
([`data/images.py`](src/ds3_build_advisor/data/images.py)): the repository stores only
the links (821 of the 824 catalog items have one), and the viewer's browser loads the
pictures from the wiki. The header sits on Dark Souls III key art (the knight in
embers), linked the same way and faded into the page. Motion stays quiet, like the
game's menus: on the first view the title, rows, tiles and bars fade in one after
another; afterwards, tabs settle in quickly and results give a short fade when they
update. Only opacity and transform are animated, and with the system's "reduce motion"
setting everything becomes a plain fade.

```bash
uv run streamlit run app/streamlit_app.py
```

**Docker**: the image contains the runtime dependencies, the code and the trained
artifacts only.

```bash
docker build -t ds3-build-advisor .
docker run -p 8000:8000 ds3-build-advisor                         # API
docker run -p 8501:8501 ds3-build-advisor streamlit run app/streamlit_app.py \
    --server.port 8501 --server.address 0.0.0.0                   # demo
```

**Deploying the demo** on [Streamlit Community Cloud](https://streamlit.io/cloud)
(free): *Create app* → this repository, branch `main`, main file
`app/streamlit_app.py`, Python 3.12. The demo's dependencies are pinned in
[`app/requirements.txt`](app/requirements.txt), and the trained model is in
[`artifacts/`](artifacts), so nothing else is needed. The Docker image also runs as is
on any container host (for example a Hugging Face Docker Space).

## Reproduce everything

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 itself). On Linux
PyTorch is installed from the CPU index; on Windows from the CUDA 12.8 index.

```bash
uv sync                                                # environment (runtime + dev + training)
uv run python -m ds3_build_advisor.data.catalog        # item catalog (two requests)
uv run python -m ds3_build_advisor.data.collect        # all builds (~2h40, resumable)
uv run python -m ds3_build_advisor.dataset             # clean + split (~30 s)
uv run python -m ds3_build_advisor.train               # tune, fit, evaluate, export (~20 min)
uv run python -m ds3_build_advisor.embeddings          # weapon neighbours and maps (seconds)
uv run python -m ds3_build_advisor.train_builds        # full-build model (~30 min)
uv run python -m ds3_build_advisor.data.bosses         # boss table (25 wiki pages, ~1 min)
uv run python -m ds3_build_advisor.data.images         # links to item pictures (~1 min)
uv run python -m ds3_build_advisor.boss_evaluation     # boss checks and focus curve (~5 min)
```

`train` writes `reports/results.{json,md}` and the serving artifacts in `artifacts/`;
`embeddings` adds `artifacts/weapon_neighbors.json` and the maps; `train_builds` writes
`reports/full_build_results.{json,md}` and `artifacts/build_model.npz`; `data.bosses`
writes `src/ds3_build_advisor/resources/bosses.json` and `boss_evaluation`
`reports/boss_results.json`. For a smoke test of
the whole pipeline in about a minute, build the dataset from the 10-page sample instead
(this overwrites `data/processed/`) and train with tiny grids:

```bash
uv run python -m ds3_build_advisor.data.sample                          # 10 pages
uv run python -m ds3_build_advisor.dataset --pages-dir data/raw/sample
uv run python -m ds3_build_advisor.train --quick   # writes models/artifacts_quick/
```

```bash
uv run pytest           # 164 tests
uv run ruff check .     # lint
```

The tests run every model on synthetic builds generated from a known rule (each model
must learn it), check the evaluation metrics on hand-computed cases and the game rules
against the planner's formulas, generate complete builds that must respect those rules
and fill their slots like real builds (with regression tests for the generation bugs
found along the way), compare the NumPy serving code with PyTorch and the ALS fold-in
with the `implicit` library, and drive the API and the Streamlit demo end to end. GitHub Actions runs lint and tests, then builds
the Docker image and queries the API inside it.

Notebooks: [01 API exploration](notebooks/01_api_exploration.ipynb),
[02 dataset](notebooks/02_dataset.ipynb),
[03 model comparison](notebooks/03_model_comparison.ipynb),
[04 weapon embeddings](notebooks/04_weapon_embeddings.ipynb),
[05 full builds](notebooks/05_full_builds.ipynb),
[06 builds against a boss](notebooks/06_boss_builds.ipynb).

## Project structure

```
src/ds3_build_advisor/
├── data/
│   ├── api.py           MugenMonkey client: rate limit, removes personal fields
│   ├── js_literal.py    reads data tables from the planner's JavaScript, without running it
│   ├── catalog.py       item catalog: weapons × infusions, armor, rings, spells, classes
│   ├── collect.py       resumable crawl with retries
│   ├── sample.py        small exploration sample
│   ├── storage.py       atomic page files
│   ├── bosses.py        boss table from the Dark Souls Wiki; builds that name a boss
│   └── images.py        links to item pictures on the Dark Souls Wiki
├── resources/           the boss table (CC BY-SA 3.0) and the picture links
├── dataset.py           cleaning, targets, style tags, time split
├── features.py          tokens, numeric features, weapon requirements, encoder
├── evaluation.py        Recall@k, NDCG@k, MRR, coverage, bootstrap intervals
├── models/              popularity, co-occurrence, ALS, logistic regression,
│                        LightGBM, neural network, infusion model,
│                        full-build network and its baselines (completion.py)
├── train.py             main weapon: tuning, final fit, test evaluation, export
├── embeddings.py        stats space vs usage space, neighbours, t-SNE maps
├── rules.py             equip load, burden, attunement slots, ring effects
├── slots.py             whole builds as slot families, for the full-build model
├── generate.py          complete a build slot by slot under the rules
├── boss.py              armor, ring and infusion matchups against a boss
├── boss_evaluation.py   do boss hunters gear up? what does the focus do?
├── train_builds.py      full build: tuning, final fit, test evaluation, export
├── serving.py           validation + recommendations from the exported arrays
└── api.py               FastAPI app
app/streamlit_app.py     demo (look: app/components.py, .streamlit/config.toml)
artifacts/               trained models served by the API and the demo (1.7 MB)
notebooks/               exploration and results, executed
reports/                 results tables and figures
tests/                   164 tests on synthetic data
```

## Data and privacy

* **Respectful collection**: one request at a time, at least 3 seconds apart, a
  descriptive User-Agent, and retries that back off. The site's `robots.txt` allows it.
* **No personal data**: the API returns an author name and a user id with each build.
  The client deletes both **before** anything is written to disk, so they never exist
  in this project's files. Build titles and descriptions are only used to extract the
  17 style tags, then dropped.
* **Boss data**: 27 pages of the Dark Souls Wiki on Fandom, read through its API (which
  its `robots.txt` allows) with a pause between requests. Only the resulting table is
  committed, credited and under the wiki's CC BY-SA 3.0 license.
* **Item pictures**: the game's own icons, which belong to FromSoftware. They are not
  copied into this repository: it holds only links to the wiki's image server (gathered
  through the same API, about 30 requests), and the demo credits the source.
* **No redistribution**: the collected builds stay local (`data/` is git-ignored).
  This repository contains the code to collect them, aggregate statistics, and the
  trained model, which holds learned weights and the item catalog (game data: names,
  requirements, damage), not player builds.

## Limitations and next steps

* **Planner builds are not gameplay**: they are what players plan and share, including
  cosplay and joke builds, not what they win with.
* **Same author on both sides of the split**: user ids are deleted for privacy, so
  builds by one person can appear in train and test, and the model may partly learn
  that person's habits. The time split reduces this but cannot rule it out.
* **Style tags are sparse** (23% of builds) and keyword-based. A text model on titles
  could extract more, but titles sometimes name the weapon (the exact name appears in
  1.9% of them), which would have to be masked first so as not to leak the answer.
* **Generation returns the most likely build**: weapons, rings and spells take the most
  likely allowed choice at each step, and the armor the most likely set. Builds are
  coherent but not diverse: a slot that most players fill is always filled, the armor
  is a complete set far more often than players wear one, and the same profile always
  gets the same build. Sampling would give alternatives.
* **Not every rule is enforced**: spells are not tied to the matching catalyst (the
  network learns that sorcerers carry staffs), and only the main weapon gets infusion
  suggestions.
* **The boss layer is knowledge, not learned**: 118 builds are too few to learn how
  players prepare for a boss, or to set the focus. The damage a boss deals was read
  from the wiki's articles, every damage type counts the same (a boss's main and minor
  attacks alike), physical sub-types (strike, slash, thrust) are not used for scoring,
  and spells are not matched against bosses (the catalog has no spell damage types).

## License

Code released under the [MIT License](LICENSE). The boss table
(`src/ds3_build_advisor/resources/bosses.json`) is derived from the
[Dark Souls Wiki on Fandom](https://darksouls.fandom.com/) and shared under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Item pictures and the
background art are FromSoftware's game art, shown from the wiki and not distributed
here. Dark Souls III
is a trademark of FromSoftware / Bandai Namco; this project is not affiliated with them
or with MugenMonkey.
