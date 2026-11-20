NDCG@10 per slot (everything else visible):

| Slot | Builds | Popularity | Co-occurrence | Neural network |
|---|---:|---:|---:|---:|
| right1 | 21,346 | 0.131 | 0.439 | 0.523 |
| right2 | 10,000 | 0.246 | 0.325 | 0.389 |
| left1 | 19,183 | 0.292 | 0.445 | 0.515 |
| left2 | 11,240 | 0.300 | 0.400 | 0.476 |
| head | 18,571 | 0.144 | 0.572 | 0.602 |
| body | 19,103 | 0.144 | 0.632 | 0.687 |
| arms | 18,885 | 0.163 | 0.608 | 0.659 |
| legs | 19,128 | 0.188 | 0.637 | 0.691 |
| ring | 20,560 | 0.435 | 0.532 | 0.661 |
| spell | 12,625 | 0.228 | 0.512 | 0.577 |
| mean |  | 0.227 | 0.510 | 0.578 |

NDCG@10 per slot (profile only):

| Slot | Builds | Popularity | Co-occurrence | Neural network |
|---|---:|---:|---:|---:|
| right1 | 21,346 | 0.131 | 0.367 | 0.444 |
| right2 | 10,000 | 0.246 | 0.283 | 0.334 |
| left1 | 19,183 | 0.292 | 0.371 | 0.410 |
| left2 | 11,240 | 0.300 | 0.379 | 0.417 |
| head | 18,571 | 0.144 | 0.248 | 0.278 |
| body | 19,103 | 0.144 | 0.226 | 0.257 |
| arms | 18,885 | 0.163 | 0.219 | 0.244 |
| legs | 19,128 | 0.188 | 0.235 | 0.264 |
| ring | 20,560 | 0.435 | 0.462 | 0.546 |
| spell | 12,625 | 0.228 | 0.423 | 0.484 |
| mean |  | 0.227 | 0.321 | 0.368 |

Network: {'dim': 64, 'hide_prob': 0.5}, 173 epochs.

Builds generated from 1,000 test profiles vs the real builds (single slots: share filled; rings and spells: items per build; player's item: share of generated items the player also used):

| Slot | Real | Generated | Player's item |
|---|---:|---:|---:|
| right1 | 1.00 | 1.00 | 24.2% |
| right2 | 0.45 | 0.32 | 17.1% |
| left1 | 0.89 | 1.00 | 22.5% |
| left2 | 0.53 | 0.47 | 16.6% |
| head | 0.88 | 1.00 | 10.7% |
| body | 0.90 | 1.00 | 7.9% |
| arms | 0.89 | 0.99 | 7.5% |
| legs | 0.90 | 0.99 | 7.5% |
| ring | 3.80 | 4.00 | 45.7% |
| spell | 1.63 | 1.68 | 36.5% |

Burden: median 68% real vs 62% generated; at most 70%: 65% real vs 100% generated.

Armor search width, compared on 1,000 validation builds (1 = one piece at a time). Within one standard error (0.5%) of the best share of player's own pieces: 1, 4, 8; of these, the fewest odd pieces: **8**.

| | Real | Beam 1 | Beam 2 | Beam 4 | Beam 8 | Beam 16 |
|---|---:|---:|---:|---:|---:|---:|
| All four pieces | 85.4% | 89.2% | 95.2% | 97.1% | 98.3% | 98.6% |
| One complete set | 26.3% | 29.7% | 46.1% | 62.7% | 74.3% | 79.5% |
| Different chests | 88 | 60 | 64 | 66 | 63 | 64 |
| A piece the network gives < 1% | — | 27.4% | 18.2% | 10.2% | 5.1% | 2.3% |
| Player's own piece | — | 9.1% | 8.0% | 8.6% | 8.8% | 8.6% |

Armor on the test builds, one piece at a time vs chosen as a set:

| | Real | One at a time | As a set |
|---|---:|---:|---:|
| All four pieces | 86.1% | 91.7% | 99.2% |
| One complete set | 27.9% | 35.3% | 77.3% |
| Different chests | 92 | 54 | 57 |
| A piece the network gives < 1% | — | 27.8% | 5.6% |
| Player's own piece | — | 7.9% | 8.4% |
