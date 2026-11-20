NDCG@10 per slot (everything else visible):

| Slot | Builds | Popularity | Co-occurrence | Neural network |
|---|---:|---:|---:|---:|
| right1 | 21,346 | 0.131 | 0.439 | 0.538 |
| right2 | 10,000 | 0.246 | 0.325 | 0.402 |
| left1 | 19,183 | 0.292 | 0.445 | 0.531 |
| left2 | 11,240 | 0.300 | 0.400 | 0.490 |
| head | 18,571 | 0.144 | 0.572 | 0.611 |
| body | 19,103 | 0.144 | 0.632 | 0.694 |
| arms | 18,885 | 0.163 | 0.608 | 0.668 |
| legs | 19,128 | 0.188 | 0.637 | 0.699 |
| ring | 20,560 | 0.435 | 0.532 | 0.648 |
| spell | 12,625 | 0.228 | 0.512 | 0.567 |
| mean |  | 0.227 | 0.510 | 0.585 |

NDCG@10 per slot (profile only):

| Slot | Builds | Popularity | Co-occurrence | Neural network |
|---|---:|---:|---:|---:|
| right1 | 21,346 | 0.131 | 0.367 | 0.445 |
| right2 | 10,000 | 0.246 | 0.283 | 0.333 |
| left1 | 19,183 | 0.292 | 0.371 | 0.409 |
| left2 | 11,240 | 0.300 | 0.379 | 0.416 |
| head | 18,571 | 0.144 | 0.248 | 0.276 |
| body | 19,103 | 0.144 | 0.226 | 0.262 |
| arms | 18,885 | 0.163 | 0.219 | 0.245 |
| legs | 19,128 | 0.188 | 0.235 | 0.264 |
| ring | 20,560 | 0.435 | 0.462 | 0.544 |
| spell | 12,625 | 0.228 | 0.423 | 0.486 |
| mean |  | 0.227 | 0.321 | 0.368 |

Network: {'dim': 128, 'hide_prob': 0.5}, 101 epochs.

Builds generated from 1,000 test profiles vs the real builds (single slots: share filled; rings and spells: items per build; player's item: share of generated items the player also used):

| Slot | Real | Generated | Player's item |
|---|---:|---:|---:|
| right1 | 1.00 | 1.00 | 24.8% |
| right2 | 0.45 | 0.33 | 14.8% |
| left1 | 0.89 | 1.00 | 22.6% |
| left2 | 0.53 | 0.46 | 15.1% |
| head | 0.88 | 0.98 | 10.3% |
| body | 0.90 | 0.98 | 9.6% |
| arms | 0.89 | 0.98 | 6.7% |
| legs | 0.90 | 0.89 | 4.4% |
| ring | 3.80 | 3.96 | 45.3% |
| spell | 1.63 | 1.28 | 36.8% |

Burden: median 68% real vs 66% generated; at most 70%: 65% real vs 100% generated.
