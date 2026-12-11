# Phase 5 benchmark summary

Same cleaned rows, same split, same dropped columns, same metric and the same time
limit for both tools. Test scores are shown in normal units (lower is better for
log loss, RMSE and RMSLE). Mean +/- spread over the seeds.

normalized = (ours - dummy) / (AutoGluon - dummy): 0 = dummy, 1 = equal to AutoGluon.

## Per dataset

| dataset | metric | seeds ok (ours / AG) | failed (ours / AG) | ours deferred to Phase 12 | dummy (test) | ours (test) | AutoGluon (test) | ours (CV) | AutoGluon (own validation) | normalized | weak (< 0.8) | our winners |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| titanic | accuracy | 3 / 3 | 0 / 0 | 0 | 0.6145 +/- 0.0000 | 0.8361 +/- 0.0070 | 0.8454 +/- 0.0173 | 0.8338 +/- 0.0059 | 0.8553 +/- 0.0034 | 0.9661 +/- 0.0892 |  | linear |
| telco | ROC AUC | 3 / 3 | 0 / 0 | 0 | 0.5000 +/- 0.0000 | 0.8474 +/- 0.0085 | 0.8441 +/- 0.0077 | 0.8489 +/- 0.0029 | 0.8542 +/- 0.0021 | 1.0096 +/- 0.0032 |  | catboost |
| california | RMSE | 3 / 3 | 0 / 0 | 0 | 1.1523 +/- 0.0062 | 0.4387 +/- 0.0040 | 0.4323 +/- 0.0072 | 0.4471 +/- 0.0031 | 0.4453 +/- 0.0084 | 0.9911 +/- 0.0048 |  | catboost, lightgbm |

## Per seed

| dataset | seed | dummy | ours | AutoGluon | normalized | note |
|---|---|---|---|---|---|---|
| titanic | 1 | 0.6145 | 0.8268 | 0.8603 | 0.864 |  |
| titanic | 2 | 0.6145 | 0.8380 | 0.8212 | 1.081 |  |
| titanic | 3 | 0.6145 | 0.8436 | 0.8547 | 0.953 |  |
| telco | 1 | 0.5000 | 0.8393 | 0.8376 | 1.005 |  |
| telco | 2 | 0.5000 | 0.8592 | 0.8549 | 1.012 |  |
| telco | 3 | 0.5000 | 0.8438 | 0.8398 | 1.012 |  |
| california | 1 | 1.1461 | 0.4422 | 0.4404 | 0.997 |  |
| california | 2 | 1.1607 | 0.4408 | 0.4338 | 0.990 |  |
| california | 3 | 1.1501 | 0.4332 | 0.4228 | 0.986 |  |

Average normalized score over datasets: 0.989

## Time

Real seconds of each tool itself. Ours: the whole run (split, training, tuning,
final fit, test). AutoGluon: its fit and predict steps, with starting Python and
loading AutoGluon. AutoGluon's split uses our run's rows, so it is not counted.

| tool | limit | runs | average real seconds | average share of the limit | longest | over limit + 10% |
|---|---|---|---|---|---|---|
| ours | soft (old) | 9 | 642 | 107% | 856 s (143%) | 4 |
| AutoGluon | AutoGluon's own | 9 | 647 | 108% | 665 s (111%) | 1 |

Runs more than 10% over their limit:

- telco seed 2, ours: 856 s for a 600 s limit (soft (old))
- telco seed 3, ours: 675 s for a 600 s limit (soft (old))
- california seed 1, AutoGluon: 665 s for a 600 s limit (AutoGluon's own)
- california seed 2, ours: 727 s for a 600 s limit (soft (old))
- california seed 3, ours: 732 s for a 600 s limit (soft (old))

Note: our runs on titanic, telco, california (the first batch) used the old soft time limit. Tuning
could start a new trial shortly before its deadline, and the winner's final fit and
the test came on top, so these runs took up to 856 s. Their scores are kept as they were.
Since then our limit is firm: training, tuning, the final fit and the test end within
the limit. Our tool runs these datasets again in Phase 12.
