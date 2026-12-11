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
| credit_card_fraud | average precision | 1 / 3 | 0 / 0 | 2 | 0.0017 | 0.7113 | 0.8114 +/- 0.0087 | 0.7484 | 0.8591 +/- 0.0028 | 0.8826 |  | linear |
| adult | ROC AUC | 1 / 3 | 0 / 0 | 2 | 0.5000 | 0.9310 | 0.9322 +/- 0.0015 | 0.9274 | 0.9287 +/- 0.0003 | 0.9999 |  | xgboost |
| otto | log loss | 1 / 3 | 0 / 0 | 2 | 1.9505 | 0.5088 | 0.4721 +/- 0.0108 | 0.5087 | 0.4824 +/- 0.0107 | 0.9788 |  | xgboost |
| forest_cover | accuracy | 1 / 3 | 0 / 0 | 2 | 0.1429 | 0.8641 | 0.8717 +/- 0.0038 | 0.8537 | 0.8652 +/- 0.0034 | 0.9887 |  | lightgbm |
| obesity | accuracy | 1 / 3 | 0 / 0 | 2 | 0.1948 | 0.9128 | 0.9108 +/- 0.0020 | 0.9082 | 0.9081 +/- 0.0005 | 0.9990 |  | xgboost |
| house_prices | RMSLE | 1 / 3 | 0 / 0 | 2 | 0.4356 | 0.1196 | 0.1226 +/- 0.0063 | 0.1237 | 0.1278 +/- 0.0015 | 1.0088 |  | catboost |
| bike_sharing | RMSLE | 1 / 3 | 0 / 0 | 2 | 1.3716 | 1.2279 | 1.5249 +/- 0.0359 | 1.2636 | 1.0396 +/- 0.0882 | not meaningful |  | lightgbm |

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
| credit_card_fraud | 1 | 0.0017 | 0.7113 | 0.8057 | 0.883 |  |
| credit_card_fraud | 2 | 0.0017 | - | 0.8237 | - | ours: planned for Phase 12 |
| credit_card_fraud | 3 | 0.0017 | - | 0.8048 | - | ours: planned for Phase 12 |
| adult | 1 | 0.5000 | 0.9310 | 0.9311 | 1.000 |  |
| adult | 2 | 0.5000 | - | 0.9344 | - | ours: planned for Phase 12 |
| adult | 3 | 0.5000 | - | 0.9311 | - | ours: planned for Phase 12 |
| otto | 1 | 1.9505 | 0.5088 | 0.4775 | 0.979 |  |
| otto | 2 | 1.9505 | - | 0.4570 | - | ours: planned for Phase 12 |
| otto | 3 | 1.9505 | - | 0.4818 | - | ours: planned for Phase 12 |
| forest_cover | 1 | 0.1429 | 0.8641 | 0.8724 | 0.989 |  |
| forest_cover | 2 | 0.1429 | - | 0.8667 | - | ours: planned for Phase 12 |
| forest_cover | 3 | 0.1429 | - | 0.8760 | - | ours: planned for Phase 12 |
| obesity | 1 | 0.1948 | 0.9128 | 0.9135 | 0.999 |  |
| obesity | 2 | 0.1948 | - | 0.9090 | - | ours: planned for Phase 12 |
| obesity | 3 | 0.1948 | - | 0.9099 | - | ours: planned for Phase 12 |
| house_prices | 1 | 0.4356 | 0.1196 | 0.1223 | 1.009 |  |
| house_prices | 2 | 0.4145 | - | 0.1304 | - | ours: planned for Phase 12 |
| house_prices | 3 | 0.3711 | - | 0.1151 | - | ours: planned for Phase 12 |
| bike_sharing | 1 | 1.3716 | 1.2279 | 1.4837 | - | not meaningful |
| bike_sharing | 2 | 1.3716 | - | 1.5197 | - | ours: planned for Phase 12 |
| bike_sharing | 3 | 1.3716 | - | 1.5713 | - | ours: planned for Phase 12 |

Average normalized score over datasets: 0.980

## Time

Real seconds of each tool itself. Ours (firm, from the split): from the end of the
split to the saved test scores (leakage checks, EDA, training, tuning, final fit,
test). AutoGluon: its fit and predict steps, with starting Python and loading
AutoGluon. Loading, cleaning and the split are done once for both tools and are not
counted for either.

| tool | limit | runs | average real seconds | average share of the limit | longest | over limit + 10% |
|---|---|---|---|---|---|---|
| ours | soft (old) | 9 | 642 | 107% | 856 s (143%) | 4 |
| AutoGluon | AutoGluon's own | 30 | 557 | 110% | 698 s (116%) | 12 |
| ours | firm | 7 | 419 | 89% | 593 s (99%) | 0 |

Runs more than 10% over their limit:

- telco seed 2, ours: 856 s for a 600 s limit (soft (old))
- telco seed 3, ours: 675 s for a 600 s limit (soft (old))
- california seed 1, AutoGluon: 665 s for a 600 s limit (AutoGluon's own)
- california seed 2, ours: 727 s for a 600 s limit (soft (old))
- california seed 3, ours: 732 s for a 600 s limit (soft (old))
- credit_card_fraud seed 1, AutoGluon: 664 s for a 600 s limit (AutoGluon's own)
- credit_card_fraud seed 2, AutoGluon: 674 s for a 600 s limit (AutoGluon's own)
- otto seed 1, AutoGluon: 698 s for a 600 s limit (AutoGluon's own)
- otto seed 2, AutoGluon: 695 s for a 600 s limit (AutoGluon's own)
- otto seed 3, AutoGluon: 698 s for a 600 s limit (AutoGluon's own)
- forest_cover seed 1, AutoGluon: 337 s for a 300 s limit (AutoGluon's own)
- forest_cover seed 2, AutoGluon: 344 s for a 300 s limit (AutoGluon's own)
- forest_cover seed 3, AutoGluon: 341 s for a 300 s limit (AutoGluon's own)
- house_prices seed 3, AutoGluon: 336 s for a 300 s limit (AutoGluon's own)
- bike_sharing seed 1, AutoGluon: 331 s for a 300 s limit (AutoGluon's own)
- bike_sharing seed 3, AutoGluon: 332 s for a 300 s limit (AutoGluon's own)

Note: our runs on titanic, telco, california (the first batch) used the old soft time limit. Tuning
could start a new trial shortly before its deadline, and the winner's final fit and
the test came on top, so these runs took up to 856 s. Their scores are kept as they were.
Since then our limit is firm: training, tuning, the final fit and the test end within
the limit. Our tool runs these datasets again in Phase 12.

Note: our runs on credit_card_fraud, adult, otto, forest_cover, obesity, house_prices, bike_sharing (the second batch) had a firm limit whose clock started
before loading the CSV, so loading, cleaning and the split were inside their limit
and their tool seconds are the whole run. Since then our clock starts after the
split, like AutoGluon's.
