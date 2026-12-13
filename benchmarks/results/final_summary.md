# Phase 12 final benchmark

Variants of our tool: C, B, A (A = up to 3 LLM rounds, B = 1, C = none), all with the same rows, folds, seed and time limit. AutoGluon (AG) on the same inputs. Test scores in normal units (lower is better for log loss, RMSE and RMSLE). Mean +/- spread over the seeds.

normalized = (ours - dummy) / (AutoGluon - dummy): 0 = dummy, 1 = equal to AutoGluon.

## Per dataset

| dataset | metric | dummy | AutoGluon | C (test) | C normalized | C ok/failed | B (test) | B normalized | B ok/failed | A (test) | A normalized | A ok/failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| telco | ROC AUC | 0.5000 | 0.8441 +/- 0.0077 | 0.8473 +/- 0.0086 | 1.0094 +/- 0.0036 | 3/0 | 0.8473 +/- 0.0086 | 1.0094 +/- 0.0036 | 3/0 | 0.8473 +/- 0.0086 | 1.0094 +/- 0.0036 | 3/0 |
| credit_card_fraud | average precision | 0.0017 | 0.8114 +/- 0.0087 | 0.8025 +/- 0.0029 | 0.9891 +/- 0.0079 | 3/0 | 0.8037 +/- 0.0035 | 0.9906 +/- 0.0095 | 3/0 | 0.8025 +/- 0.0029 | 0.9891 +/- 0.0079 | 3/0 |
| obesity | accuracy | 0.1948 | 0.9108 +/- 0.0020 | 0.9098 +/- 0.0021 | 0.9987 +/- 0.0007 | 3/0 | 0.9102 +/- 0.0019 | 0.9992 +/- 0.0002 | 3/0 | 0.9114 +/- 0.0022 | 1.0008 +/- 0.0035 | 3/0 |
| house_prices | RMSLE | 0.4071 +/- 0.0269 | 0.1226 +/- 0.0063 | 0.1215 +/- 0.0016 | 1.0027 +/- 0.0207 | 3/0 | 0.1195 +/- 0.0033 | 1.0108 +/- 0.0105 | 3/0 | 0.1183 +/- 0.0048 | 1.0151 +/- 0.0068 | 3/0 |
| california | RMSE | 1.1523 +/- 0.0062 | 0.4323 +/- 0.0072 | 0.4322 +/- 0.0079 | 1.0001 +/- 0.0011 | 3/0 | 0.4330 +/- 0.0082 | 0.9991 +/- 0.0023 | 3/0 | 0.4330 +/- 0.0082 | 0.9991 +/- 0.0023 | 3/0 |
| airline_satisfaction | ROC AUC | 0.5000 | 0.9563 +/- 0.0006 | 0.9564 +/- 0.0007 | 1.0003 +/- 0.0004 | 3/0 | 0.9564 +/- 0.0007 | 1.0003 +/- 0.0004 | 3/0 | 0.9564 +/- 0.0007 | 1.0002 +/- 0.0004 | 3/0 |
| student_scores | RMSE | 18.9111 +/- 0.0180 | 8.7825 +/- 0.0363 | 8.7845 +/- 0.0349 | 0.9998 +/- 0.0001 | 3/0 | 8.7845 +/- 0.0349 | 0.9998 +/- 0.0001 | 3/0 | 8.7884 +/- 0.0378 | 0.9994 +/- 0.0005 | 3/0 |
| otto | log loss | 1.9505 | - | - | - | 0/0 | - | - | 0/0 | - | - | 0/0 |

## Differences between variants (normalized, same seeds)

| dataset | A - B | B - C | A - C |
|---|---|---|---|
| telco | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 |
| credit_card_fraud | -0.0014 +/- 0.0020 | 0.0014 +/- 0.0020 | 0.0000 +/- 0.0000 |
| obesity | 0.0016 +/- 0.0035 | 0.0006 +/- 0.0008 | 0.0021 +/- 0.0030 |
| house_prices | 0.0044 +/- 0.0062 | 0.0081 +/- 0.0114 | 0.0124 +/- 0.0176 |
| california | 0.0000 +/- 0.0000 | -0.0010 +/- 0.0015 | -0.0010 +/- 0.0015 |
| airline_satisfaction | -0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | -0.0000 +/- 0.0001 |
| student_scores | -0.0004 +/- 0.0005 | 0.0000 +/- 0.0000 | -0.0004 +/- 0.0005 |

## Against AutoGluon, per run

| variant | wins | ties | losses | runs compared |
|---|---|---|---|---|
| C | 3 | 16 | 2 | 21 |
| B | 3 | 17 | 1 | 21 |
| A | 4 | 16 | 1 | 21 |

Average normalized score over all runs:
- C: 1.0000 +/- 0.0102
- B: 1.0013 +/- 0.0085
- A: 1.0019 +/- 0.0089

## Time and LLM use

| variant | runs | LLM calls per run | tokens per run | LLM seconds per run | minutes per run | LLM rounds tried per run | runs where an LLM round won | tuning trials per run |
|---|---|---|---|---|---|---|---|---|
| C | 21 | 0.00 | 0 | 0.0 | 7.8 | 0.00 | 0 | 72 |
| B | 21 | 0.86 | 2919 | 2.9 | 8.1 | 0.62 | 1 | 65 |
| A | 21 | 0.95 | 3280 | 3.4 | 7.9 | 0.76 | 1 | 68 |

Why the agent loop stopped (runs):
- B: not_better 12, review_stop 5, time 3, max_rounds 1
- A: not_better 14, time 4, review_stop 3

## AutoGluon with more time

| dataset | seed | dummy | ours, Phase 5 | ours C | ours A | AutoGluon, Phase 5 limit | AutoGluon 30 min |
|---|---|---|---|---|---|---|---|
| telco | 1 | 0.5000 | 0.8393 | 0.8390 | 0.8390 | 0.8376 (AutoGluon 10 min) | 0.8394 |
| credit_card_fraud | 1 | 0.0017 | 0.7113 | 0.7988 | 0.7988 | 0.8057 (AutoGluon 10 min) | 0.8142 |
| otto | 1 | 1.9505 | 0.5088 | - | - | 0.4775 (AutoGluon 10 min) | 0.4348 |

## Same inputs check

Every variant and AutoGluon used C's rows and columns.

## Failed runs

None.
