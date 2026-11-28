# Stage 3D V2 parallel comparison report

Run `v2par_20261128T084705Z` · generated 2026-11-28T09:13:18Z · audit verdict **PARALLEL_AUDIT_PASS**

> Descriptive only. Not valid evidence unless independent parallel audit verdict is `PARALLEL_AUDIT_PASS` with exit code 0.

## Selection summary

| Dataset | Runs | Mean n_selected |
|---|---|---|
| ARCENE | 50 | 933.8 |
| DEXTER | 15 | 456.9 |
| GINA | 15 | 89.9 |
| GISETTE | 15 | 174.8 |
| LEUKEMIA | 30 | 130.5 |
| LYMPHOMA | 30 | 25.0 |
| MADELON | 15 | 54.7 |
| PROSTATE | 30 | 128.7 |
| SRBCT | 30 | 71.3 |

## Classifier accuracy (dataset × arm × classifier)

| Dataset | Arm | Classifier | N | Mean accuracy |
|---|---|---|---|---|
| ARCENE | D2_V2 | cart | 50 | 0.755 |
| ARCENE | D2_V2 | knn | 50 | 0.812 |
| ARCENE | D2_V2 | svm | 50 | 0.857 |
| DEXTER | D2_V2_pilot | cart | 15 | 0.8472 |
| DEXTER | D2_V2_pilot | knn | 15 | 0.72 |
| DEXTER | D2_V2_pilot | svm | 15 | 0.8933 |
| GINA | D2_V2_pilot | cart | 15 | 0.8251 |
| GINA | D2_V2_pilot | knn | 15 | 0.877 |
| GINA | D2_V2_pilot | svm | 15 | 0.4419 |
| GISETTE | D2_V2_pilot | cart | 15 | 0.9291 |
| GISETTE | D2_V2_pilot | knn | 15 | 0.9609 |
| GISETTE | D2_V2_pilot | svm | 15 | 0.8612 |
| LEUKEMIA | C2_V2 | cart | 15 | 0.8752 |
| LEUKEMIA | C2_V2 | knn | 15 | 0.9543 |
| LEUKEMIA | C2_V2 | svm | 15 | 0.9724 |
| LEUKEMIA | C4_V2 | cart | 15 | 0.8851 |
| LEUKEMIA | C4_V2 | knn | 15 | 0.9495 |
| LEUKEMIA | C4_V2 | svm | 15 | 0.9768 |
| LYMPHOMA | C2_V2 | cart | 15 | 0.8923 |
| LYMPHOMA | C2_V2 | knn | 15 | 0.9479 |
| LYMPHOMA | C2_V2 | svm | 15 | 0.947 |
| LYMPHOMA | C4_V2 | cart | 15 | 0.9449 |
| LYMPHOMA | C4_V2 | knn | 15 | 0.9778 |
| LYMPHOMA | C4_V2 | svm | 15 | 0.9726 |
| MADELON | D2_V2_pilot | cart | 15 | 0.7624 |
| MADELON | D2_V2_pilot | knn | 15 | 0.7785 |
| MADELON | D2_V2_pilot | svm | 15 | 0.5055 |
| PROSTATE | C2_V2 | cart | 15 | 0.8427 |
| PROSTATE | C2_V2 | knn | 15 | 0.9114 |
| PROSTATE | C2_V2 | svm | 15 | 0.8983 |
| PROSTATE | C4_V2 | cart | 15 | 0.8424 |
| PROSTATE | C4_V2 | knn | 15 | 0.8986 |
| PROSTATE | C4_V2 | svm | 15 | 0.8852 |
| SRBCT | C2_V2 | cart | 15 | 0.8359 |
| SRBCT | C2_V2 | knn | 15 | 0.9889 |
| SRBCT | C2_V2 | svm | 15 | 0.9893 |
| SRBCT | C4_V2 | cart | 15 | 0.8299 |
| SRBCT | C4_V2 | knn | 15 | 0.9786 |
| SRBCT | C4_V2 | svm | 15 | 0.9949 |

## Status

**PARALLEL_PERFORMANCE_NOT_MEASURED** unless benchmark artifacts exist and were audited.
**V2_SCIENTIFIC_RESULTS_UNCHANGED** until manual runs and audits complete.
**GPU_NOT_ENABLED** unless a separately validated user-run path exists.
**V2_PERFORMANCE_MEASURED** only with complete audited evidence.

FINAL_VERDICT: PARALLEL_AUDIT_PASS
