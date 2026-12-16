# End-to-End Agent Evaluation

| Metric | Value |
|---|---|
| n_runs | 37 |
| n_random | 30 |
| classes_covered_random | 10 |
| classification_accuracy_random | 0.9 |
| classification_accuracy_random_plus_hard | 0.7714 |
| retrieval_relevance_true_label_random | 0.9 |
| retrieval_relevance_true_label_all | 0.7714 |
| report_completeness_random | 1.0 |
| transitions_correct | 37/37 |
| low_conf_flagged_among_wrong | 4/8 |
| low_conf_flagged_among_correct | 0/27 |
| time_first_run_s | 3.87 |
| time_mean_s_excl_first | 0.032 |
| time_median_s_excl_first | 0.03 |

## Evidence tests

| Run | Threshold | Attempts | Evidence | Relevant docs |
|---|---|---|---|---|
| evidence_test_12804_Elephant_ev0.68 | 0.68 | 2 | sufficient | 3 |
| evidence_test_12804_Elephant_ev0.8 | 0.8 | 2 | insufficient | 0 |

## Misclassifications

| Run | True | Predicted | Confidence | Flagged uncertain |
|---|---|---|---|---|
| random_test_2006_Cat | Cat | Dog | 0.675 | True |
| random_test_13306_Elephant | Elephant | Horse | 0.895 | False |
| random_test_14109_Horse | Horse | Dog | 0.704 | False |
| hard_test_4051_Chicken | Chicken | Horse | 0.255 | True |
| hard_test_2795_Cat | Cat | Chicken | 0.281 | True |
| hard_test_21343_Spider | Spider | Cow | 0.311 | True |
| hard_test_1435_Butterfly | Butterfly | Spider | 0.990 | False |
| hard_test_2695_Cat | Cat | Dog | 0.990 | False |
