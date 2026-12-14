# Error analysis

## Accuracy by annotator agreement

Test split. Agreement = share of annotators who chose the majority label, so 0.6 - 0.79 means the annotators split 2-1 on a three-annotator item.

| run | < 0.6 (n=12) | 0.6 - 0.79 (n=1015) | 0.8 - 0.99 (n=59) | unanimous (n=2598) |
| --- | --- | --- | --- | --- |
| `majority` | 0.750 | 0.663 | 0.847 | 0.817 |
| `tfidf_logreg` | 0.500 | 0.744 | 0.949 | 0.959 |
| `tfidf_logreg_balanced` | 0.250 | 0.726 | 0.932 | 0.937 |
| `tfidf_svm_balanced` | 0.417 | 0.761 | 0.966 | 0.957 |
| `bert_tiny` | 0.583 | 0.744 | 0.932 | 0.961 |
| `bert_tiny_balanced` | 0.000 | 0.619 | 0.780 | 0.892 |
| `bert_tiny_balanced_lr3e4` | 0.333 | 0.700 | 0.864 | 0.923 |

Share of the test split that is not unanimous: 29.5%.

## Where `tfidf_svm_balanced` spends its errors

| true -> predicted | count | share of test |
| --- | --- | --- |
| hate -> offensive | 105 | 2.9% |
| offensive -> neither | 102 | 2.8% |
| offensive -> hate | 71 | 1.9% |
| neither -> offensive | 57 | 1.5% |
| hate -> neither | 20 | 0.5% |

Full matrix:

```
[[  87  105   20]
 [  71 2681  102]
 [   8   57  553]]
```
