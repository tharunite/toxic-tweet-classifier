# Run comparison

Test split, n = 3684. Intervals are 95% bootstrap percentile intervals (1000 resamples of the test set).

| run | family | accuracy | macro-F1 | weighted-F1 | hate P | hate R | hate F1 | offensive R | neither R | cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `majority` | classical baseline | 0.7747 [0.7614, 0.7885] | 0.2910 [0.2882, 0.2939] | 0.6764 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.3s fit |
| `tfidf_logreg` | classical baseline | 0.8979 [0.8887, 0.9083] | 0.6973 [0.6711, 0.7246] | 0.8857 | 0.652 | 0.212 | 0.320 | 0.966 | 0.820 | 1.0s fit |
| `tfidf_logreg_balanced` | classical baseline | 0.8765 [0.8654, 0.8879] | 0.7448 [0.7230, 0.7661] | 0.8831 | 0.411 | 0.566 | 0.476 | 0.887 | 0.934 | 0.7s fit |
| `tfidf_svm_balanced` | classical baseline | 0.9015 [0.8920, 0.9115] | 0.7523 [0.7276, 0.7777] | 0.8991 | 0.524 | 0.410 | 0.460 | 0.939 | 0.895 | 0.6s fit |
| `bert_tiny` | fine-tuned transformer | 0.8993 [0.8895, 0.9091] | 0.6300 [0.6123, 0.6503] | 0.8796 | 0.314 | 0.052 | 0.089 | 0.960 | 0.908 | 4 epochs, ~35s/epoch |
| `bert_tiny_balanced` | fine-tuned transformer | 0.8122 [0.7983, 0.8249] | 0.6851 [0.6668, 0.7025] | 0.8428 | 0.218 | 0.632 | 0.324 | 0.804 | 0.913 | 4 epochs, ~34s/epoch |
| `bert_tiny_balanced_lr3e4` | fine-tuned transformer | 0.8588 [0.8477, 0.8705] | 0.7253 [0.7054, 0.7445] | 0.8747 | 0.294 | 0.604 | 0.395 | 0.870 | 0.893 | 5 epochs, ~33s/epoch |

Best macro-F1: `tfidf_svm_balanced` (0.7523).

## Paired comparison against the best run

Same test rows, resampled together, so the interval is on the *difference* and is much tighter than comparing two separate intervals.

| run | Δ macro-F1 (run - best) | 95% CI | P(run not better) |
| --- | --- | --- | --- |
| `majority` | -0.4613 | [-0.4870, -0.4362] | 1.000 |
| `tfidf_logreg` | -0.0550 | [-0.0771, -0.0339] | 1.000 |
| `tfidf_logreg_balanced` | -0.0075 | [-0.0244, +0.0093] | 0.805 |
| `bert_tiny` | -0.1223 | [-0.1478, -0.0953] | 1.000 |
| `bert_tiny_balanced` | -0.0672 | [-0.0899, -0.0459] | 1.000 |
| `bert_tiny_balanced_lr3e4` | -0.0270 | [-0.0507, -0.0033] | 0.989 |
