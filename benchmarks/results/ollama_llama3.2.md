# HotpotQA benchmark: `ollama:llama3.2`

50 cases, seed 0, embedder `ollama:nomic-embed-text`.

## Which source? (supported sentences)

| method | top-1 accuracy | starts with a pronoun | other sentences |
|---|---|---|---|
| `embedding` | 0.89 | 0.73 | 0.92 |
| `judge` | 0.99 | 1.00 | 0.98 |
| `loo` | 0.42 | 0.36 | 0.43 |

## Is it supported? (supported vs unsupported sentences)

AUROC: 0.5 = cannot tell them apart, 1.0 = always can. Precision and recall of `unsupported(threshold)`; thresholds marked * were tuned on this data (optimistic).

| method | AUROC | vs fabricated | vs outside | threshold | precision | recall |
|---|---|---|---|---|---|---|
| `embedding` | 0.79 | 0.65 | 0.94 | 0.92* | 0.70 | 0.90 |
| `judge` | 0.98 | 0.97 | 0.99 | 0.50 | 0.86 | 0.98 |
| `loo` | 0.62 | 0.58 | 0.67 | 0.12* | 0.63 | 0.91 |

`loo` warned that the model would not give the attributed answer itself in 26 of 50 cases.
