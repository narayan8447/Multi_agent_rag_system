
---

# REPORT.md

## Evaluation Summary

* **Namespace:** `ibm_namespace`
* **Ground-truth questions:** 100
* **k values evaluated:** 3, 5, 10, 20

## Aggregate Metrics (Averages over 100 queries)

| Metric    | K=3   | K=5   | K=10  | K=20  |
| --------- | ----- | ----- | ----- | ----- |
| Precision | 0.333 | 0.200 | 0.100 | 0.050 |
| Recall    | 1.000 | 1.000 | 1.000 | 1.000 |
| F1 Score  | 0.500 | 0.333 | 0.182 | 0.095 |

## Per-Query Output

* The evaluation includes detailed per-query retrieval lists and precision/recall/F1 values for each k.
* Full results are stored in:
  `reports/rag_evaluation/evaluation_results.json`

## Notes

* Recall remains at **1.000** for all k values, meaning the correct ground-truth chunk appears in every retrieved set.

---
