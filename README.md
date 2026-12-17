# data-mining-patterns

Coursework from the pattern-mining courses at UCLouvain (**LINGI2364** and **LINGI2355**):
three projects implementing pattern-mining algorithms in Python.

| Folder | Topic | Code |
|---|---|---|
| `itemset-mining-pattern/` | Frequent itemsets | Apriori and depth-first search miners (`frequent_itemset_miner.py`) |
| `sequence-mining-pattern/` | Frequent sequences | PrefixSpan and supervised, closed variants (information gain, WRAcc) |
| `graph-mining-pattern/` | Frequent subgraphs | Tasks built on the course-provided gSpan library (`gspan_mining/`), run on molecule datasets |

## Notes

- `gspan_mining/` and the skeleton of the main scripts were supplied by the course. The tasks
  (`Task1.py` to `Task4.py`, `m_*.py`) are the student work on top of them.
- The small datasets used by the projects are included, because the code expects their format.
- Not maintained. Kept as a record of the coursework.
