# data-mining-patterns

Coursework from the pattern-mining courses at UCLouvain (**LINGI2364** and **LINGI2355**):
three projects implementing pattern-mining algorithms in Python.

| Folder | Topic | Code |
|---|---|---|
| `itemset-mining-pattern/` | Frequent itemsets | Apriori and depth-first search miners (`frequent_itemset_miner.py`) |
| `sequence-mining-pattern/` | Frequent sequences | PrefixSpan and supervised, closed variants (information gain, WRAcc) |
| `graph-mining-pattern/` | Frequent subgraphs | Tasks built on the course-provided gSpan library (`gspan_mining/`), run on molecule datasets |

## Why I did it

The goal was to understand the algorithms by implementing them from scratch, as the courses
required, and to learn the computing cost of the different search strategies, in particular
depth-first (vertical) search compared with level-wise search.

## Notes

- `gspan_mining/` and the skeleton of the main scripts were supplied by the course. The tasks
  (`Task1.py` to `Task4.py`, `m_*.py`) are the student work on top of them.
- The small datasets used by the projects are included, because the code expects their format.
- Not maintained. Kept as a record of the coursework.
