# Adversarial Search

CSI 4106 Introduction to Artificial Intelligence

> **IMPORTANT:**
>
> For detailed information regarding the **evaluation of CSI 4106**, please refer to the [course evaluation](../../course-eval) webpage. The evaluation period for the Fall term is scheduled from **November 23 to December 4, 2026**.
>
> **Deadline:** Assignment 4 must be submitted individually by December 9, 2026, at 11 PM. Consult the assignment description and access instructions on Brightspace.

## Prepare

- Russell and Norvig ([2020](#ref-Russell:2020aa)), pages 146-156

## Participate

- [slides](slides.llms.md) ([PDF](slides.pdf), [Jupyter Notebook](slides.ipynb))

The framework definitions remain available for study. The [worked game](slides.llms.md#/framework-example) shows how the game rules, solvers, and runner fit together.

## Practice

- [Chess: Random Play and Alpha–Beta Search ](../../lectures/22/chess-tournament.llms.md) — Optional self-study companion: random versus alpha–beta play, controlled move-ordering comparisons, search depth, an optional time-budget experiment, and the limits of weighted material evaluation.
- Predict the outcomes of minimax against a random player in both roles, and of two optimal players. Distinguish a guarantee from an empirical win rate.
- In the alpha–beta example, explain which ancestor’s alternative makes each pruned branch irrelevant.
- Compare recursive calls from the same board, player to move, and move order. Explain why a head-to-head game does not isolate pruning efficiency.
- Use the appendix for caching, symmetry, videos, and implementation details.

## Next lecture

[Lecture 23](../../lectures/23/index.llms.md) introduces Monte Carlo Tree Search.

## References

Russell, Stuart, and Peter Norvig. 2020. *Artificial Intelligence: A Modern Approach*. 4th ed. Pearson. <http://aima.cs.berkeley.edu/>.
