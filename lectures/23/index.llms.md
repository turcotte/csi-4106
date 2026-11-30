# Monte Carlo Tree Search: Sampling and Guided Exploration

CSI 4106 Introduction to Artificial Intelligence

> **IMPORTANT:**
>
> For detailed information regarding the **evaluation of CSI 4106**, please refer to the [course evaluation](../../course-eval) webpage. The evaluation period for the Fall term is scheduled from **November 23 to December 4, 2026**.
>
> **Deadline:** Assignment 4 must be submitted individually by December 9, 2026, at 11 PM. Consult the posted assignment description and access instructions on Brightspace.

## Prepare

- Russell and Norvig ([2020](#ref-Russell:2020aa)), pages 161-164

## Participate

- [slides](slides.llms.md) ([PDF](slides.pdf), [Jupyter Notebook](slides.ipynb))

## Practice

- Distinguish the tree policy, the rollout policy, and a position’s value.
- Predict which child receives the next simulation, then update the visit counts and accumulated returns along the visited path.
- Explain how increasing a child’s visit count differs from increasing its parent’s visit count in the UCT exploration term.
- Distinguish selecting a child during search from choosing the move to play after the budget expires.
- Explain why a current average return is an estimate rather than a minimax guarantee.
- Discuss how rollout noise and a fixed simulation budget can favour different exploration constants.
- Use the appendix for the detailed reward-scale discussion, the simulated-annealing analogy and temperature-calibration example, and numerical-integration examples.

## Next lecture

[Lecture 24](../../lectures/24/index.llms.md) connects the four stages to an implementation, controlled experiments, and persistent search statistics.

## References

Russell, Stuart, and Peter Norvig. 2020. *Artificial Intelligence: A Modern Approach*. 4th ed. Pearson. <http://aima.cs.berkeley.edu/>.
