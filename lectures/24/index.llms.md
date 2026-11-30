# Monte Carlo Tree Search: Implementation and Experiments

CSI 4106 Introduction to Artificial Intelligence

> **IMPORTANT:**
>
> **Deadline:** Assignment 4 must be submitted individually by December 9, 2026, at 11 PM. Consult the posted assignment description and access instructions on Brightspace.

## Prepare

- Review [Lecture 23](../../lectures/23/index.llms.md): the four MCTS stages, reward perspectives, UCT, and final move selection.
- Review the [Lecture 22 game framework](../22/slides.llms.md#/framework-example).
- Russell and Norvig ([2020](#ref-Russell:2020aa)), pages 161-164.

## Participate

- [slides](slides.llms.md) ([PDF](slides.pdf), [Jupyter Notebook](slides.ipynb))

## Practice

- Connect selection, expansion, rollout, and backup to the four methods in the supplied implementation.
- Update visit counts and accumulated returns along a stored path after an X win, an O win, or a draw.
- Predict how simulation budget and the exploration constant change the root’s visit allocation.
- Compare MCTS against Random and Minimax in both roles. Separate stochastic observations from minimax guarantees.
- Compare fresh search with retained search statistics using the supplied examples.
- Explain which information persistent search can reuse across moves and games, and distinguish new computation from accumulated statistics.
- Explore the search-tree diagrams, exploration settings, simulation budgets, and match comparisons in the Implementation section. Use the appendix for further reading.

## Assignment 4

The posted assignment concerns simulated annealing and genetic algorithms for the travelling salesman problem. These MCTS experiments reinforce controlled comparisons, seeds, and computational budgets; they introduce no additional assignment requirements.

## Course closing

Consult the course website and Brightspace for final-examination information.

## References

Russell, Stuart, and Peter Norvig. 2020. *Artificial Intelligence: A Modern Approach*. 4th ed. Pearson. <http://aima.cs.berkeley.edu/>.
