# Genetic Algorithms: Representations and Experiments

CSI 4106 Introduction to Artificial Intelligence

> **IMPORTANT:**
>
> **Deadline:** Assignment 4 must be submitted individually by December 9, 2026, at 11 PM. Consult the assignment description and access instructions on Brightspace.
>
> This presentation covers the permutation operators and controlled comparisons used in the assignment.

## Prepare

- Russell and Norvig ([2020](#ref-Russell:2020aa)), pages 115–119.
- Review [Lecture 20](../../lectures/20/index.llms.md), especially representation, fitness, selection, crossover, mutation, and elitism.
- Recall the swap and inversion moves for TSP tours from [Lecture 19](../../lectures/19/index.llms.md).

## Participate

- [slides](slides.llms.md) ([PDF](slides.pdf), [Jupyter Notebook](slides.ipynb))

## Practice

- [Greedy and genetic algorithms for the 0/1 knapsack problem ](../20/knapsack.llms.md) ([PDF](../20/knapsack.pdf), [Jupyter Notebook](../20/knapsack.ipynb)) — Reuse the independently executable companion from Lecture 20.
- [Sequence design with a genetic algorithm and a CNN fitness function ](../../lectures/20/ga_cnn_sequence_design.llms.md) ([PDF](../20/ga_cnn_sequence_design.pdf), [Jupyter Notebook](../20/ga_cnn_sequence_design.ipynb)) — Explore categorical sequences, uniform crossover, and a learned fitness function.
- Trace circular-fill OX1 by hand and explain how it preserves a valid tour.
- Explain the difference between mutation per gene and mutation per offspring.
- Compare population sizes under a fixed fitness-evaluation budget. When studying budget itself, keep the other settings fixed.

## Next lecture

[Lecture 22](../../lectures/22/index.llms.md) introduces adversarial search with minimax and alpha–beta pruning.

## References

Russell, Stuart, and Peter Norvig. 2020. *Artificial Intelligence: A Modern Approach*. 4th ed. Pearson. <http://aima.cs.berkeley.edu/>.
