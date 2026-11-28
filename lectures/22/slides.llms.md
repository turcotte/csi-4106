# Adversarial Search

CSI 4106 Introduction to Artificial Intelligence

Author

Marcel Turcotte

Published

Version: Nov 27, 2026 15:50

# Preamble

## Message of the Day

[![](https://media.nature.com/lw767/magazine-assets/d41586-026-03812-7/d41586-026-03812-7_54015258.jpg)](https://media.nature.com/lw767/magazine-assets/d41586-026-03812-7/d41586-026-03812-7_54015258.jpg)

[Mathematicians astounded by AI and human-written proofs of iconic Riemann hypothesis](https://www.nature.com/articles/d41586-026-03812-7), Nature News, 2026-11-20.

## Adversarial Search

This lecture examines **competitive environments** where multiple agents have conflicting objectives, resulting in **adversarial search problems**.

## Learning objectives

- **Identify** the assumptions and utility convention of a two-player game.
- **Predict** minimax choices and explain their worst-case guarantee.
- **Trace** alpha–beta bounds and justify when a branch can be skipped.
- **Compare** search effort on the same position, with the same move ordering.
- **Explain** why larger games require limited search and state evaluation.

## Search

[![](../../assets/images/search-00.png)](../../assets/images/search-00.png)

Our examination of search algorithms has progressed through several stages, beginning with uninformed search techniques, advancing to informed search methods, and subsequently exploring metaheuristic approaches. We now turn our attention to the study of adversarial search algorithms.

Monte Carlo Tree Search (MCTS), while not intrinsically designed as an adversarial search algorithm, constructs a partial search tree by iteratively simulating actions from a given state. Nevertheless, when applied to two-player or multi-player games, MCTS can effectively address adversarial search problems.

# Core Game Framework

## Motivation

Tic-tac-toe lets us compare **random play**, **minimax**, and **alpha–beta pruning** in a game we can solve completely. The next lecture uses the same interface for Monte Carlo Tree Search (MCTS).

- **`Game`:** the rules, legal moves, transitions, and outcome.
- **`Solver`:** the choice of a move.
- **`GameRunner`:** alternating turns and recording the outcome.

The framework definitions remain available below for study. The [worked example](#framework-example) shows how these components fit together.

The worked example connects these three responsibilities in a complete game. The definitions and method excerpts provide the implementation reference for independent study and notebook execution.

The game interface is intended for deterministic, alternating-turn, two-player games. This lecture considers zero-sum games with perfect information: both players observe the full position. X receives utility +1 for an X win, −1 for an O win, and 0 for a draw; O has the opposite utility.

A complete game state must determine the legal moves, transitions, and outcome, including whose turn it is. Here the board is passed together with an explicit `player` argument. Other games may require additional information, such as repetition history or special-move rights.

Connect Four, Gomoku, Othello, Nim, Hex, chess, shogi, and Go motivate this interface. Their own state representations and legal-move rules must be implemented separately. Tic-tac-toe keeps the complete search small enough to inspect.

## `Game`

Code

``` python
class Game:

    """
    Abstract interface for a deterministic, 2-player, zero-sum,
    turn-taking game.

    Conventions (used by Tic-Tac-Toe and the solvers below):
    - Players are identified by strings "X" and "O".
    - evaluate(state) returns:
        > 0  if the position is good for "X"
        < 0  if the position is good for "O"
        == 0 for a draw or non-terminal equal position
    """

    def initial_state(self):

        """Return an object representing the starting position of the game."""

        raise NotImplementedError

    def get_valid_moves(self, state):

        """
        Given a state, return an iterable of legal moves.
        The type of 'move' is game-dependent (e.g., (row, col) for Tic-Tac-Toe).
        """

        raise NotImplementedError

    def make_move(self, state, move, player):

        """
        Return the successor state obtained by applying 'move' for 'player'
        to 'state'. The original state should not be modified in-place.
        """

        raise NotImplementedError

    def get_opponent(self, player):

        """Return the opponent of 'player'."""

        raise NotImplementedError

    def is_terminal(self, state):

        """
        Return True if 'state' is a terminal position (win, loss, or draw),
        False otherwise.
        """

        raise NotImplementedError

    def evaluate(self, state):

        """
        Return a scalar evaluation of 'state':
            +1 for X win, -1 for O win, 0 otherwise (for Tic-Tac-Toe).
        For other games this may be generalized, but here we keep it simple.
        """

        raise NotImplementedError

    def display(self, state):

        """Print a human-readable representation of 'state' (for debugging)."""

        raise NotImplementedError
```

## `Game`

``` python
class Game:

    def initial_state(self):
        raise NotImplementedError

    def get_valid_moves(self, state):
        raise NotImplementedError

    def make_move(self, state, move, player):
        raise NotImplementedError

    def get_opponent(self, player):
        raise NotImplementedError

    def is_terminal(self, state):
        raise NotImplementedError

    def evaluate(self, state):
        raise NotImplementedError

    def display(self, state):
        raise NotImplementedError
```

## Required Libraries

``` python
import math
import random
import numpy as np
import matplotlib.pyplot as plt
```

## `TicTacToe`

Code

``` python
class TicTacToe(Game):

    """
    Classic 3x3 Tic-Tac-Toe implementation using a NumPy array of strings.
    Empty squares are represented by " ".
    Player "X" is assumed to be the maximizing player.
    """

    def __init__(self):
        self.size = 3

    def initial_state(self):

        """Return an empty 3x3 board."""

        return np.full((self.size, self.size), " ")

    def get_valid_moves(self, state):

        """All (i, j) pairs where the board cell is empty."""

        return [
            (i, j)
            for i in range(self.size)
            for j in range(self.size)
            if state[i, j] == " "
        ]

    def make_move(self, state, move, player):

        """
        Return a new board with 'player' placed at 'move' (row, col).
        The original state is not modified.
        """

        new_state = state.copy()
        new_state[move] = player
        return new_state

    def get_opponent(self, player):

        """Swap player labels between 'X' and 'O'."""

        return "O" if player == "X" else "X"

    def is_terminal(self, state):

        """
        A state is terminal if:
        - Either player has a 3-in-a-row (evaluate != 0), or
        - There are no empty squares left (draw).
        """

        if self.evaluate(state) != 0:
            return True
        return " " not in state

    def evaluate(self, state):

        """
        Return +1 if X has three in a row, -1 if O has three in a row,
        and 0 otherwise (including non-terminal states and draws).

        This is a "game-theoretic" evaluation at terminal states; for
        non-terminal positions we simply return 0.
        """

        lines = []

        # Rows and columns
        for i in range(self.size):
            lines.append(state[i, :])   # row i
            lines.append(state[:, i])   # column i

        # Main diagonals
        lines.append(np.diag(state))
        lines.append(np.diag(np.fliplr(state)))

        # Check each line for a win
        for line in lines:
            if np.all(line == "X"):
                return 1
            if np.all(line == "O"):
                return -1
        return 0

    def display(self, state):

        """
        Visualize a Tic-Tac-Toe board using matplotlib.

        Parameters
        ----------
        state : np.ndarray of shape (size, size)
            Board containing ' ', 'X', or 'O'.
        """

        size = self.size

        fig, ax = plt.subplots()
        ax.set_aspect('equal')
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)

        # Draw grid lines
        for i in range(1, size):
            ax.axhline(i, color='black')
            ax.axvline(i, color='black')

        # Hide axes completely
        ax.axis('off')

        # Draw X and O symbols
        for i in range(size):
            for j in range(size):
                cx = j + 0.5
                cy = size - i - 0.5     # invert y-axis for correct row orientation

                symbol = state[i, j]

                if symbol == "X":
                    ax.plot(cx, cy, marker='x',
                            markersize=40 * (3/size),
                            color='blue',
                            markeredgewidth=3)
                elif symbol == "O":
                    circle = plt.Circle((cx, cy),
                                        radius=0.30 * (3/size),
                                        fill=False,
                                        color='red',
                                        linewidth=3)
                    ax.add_patch(circle)

        plt.show()
```

## `TicTacToe`

``` python
class TicTacToe(Game):

    """
    Classic 3x3 Tic-Tac-Toe implementation using a NumPy array of strings.
    Empty squares are represented by " ".
    Player "X" is assumed to be the maximizing player.
    """

    def __init__(self):
        self.size = 3
```

`TicTacToe` is_a `Game`

## `initial_state`

``` python
    def initial_state(self):

        """Return an empty 3x3 board."""

        return np.full((self.size, self.size), " ")
```

## `get_valid_moves`

``` python
    def get_valid_moves(self, state):

        """All (i, j) pairs where the board cell is empty."""

        return [
            (i, j)
            for i in range(self.size)
            for j in range(self.size)
            if state[i, j] == " "
        ]
```

## `make_move`

``` python
    def make_move(self, state, move, player):

        """
        Return a new board with 'player' placed at 'move' (row, col).
        The original state is not modified.
        """

        new_state = state.copy()
        new_state[move] = player

        return new_state
```

## `get_opponent`

``` python
    def get_opponent(self, player):

        """Swap player labels between 'X' and 'O'."""

        return "O" if player == "X" else "X"
```

## `evaluate`

``` python

    def evaluate(self, state):

        lines = []

        # Rows and columns
        for i in range(self.size):
            lines.append(state[i, :])   # row i
            lines.append(state[:, i])   # column i

        # Main diagonals
        lines.append(np.diag(state))
        lines.append(np.diag(np.fliplr(state)))

        # Check each line for a win
        for line in lines:
            if np.all(line == "X"):
                return 1
            if np.all(line == "O"):
                return -1
        return 0
```

## `is_terminal`

``` python
    def is_terminal(self, state):

        """
        A state is terminal if:
        - Either player has a 3-in-a-row (evaluate != 0), or
        - There are no empty squares left (draw).
        """

        if self.evaluate(state) != 0:
            return True
        return " " not in state
```

## `display`

``` python
    def display(self, state):

        """
        Visualize a Tic-Tac-Toe board using matplotlib.

        Parameters
        ----------
        state : np.ndarray of shape (size, size)
            Board containing ' ', 'X', or 'O'.
        """

        size = self.size

        fig, ax = plt.subplots()
        ax.set_aspect('equal')
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)

        # Draw grid lines
        for i in range(1, size):
            ax.axhline(i, color='black')
            ax.axvline(i, color='black')

        # Hide axes completely
        ax.axis('off')

        # Draw X and O symbols
        for i in range(size):
            for j in range(size):
                cx = j + 0.5
                cy = size - i - 0.5     # invert y-axis for correct row orientation

                symbol = state[i, j]

                if symbol == "X":
                    ax.plot(cx, cy, marker='x',
                            markersize=40 * (3/size),
                            color='blue',
                            markeredgewidth=3)
                elif symbol == "O":
                    circle = plt.Circle((cx, cy),
                                        radius=0.30 * (3/size),
                                        fill=False,
                                        color='red',
                                        linewidth=3)
                    ax.add_patch(circle)

        plt.show()
```

## `Solver`

Code

``` python
class Solver:

    """
    Base class for all solvers (Random, Minimax, AlphaBeta, MCTS, etc.).

    Solvers must implement:
        - select_move(game, state, player)

    Solvers may optionally implement:
        - reset()           : called at the start of each game
        - opponent_played() : used by persistent solvers (e.g., MCTS)

    Notes
    -----
    - Solvers may retain analysis across moves within one game.
    - GameRunner calls reset() before every match.
    - A reset clears game-local state. Reusable exact analysis and random
      generator state may remain when this is intentional and valid.
    """

    def select_move(self, game, state, player):

        """
        Must be implemented by subclasses.
        Returns a legal move for the given player.
        """

        raise NotImplementedError

    def get_name(self):

        """
        Return the solver's name for reporting, logging, or tournament results.

        The default returns the class name, but solvers may override
        to include parameters (e.g., "MCTS(num_simulations=500)"").
        """
        
        return self.__class__.__name__

    def opponent_played(self, move):
        """
        Optional. Called after the opponent moves.
        Useful for stateful solvers like MCTS.
        Stateless solvers can ignore it.
        """
        pass

    def reset(self):

        """
        Called by GameRunner at the beginning of each game.
        Override to clear game-local state, such as search counters or a
        game-specific tree. Preserve reusable analysis or the random stream
        only when the solver deliberately supports that reuse.
        """

        pass
```

## `Solver`

``` python
class Solver:

    def select_move(self, game, state, player):
        raise NotImplementedError

    def opponent_played(self, move):
        pass

    def reset(self):
        pass

    def get_name(self):
        return self.__class__.__name__
```

## `RandomSolver`

Code

``` python
class RandomSolver(Solver):

    """
    A simple baseline solver:
    - At each move, chooses uniformly at random among all legal moves.
    - Learns no strategy; its seeded random stream continues across games.
    """

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def select_move(self, game, state, player):

        """Return a random legal move for the current player."""

        moves = game.get_valid_moves(state)

        return self.rng.choice(moves)

    def opponent_played(self, move):

        """Random solver has no internal state to update."""

        pass
```

``` python
class RandomSolver(Solver):

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def select_move(self, game, state, player):
        moves = game.get_valid_moves(state)
        return self.rng.choice(moves)
```

Executes **randomized** gameplay with **reproducible** outcomes.

**General** and **applicable** to a broad class of games beyond tic-tac-toe.

## `GameRunner`

Code

``` python
class GameRunner:

    """
    Utility to run a single game between two solvers on a given Game.

    This class is deliberately simple: it alternates moves between "X" and "O"
    until a terminal state is reached.
    """

    def __init__(self, game, verbose=False):
        self.game = game
        self.verbose = verbose
        self.final_state = None

    def play_game(self, solver_X, solver_O):

        """
        Play one full game:
        - solver_X controls player "X"
        - solver_O controls player "O"

        Returns
        -------
        result : int
            +1 if X wins, -1 if O wins, 0 for a draw.
        """

        solver_X.reset()
        solver_O.reset()
        state = self.game.initial_state()
        player = "X"
        solvers = {"X": solver_X, "O": solver_O}

        # Play until terminal position
        while not self.game.is_terminal(state):
            # Current player selects a move
            move = solvers[player].select_move(self.game, state, player)

            # Apply the move
            state = self.game.make_move(state, move, player)

            if self.verbose:
                self.game.display(state)

            # Notify the opponent (for persistent solvers like MCTS)
            opp = self.game.get_opponent(player)
            solvers[opp].opponent_played(move)

            # Switch active player
            player = opp

        if self.verbose:
            print(self.game.evaluate(state), "\n")

        # make_move returns new states, so retaining this final state is safe.
        self.final_state = state
        # Final evaluation from X's perspective
        return self.game.evaluate(state)
```

## `GameRunner`

``` python
class GameRunner:

    def __init__(self, game):
        self.game = game

    def play_game(self, solver_X, solver_O):
        
        solver_X.reset()
        solver_O.reset()
        state = self.game.initial_state()
        player = "X"
        solvers = {"X": solver_X, "O": solver_O}

        while not self.game.is_terminal(state):
            move = solvers[player].select_move(self.game, state, player)
            state = self.game.make_move(state, move, player)
            opp = self.game.get_opponent(player)
            solvers[opp].opponent_played(move)
            player = opp

        self.final_state = state
        return self.game.evaluate(state)
```

## Example

``` python
game = TicTacToe()
runner = GameRunner(game)

a = RandomSolver(123)
b = RandomSolver(456)

game.display(game.initial_state())
outcome = runner.play_game(a, b)
game.display(runner.final_state)
print("Outcome from X's perspective:", outcome)
```

[![](slides_files/figure-html/cell-8-output-1.png)](slides_files/figure-html/cell-8-output-1.png)

[![](slides_files/figure-html/cell-8-output-2.png)](slides_files/figure-html/cell-8-output-2.png)

    Outcome from X's perspective: -1

The first board is the initial position; the second is the terminal position reached by a complete game. The runner alternates calls to the two solvers, applies each legal move through the game interface, and stops on a win or draw. The seeds make this demonstration reproducible; they do not make the solvers strategic. Set `verbose=True` when constructing the runner to inspect every intermediate board independently.

## `evaluate_solvers`

Code

``` python
def evaluate_solvers(game, solver_X, solver_O, num_games, verbose=False):

    """
    Evaluate two solvers head-to-head on a given game.

    Parameters
    ----------
    game      : Game
        An instance of a Game (e.g., TicTacToe).
    solver_X  : Solver
        Solver controlling player "X" (the maximizing player).
    solver_O  : Solver
        Solver controlling player "O" (the minimizing player).
    num_games : int
        Number of games to play with these fixed roles.

    Notes
    -----
    - The same solver instances are reused across games, and GameRunner
      calls their reset() hooks at the start of each match. Each solver
      decides which game-local state to clear and which valid analysis to reuse.
    - RandomSolver retains its random stream, so repeated matches do not
      restart the same seeded game.
    - Outcomes are interpreted from X's perspective:
        +1 -> X wins
        -1 -> O wins
         0 -> draw
    """

    runner = GameRunner(game)

    # Aggregate statistics over all games
    results = {
        "X_wins": 0,
        "O_wins": 0,
        "draws": 0,
    }

    for i in range(num_games):
        # Play one game with solver_X as "X" and solver_O as "O"
        outcome = runner.play_game(solver_X, solver_O)

        # Update counters based on outcome (+1, -1, or 0)
        if outcome == 1:
            results["X_wins"] += 1
            if verbose:
                print(f"Game {i + 1}: X wins") 
        elif outcome == -1:
            results["O_wins"] += 1
            if verbose:
                print(f"Game {i + 1}: O wins") 
        else:
            results["draws"] += 1
            if verbose:
                print(f"Game {i + 1}: Draw")

    # Print final summary
    if verbose:
        print(f"\nAfter {num_games} games:")
        print(f"  X ({solver_X.get_name()}) wins: {results['X_wins']}")
        print(f"  O ({solver_O.get_name()}) wins: {results['O_wins']}")
        print(f"  Draws: {results['draws']}")

    return results
```

Each match starts from a new initial position, with fixed X/O roles. The method records wins and draws over the requested number of matches. Resetting game-local state is distinct from reseeding a random generator or deliberately discarding reusable analysis. These counts describe outcomes for the chosen solvers and seeds; they are not the game-theoretic value of a position.

## Can You Guess the Outcome?

``` python
game = TicTacToe()

a = RandomSolver(7)
b = RandomSolver(42)

results = evaluate_solvers(game, a, b, num_games=1000)

results
```

    {'X_wins': 581, 'O_wins': 290, 'draws': 129}

X_wins: \frac{1}{3}, O_wins: \frac{1}{3}, draws: \frac{1}{3} or X_wins: \frac{2}{5}, O_wins: \frac{2}{5}, draws: \frac{1}{5} or something else?

Predict the relative numbers of X wins, O wins, and draws before revealing the results. Random choices do not make the three outcomes equally likely: X moves first, and different move sequences can lead to the same outcome. The result is an empirical observation for 1,000 games, not a guarantee for every seed or a claim of optimal play.

# Introduction

## Types of Games

- **Deterministic** or **stochastic** transitions
- **One**, **two**, or **more** players
- **Zero-sum** or non-zero-sum utilities
- **Perfect** or imperfect information

Our running example is deterministic, turn-taking, two-player, zero-sum, and has perfect information.

These properties describe different aspects of a game. Perfect information means that players observe the complete game state and previous actions; it does not rule out chance events. Deterministic transitions mean that a state and a legal action determine the successor without a random outcome. Tic-tac-toe has both properties. The algorithms developed here search its finite game tree to terminal states.

## Zero-Sum Utilities

One player’s gain is the other player’s loss: u_O(s)=-u_X(s).

| Terminal outcome | Utility for X | Utility for O |
|------------------|--------------:|--------------:|
| X wins           |            +1 |            -1 |
| Draw             |             0 |             0 |
| O wins           |            -1 |            +1 |

Throughout the code, `evaluate` reports the utility **from X’s perspective**. X maximizes that value; O minimizes it.

The players need different preferences, not different evaluation conventions inside the search. A positive value favors X and a negative value favors O at every level of the tree. The recursive calls alternate between maximizing and minimizing this same quantity. They do not reverse the meaning of a positive score whenever the turn changes.

## A Game State Includes the Turn

- A state records the information needed to determine legal moves and outcomes.
- For tic-tac-toe, use the **board and the player to move**.
- A legal action produces a successor state and changes the active player.

The framework passes `state` and `player` separately. Together they describe the search position.

In a reachable tic-tac-toe position, the player to move can be inferred from the counts of Xs and Os, but the interface makes it explicit. Other games may require additional information, such as repetition history or special move rights. A board picture alone is not a universal state representation.

## Policy or Transition?

- The **transition function** describes the rules: T(s,a) is the successor after legal action a.
- A **policy** chooses a legal action: \pi(s)\in A(s) when it is that player’s turn.

**Does a policy prescribe one fixed path through the game?**

. . .

It must respond to the states that the opponent’s choices can produce.

The transition function is part of the problem definition; a policy is part of its solution. The complete state here includes the player to move. The framework’s `make_move(board, move, player)` implements the transition, while a solver’s `select_move` implements a decision policy. Unlike a solution path for the 8-puzzle, a game strategy cannot prescribe only one sequence of actions: the opponent controls some transitions.

## Can You Guarantee Never Losing?

Consider tic-tac-toe against an opponent whose moves you cannot predict.

- Can you guarantee that you never lose?
- Does the answer change if you play X or O?
- Does a never-lose strategy guarantee a win?

From the empty board, either player can guarantee at least a draw by choosing correctly on every turn. When both players play optimally, the result is a draw. An opponent’s mistakes may make a win possible. The guarantee concerns the worst outcome an opponent can force, not an equal probability of winning, losing, and drawing. We will use minimax to make this reasoning systematic.

## Why Use Tic-Tac-Toe?

Each of nine squares has three possible contents: 3^9=19{,}683 raw boards.

Legal play reaches **5,478 positions** and produces **255,168 complete move sequences**.

This is small enough for full search. Counting and symmetry are explored in the [appendix](#game-counts).

A position and a sequence of moves are different objects. Several paths can reach the same board. Legal play alternates players, starts with X, and stops as soon as someone wins or the board is full. Many of the raw boards violate these rules. A small finite state space makes exhaustive analysis possible; its size alone does not establish which player can force a particular outcome.

# Minimax

## A Two-Move Game

[![](../../assets/images/two_move_game-00.png)](../../assets/images/two_move_game-00.png)

Player 1 chooses A or B; Player 2 then chooses C or D. All leaf scores are **from Player 1’s perspective**. Player 1 maximizes; Player 2 minimizes.

Each complete game contains two moves, or two plies. The four terminal utilities for Player 1 are 3 for (A,C), 5 for (A,D), 2 for (B,C), and 1 for (B,D). Player 2 prefers the smaller score because the game is zero-sum. The tree includes both players’ choices; Player 1 cannot choose a terminal leaf directly.

## Predict the Opponent’s Responses

[![](../../assets/images/two_move_game-00.png)](../../assets/images/two_move_game-00.png)

Which response should **Player 2** choose after A? After B? Why would aiming for the largest leaf be unsafe for Player 1?

After A, Player 2 chooses C, giving Player 1 a utility of 3 rather than 5. After B, Player 2 chooses D, giving Player 1 a utility of 1 rather than 2. Player 1 must account for these replies when comparing its own actions.

## Back Up the Opponent’s Choices

[![](../../assets/images/two_move_game-01.png)](../../assets/images/two_move_game-01.png)

A guarantees \min(3,5)=3; B guarantees \min(2,1)=1. **Which move should Player 1 choose?**

The value backed up from each minimizing node summarizes the best response available to Player 2. Player 1 compares these backed-up values rather than the most attractive leaves. Choosing A guarantees at least 3; choosing B guarantees only 1.

## Maximize the Guaranteed Value

[![](../../assets/images/two_move_game-02.png)](../../assets/images/two_move_game-02.png)

Player 1 chooses A: \max(\min(3,5),\min(2,1))=3.

The guarantee holds against every legal response from Player 2. If Player 2 makes a mistake and chooses D after A, Player 1 receives 5 instead. Minimax does not require the opponent to run the same algorithm; it protects against the strongest reply.

## Minimax Backups

For a complete finite game tree, let V(s) be the value **from X’s perspective**:

V(s)= \begin{cases} u_X(s), & \text{if }s\text{ is terminal},\\ \max\_{a\in A(s)} V(T(s,a)), & \text{if X moves},\\ \min\_{a\in A(s)} V(T(s,a)), & \text{if O moves}. \end{cases}

- **X** chooses a child with the largest value.
- **O** chooses a child with the smallest value.
- Terminal utilities are +1 for X winning, -1 for O winning, and 0 for a draw in Tic-Tac-Toe.

Here A(s) is the legal action set and T(s,a) is the successor state, including the change of player. The same utility convention is used throughout the tree: we do not change the sign of the score every time the player changes. Full minimax evaluates legal continuations to terminal states and backs their values up to the current decision. The tree is finite for Tic-Tac-Toe because each move fills an empty square.

## Predict a Tic-Tac-Toe Move

X is to move. Dots denote empty squares.

| Row / column |  0  |  1  |  2  |
|--------------|:---:|:---:|:---:|
| 0            |  X  |  X  |  ·  |
| 1            |  O  |  O  |  ·  |
| 2            |  ·  |  ·  |  ·  |

**Which move wins immediately, and what utility does it return?**

. . .

Move **(0, 2)** completes X’s row and returns utility **+1**.

The position is reachable with X starting: it contains two Xs and two Os. X can win immediately rather than blocking O’s threat in row 1. The successor is terminal, so its utility enters the minimax backup directly. The solver considers (0, 2) first in its row-major legal-move order and retains it as a winning choice. This example does not imply that utility-only minimax generally prefers earlier wins over later wins.

## Executable Minimax Reference

Show the complete minimax solver and hashable-board helper

``` python
from functools import lru_cache
import pandas as pd


def canonical(state):
    """Make the board hashable; rotations and reflections are not merged."""
    return tuple(map(tuple, state))


class MinimaxSolver(Solver):
    """Full Tic-Tac-Toe minimax, with exact values cached for fixed rules."""

    def __init__(self):
        self.game = None

    def clear_cache(self):
        """Discard cached results if rules or evaluation are changed in place."""
        self._minimax.cache_clear()

    def select_move(self, game, state, player):
        """Choose an optimal move; X maximizes and O minimizes."""
        if self.game is not game:
            self.clear_cache()
            self.game = game
        _, move = self._minimax(canonical(state), player, player == "X")
        return move

    @lru_cache(maxsize=None)
    def _minimax(self, state_key, player, maximizing):
        state = np.array(state_key)
        if self.game.is_terminal(state):
            return self.game.evaluate(state), None

        best_value = -math.inf if maximizing else math.inf
        best_move = None
        for move in self.game.get_valid_moves(state):
            next_state = self.game.make_move(state, move, player)
            value, _ = self._minimax(
                canonical(next_state),
                self.game.get_opponent(player),
                not maximizing,
            )
            improves = value > best_value if maximizing else value < best_value
            if improves:
                best_value, best_move = value, move
        return best_value, best_move
```

The complete code remains available for study. The [appendix](#minimax-caching) explains caching and supplies an uncached implementation.

The search reaches terminal states, so it needs no depth parameter. The player to move is part of the cache key. Changing the game instance clears the cache; changes to the rules or evaluation within an existing instance require an explicit call to `clear_cache()`. Calling the inherited `reset()` at the start of a match does not discard exact results for unchanged rules.

The strict comparisons retain the first legal move among equally valued alternatives. With terminal utilities only, the solver does not prefer an earlier win over a later win. The helper name `canonical` is retained for consistency with the next presentation, but here it only converts an array into a tuple of tuples: it does not perform symmetry reduction.

## From the Recurrence to the Loop

``` python
if game.is_terminal(state):
    return game.evaluate(state), None

for move in game.get_valid_moves(state):
    next_state = game.make_move(state, move, player)
    value, _ = minimax(next_state, game.get_opponent(player))
    # X retains the largest value; O retains the smallest.
```

What terminates the recursion? What does each recursive call return to its parent?

This is an explanatory excerpt, not another implementation. The terminal test supplies a utility. A nonterminal call recursively obtains child values and returns the best value and its associated move. The complete class above applies the maximum or minimum according to the player to move.

## Can You Guess the Outcomes?

All games start from an empty board. Predict the possible outcomes:

| X       | O       | Can X win? | Can O win? | Can they draw? |
|---------|---------|------------|------------|----------------|
| Minimax | Random  | ?          | ?          | ?              |
| Random  | Minimax | ?          | ?          | ?              |
| Minimax | Minimax | ?          | ?          | ?              |

Does a never-lose guarantee imply winning every game against a random opponent?

From an empty board, minimax as X can win or draw, but cannot lose. Minimax as O can win or draw, but cannot lose. Two optimal solvers draw. The random opponent need not make a losing mistake, so a never-lose guarantee is not an always-win guarantee. These statements concern the empty initial position; from an already lost position, even optimal play may lose.

## Compare the Predictions with Seeded Runs

Run the three outcome comparisons

``` python
game = TicTacToe()
outcome_cases = [
    ("Minimax", "Random", MinimaxSolver(), RandomSolver(7), 1000),
    ("Random", "Minimax", RandomSolver(7), MinimaxSolver(), 1000),
    ("Minimax", "Minimax", MinimaxSolver(), MinimaxSolver(), 1),
]
outcome_rows = []
for x_name, o_name, solver_x, solver_o, games in outcome_cases:
    result = evaluate_solvers(game, solver_x, solver_o, num_games=games)
    outcome_rows.append({"X": x_name, "O": o_name, "Games": games, **result})
print(pd.DataFrame(outcome_rows).to_string(index=False))
```

          X       O  Games  X_wins  O_wins  draws
    Minimax  Random   1000     998       0      2
     Random Minimax   1000       0     793    207
    Minimax Minimax      1       0       0      1

The two random-opponent comparisons each use 1,000 games with seed 7. A seed makes a run reproducible; it does not establish a universal win rate. One game is sufficient to display the deterministic minimax-versus-minimax outcome for these tie-breaking rules. Repeating that identical game 1,000 times would add no evidence about variability. The impossible losses follow from exact game analysis, rather than from the absence of a loss in a finite sample.

## What Have We Guaranteed?

- Minimax chooses the move with the best **worst-case utility**.
- The guarantee holds against **any legal opponent play**.
- Equally valued moves can lead to different games and empirical win rates.
- A successful outcome experiment illustrates the algorithm; it does not replace the minimax argument.

An opponent that deviates from its strongest reply can improve our outcome. The guarantee is about the worst case, not about a probability distribution over opponent mistakes. If a specific opponent model were known, maximizing expected utility against that model would be a different decision criterion.

## Why Does Full Search Become Expensive?

With branching factor b and search depth d, a full tree has approximately O(b^d) nodes.

**Can we avoid examining a branch without changing the minimax value?**

Tic-Tac-Toe has at most nine plies from an empty board. Larger games make full enumeration impractical. The factorial number of placement orders sometimes used for Tic-Tac-Toe is a special counting model, not a general law for chess or Go. The next algorithm avoids work by proving that some branches cannot affect an ancestor’s choice.

# Alpha-Beta Pruning

## Must We Examine Every Leaf?

Minimax backs up terminal utilities to choose a move.

**Can an unfinished branch already contain enough information to rule it out?**

The goal is to preserve the minimax value while avoiding work that cannot affect an ancestor’s choice. An unexamined branch might contain interesting values; the question is whether any of them could change the relevant decision. Alpha-beta pruning uses alternatives already found elsewhere in the search to answer that question.

## Pruning Intuition in Detail

[![](../../assets/images/alpha_beta-d4-00.png)](../../assets/images/alpha_beta-d4-00.png)

Based on [Algorithms Explained – minimax and alpha-beta pruning](https://youtu.be/l-hh51ncgDI) by Sebastian Lague.

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-01.png)](../../assets/images/alpha_beta-d4-01.png)

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-02.png)](../../assets/images/alpha_beta-d4-02.png)

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-03.png)](../../assets/images/alpha_beta-d4-03.png)

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-04.png)](../../assets/images/alpha_beta-d4-04.png)

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-05.png)](../../assets/images/alpha_beta-d4-05.png)

We know that the value of node **c** is at least 5, since **c** is a maximizing node.

Node **a** is a minimizing node and has to choose between 3 (node **b**) and at least 5 (node **c**). Whatever is found in node **d**, node **c** remains worth at least 5, so node **a** chooses its alternative worth 3.

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-06.png)](../../assets/images/alpha_beta-d4-06.png)

Continue backing up the values before checking the next possible cutoff.

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-07.png)](../../assets/images/alpha_beta-d4-07.png)

Continue backing up the values before checking the next possible cutoff.

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-08.png)](../../assets/images/alpha_beta-d4-08.png)

What value should be assigned to the node indicated by the arrow?

This is a maximizing node; therefore, we will assign it the value of -4.

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-09.png)](../../assets/images/alpha_beta-d4-09.png)

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-10.png)](../../assets/images/alpha_beta-d4-10.png)

The node marked by an arrow presents an interesting scenario.

Can you work out its value?

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-11.png)](../../assets/images/alpha_beta-d4-11.png)

What do we know?

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-12.png)](../../assets/images/alpha_beta-d4-12.png)

Do we know the exact value of node **c**, or only that it is at most -4?

Suppose the right child of node **c** contains the value 5. Would you assign 5 to node **c**? Certainly not. As a minimizing node, node **c** will have a value no greater than -4.

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-12.png)](../../assets/images/alpha_beta-d4-12.png)

Exploring the right child of node **c** might reveal a value lower than -4. **Does this matter?**

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-12.png)](../../assets/images/alpha_beta-d4-12.png)

Node **a** is a maximizing node. From node **b**, it ascertains a minimum achievable value of 3.

Node **c** is a minimizing node. From node **d**, it determines that the maximum value it can return is -4.

Consequently, node **a** will always select node **b**, regardless of the value stored in node **c**, since the value of **c** will not exceed -4.

Even if node **c**, as a minimizing node, discovers an extremely low value (e.g., -100) by exploring its right child, node **a**, being a maximizing node, will still opt for node **b**.

## Pruning Intuition: Continued

[![](../../assets/images/alpha_beta-d4-13.png)](../../assets/images/alpha_beta-d4-13.png)

The root has the same minimax value and an optimal move. This traversal visits fewer nodes because the two cutoffs make the remaining subtrees irrelevant to ancestor choices.

## A Search Window Passed Down the Tree

- **Alpha, \alpha:** a threshold from the best alternative already available to MAX.
- **Beta, \beta:** a threshold from the best alternative already available to MIN.
- Initialize **only the root** with \alpha=-\infty and \beta=\infty.
- Recursive calls **inherit** the current window; each node keeps its own local `value`.

MAX updates alpha with the largest value found so far; MIN updates beta with the smallest. The inherited thresholds can come from ancestor alternatives, so they are not necessarily bounds on the exact value of the current node. A MAX node can inherit alpha equal to 3 even if its own best child is worth -4. Its local value is -4, while alpha stays 3 because MAX already has a better alternative elsewhere.

## Begin with the Left Subtree

[![](../../assets/images/alpha_beta-d4-00-u.png)](../../assets/images/alpha_beta-d4-00-u.png)

Traverse left to right. Which operation combines the first two leaves? [Diagram adapted from Sebastian Lague](https://youtu.be/l-hh51ncgDI).

The root is MAX, its children are MIN, and their children are MAX. At the leftmost MAX node, the first two utilities are -1 and 3, so its value is 3. Its MIN parent now has an alternative worth 3. The next MAX child receives beta equal to 3.

## Predict the First Cutoff

[![](../../assets/images/alpha_beta-d4-04-u.png)](../../assets/images/alpha_beta-d4-04-u.png)

This MAX node has found **5**, while its MIN parent already has **3**. Must we examine the other leaf?

The node’s exact value is not yet known, but it is at least 5. Its inherited beta is 3. A larger value from the unseen child could only make this option less attractive to the MIN parent. The parent can select its alternative worth 3 regardless of that leaf’s value. Thus alpha at least 5 is enough to meet alpha greater than or equal to beta.

## Why the Unseen Leaf Cannot Matter

[![](../../assets/images/alpha_beta-d4-05-u.png)](../../assets/images/alpha_beta-d4-05-u.png)

The MIN parent chooses **3**, since the other child is worth **at least 5**. This is a **beta cutoff** at a MAX node.

The unseen utility could be 100, -100, or anything else. The MAX child’s value remains at least 5 because one child already has that value. Further search could improve the child’s value, but it cannot make the MIN parent prefer that branch over 3. A cutoff returns enough information for the ancestor’s decision, rather than necessarily computing the subtree’s exact value.

## The Root Now Has an Alternative

[![](../../assets/images/alpha_beta-d4-06-u.png)](../../assets/images/alpha_beta-d4-06-u.png)

The root receives **3** from its left child. Which threshold should its right child inherit?

The root updates alpha to 3 and passes it into the right subtree. MAX can already obtain 3 by choosing the left branch. The right branch is worth examining only while it might offer a better outcome.

## A Node’s Value Is Not Its Inherited Alpha

[![](../../assets/images/alpha_beta-d4-07-u.png)](../../assets/images/alpha_beta-d4-07-u.png)

The two leaves are **-6** and **-4**. What is this MAX node’s value? Should its inherited \alpha=3 become -4?

The local value is max(-6, -4), which is -4. Alpha remains max(3, -4), which is 3. These quantities serve different purposes: -4 describes this completed MAX subtree, while 3 records the better alternative already available to MAX at the root. Resetting alpha to negative infinity on entry would lose that information.

## Predict the Second Cutoff

[![](../../assets/images/alpha_beta-d4-08-u.png)](../../assets/images/alpha_beta-d4-08-u.png)

The right MIN node can return **at most -4**. Could another child make the root prefer this branch to **3**?

MIN updates beta to -4 after receiving its first child’s value. Its inherited alpha is 3, so beta is less than or equal to alpha. Another child could lower MIN’s value further, but could not raise it above -4. MAX’s alternative worth 3 remains preferable. We can skip the remaining children of this MIN node.

## The Root’s Decision Is Unchanged

[![](../../assets/images/alpha_beta-d4-10-u.png)](../../assets/images/alpha_beta-d4-10-u.png)

The root selects its left branch with value **3**. The second cutoff was an **alpha cutoff** at a MIN node.

The right branch is known only to be worth at most -4; its exact value is unnecessary. Both cutoff types preserve the root’s minimax value. The earlier [pruning intuition](#pruning-intuition-detail) explains why the unseen leaves cannot change the ancestor’s choice.

## Two Cutoffs, One Principle

| Current node | Information obtained | Why the remaining children can be skipped |
|----|----|----|
| MAX | Local `value` \geq\beta | A MIN ancestor already has an option worth at most \beta |
| MIN | Local `value` \leq\alpha | A MAX ancestor already has an option worth at least \alpha |

Both use the stopping condition **\alpha\geq\beta** after updating the relevant threshold.

The cutoff concerns the unvisited children of the current node. It does not mean that later leaves cannot have larger or smaller utilities. They cannot change the ancestor’s preference given the available alternative. At the root, a full-window search returns the exact minimax value and an optimal move. Different move orders may return different equally optimal moves.

## What Changes in the Code?

After each MAX child:

``` python
value = max(value, child_value)
alpha = max(alpha, value)
if alpha >= beta:
    break
```

After each MIN child, replace `max` by `min` and update `beta`.

The recursive call receives the current **alpha and beta**. It does not create a new unbounded window.

## Complete Search and Counting Helpers

The complete definitions keep the notebook independently executable. The counting version of alpha-beta reuses the same recursive algorithm.

Alpha-beta and the two instrumented solvers

``` python
class MinimaxAlphaBetaSolverV1(Solver):
    """Full Tic-Tac-Toe search with inherited alpha-beta bounds.

    Utilities are always from X's perspective. Equal values retain the first
    legal move in the game's move order. Depth 9 covers every remaining move;
    the zero returned for a nonterminal board is not a useful cutoff heuristic.
    """

    def select_move(self, game, state, player):
        self.game = game
        _, move = self._alphabeta(
            state, player, player == "X", 9, -math.inf, math.inf
        )
        return move

    def _alphabeta(self, state, player, maximizing, depth, alpha, beta):
        """Return a search value and move; a cutoff value may be a bound."""
        if self.game.is_terminal(state) or depth == 0:
            return self.game.evaluate(state), None

        best_move = None
        if maximizing:
            value = -math.inf
            for move in self.game.get_valid_moves(state):
                next_state = self.game.make_move(state, move, player)
                child_value, _ = self._alphabeta(
                    next_state, self.game.get_opponent(player), False,
                    depth - 1, alpha, beta
                )
                if child_value > value:
                    value, best_move = child_value, move
                alpha = max(alpha, value)
                if alpha >= beta:
                    break  # Skip the remaining children of this MAX node.
        else:
            value = math.inf
            for move in self.game.get_valid_moves(state):
                next_state = self.game.make_move(state, move, player)
                child_value, _ = self._alphabeta(
                    next_state, self.game.get_opponent(player), True,
                    depth - 1, alpha, beta
                )
                if child_value < value:
                    value, best_move = child_value, move
                beta = min(beta, value)
                if beta <= alpha:
                    break  # Skip the remaining children of this MIN node.
        return value, best_move


class MinimaxSolverV2(Solver):

    """
    A classic, exact Minimax solver for Tic-Tac-Toe — *instrumented version*.

    Differences from V1
    --------------------
    - Adds a counter `self.nodes_visited` that counts each recursive call.
    - Uses `reset()` so the GameRunner or TournamentRunner can correctly
      prepare the solver before each game.
    - Still performs a full game-tree search without memoization.

    Characteristics
    ---------------
    - Assumes "X" is the maximizing player.
    - Performs a complete minimax search (Tic-Tac-Toe is small enough).
    """

    def __init__(self):

        # Count how many nodes have been visited in the current run
        self.nodes_visited = 0

    # ------------------------------------------------------------
    # Solver interface
    # ------------------------------------------------------------
    
    def select_move(self, game, state, player):

        """
        Choose the optimal move for `player` using a full minimax search.
        """

        maximizing = (player == "X")
        value, move = self._minimax(game, state, player, maximizing)
        return move
        
    def reset(self):

        """
        Reset instrumentation counters at the start of a game (or tournament run).

        GameRunner / TournamentRunner should call solver.reset() before
        starting a new game.
        """

        self.nodes_visited = 0

    def get_name(self):

        """
        Name is inherited from Solver but solvers may override get_name()
        to display additional instrumentation info.
        """

        return f"{self.__class__.__name__} (nodes={self.nodes_visited})"

    # ------------------------------------------------------------
    # Core recursive minimax
    # ------------------------------------------------------------

    def _minimax(self, game, state, player, maximizing):

        """
        The core recursive minimax computation.

        Parameters
        ----------
        game       : TicTacToe instance
        state      : NumPy array of current board position
        player     : "X" or "O" — the player whose turn it is at this node
        maximizing : True if this node corresponds to X; False if O

        Returns
        -------
        (value, move)
            value : +1 for X win, -1 for O win, 0 otherwise
            move  : best move selected at this node
        """

        # Instrumentation
        self.nodes_visited += 1

        # ------------------------
        # TERMINAL NODE?
        # ------------------------
        if game.is_terminal(state):
            return game.evaluate(state), None

        # ------------------------
        # GENERATE ALL MOVES
        # ------------------------
        moves = game.get_valid_moves(state)

        # ------------------------
        # MAX NODE (X plays)
        # ------------------------
        if maximizing:
            best_value = -math.inf
            best_move = None

            for move in moves:
                next_state = game.make_move(state, move, player)
                val, _ = self._minimax(
                    game,
                    next_state,
                    game.get_opponent(player),
                    maximizing=False
                )
                if val > best_value:
                    best_value = val
                    best_move = move

            return best_value, best_move

        # ------------------------
        # MIN NODE (O plays)
        # ------------------------

        else:
            best_value = math.inf
            best_move = None

            for move in moves:
                next_state = game.make_move(state, move, player)
                val, _ = self._minimax(
                    game,
                    next_state,
                    game.get_opponent(player),
                    maximizing=True
                )
                if val < best_value:
                    best_value = val
                    best_move = move

            return best_value, best_move

class MinimaxAlphaBetaSolverV2(MinimaxAlphaBetaSolverV1):
    """The same alpha-beta search, counting every recursive call."""

    def __init__(self):
        self.nodes_visited = 0

    def reset(self):
        """Reset per-game counters while leaving the search algorithm unchanged."""
        self.nodes_visited = 0

    def _alphabeta(self, state, player, maximizing, depth, alpha, beta):
        self.nodes_visited += 1
        return super()._alphabeta(
            state, player, maximizing, depth, alpha, beta
        )
```

## Does Pruning Change Optimal Play?

**Predict:** what happens when alpha-beta replaces either or both minimax players?

Code

``` python
sanity_game = TicTacToe()
sanity_matchups = [
    ("Alpha-beta vs minimax", MinimaxAlphaBetaSolverV1(), MinimaxSolver()),
    ("Minimax vs alpha-beta", MinimaxSolver(), MinimaxAlphaBetaSolverV1()),
    ("Alpha-beta vs alpha-beta", MinimaxAlphaBetaSolverV1(), MinimaxAlphaBetaSolverV1()),
]
sanity_rows = []
for matchup, solver_x, solver_o in sanity_matchups:
    result = evaluate_solvers(sanity_game, solver_x, solver_o, num_games=1)
    sanity_rows.append({"X vs O": matchup, **result})
print(pd.DataFrame(sanity_rows).to_string(index=False))
```

                      X vs O  X_wins  O_wins  draws
       Alpha-beta vs minimax       0       0      1
       Minimax vs alpha-beta       0       0      1
    Alpha-beta vs alpha-beta       0       0      1

All three games draw from the empty board because both players choose minimax-optimal moves. Repeating the same deterministic matchup would not add information. These checks illustrate the value-preserving behavior of pruning; the reason it is safe is the bound argument developed above.

## How Much Search Work Did We Save?

**Predict:** will the two searches return the same value? Will they visit the same number of nodes?

Hold fixed the **starting board, player to move, legal-move order, and full-search horizon**.

Playing minimax as X against alpha-beta as O does not isolate pruning efficiency. The players search different positions at different depths. Instead, the comparison below starts both algorithms from the same empty board with X to move. Neither uses memoization, so the measured difference comes from pruning in these implementations.

## A Controlled Same-Position Comparison

Code

``` python
comparison_game = TicTacToe()
comparison_state = comparison_game.initial_state()
mm = MinimaxSolverV2()
ab = MinimaxAlphaBetaSolverV2()
mm.reset()
ab.reset()

# Direct calls expose both the root value and the selected move.
mm_value, mm_move = mm._minimax(comparison_game, comparison_state, "X", True)
ab.game = comparison_game
ab_value, ab_move = ab._alphabeta(
    comparison_state, "X", True, 9, -math.inf, math.inf
)
assert mm_value == ab_value == 0
assert mm_move == ab_move  # Same order and first-in-order tie convention.

print(pd.DataFrame([
    {"Search": "Minimax", "Root value": mm_value, "Move": mm_move,
     "Recursive calls": mm.nodes_visited},
    {"Search": "Alpha-beta", "Root value": ab_value, "Move": ab_move,
     "Recursive calls": ab.nodes_visited},
]).to_string(index=False))
```

        Search  Root value   Move  Recursive calls
       Minimax           0 (0, 0)           549946
    Alpha-beta           0 (0, 0)            18297

With the supplied row-major move order, the recursive-call counts are 549,946 for minimax and 18,297 for alpha-beta. Both return value 0 and move (0, 0). A visit is one recursive call, including terminal nodes and repeated board positions reached along different paths. It is not a count of distinct states or only expanded nonterminal nodes. The fresh counters cover one root search rather than a whole game. These counts measure search work, not elapsed time.

## Does Move Order Matter?

- **What stays unchanged?** The full-search minimax value.
- **What may change?** The number of visited nodes and the first equally optimal move returned.
- Promising moves considered early can produce earlier cutoffs.

At MAX nodes, larger child values are promising; at MIN nodes, smaller values are promising. Good ordering improves the opportunity to prune, but even perfect ordering does not eliminate the need to establish the backed-up values. Alpha-beta may visit fewer nodes than ordinary minimax, or the same number when no cutoff is available. Under the same traversal order, pruning does not add nodes to the search tree.

## What Have We Preserved?

Alpha-beta returns the **same minimax value** and **an optimal move** while avoiding branches whose exact values cannot affect an ancestor’s choice.

The [appendix](#alpha-beta-implementation-details) retains implementation details, memoization, the supplementary video, and further exercises.

# Limits of Full Search

## What Happens in Larger Games?

For branching factor b and search depth d, a full game tree can grow as O(b^d).

- Alpha–beta avoids branches that cannot affect the decision.
- It can still be too expensive to search all the way to terminal states.
- A **depth limit** stops the search earlier.

The expression describes a roughly uniform tree and illustrates exponential growth with depth; actual branching and game lengths vary. Tic-tac-toe is unusually small because each move fills an empty square and a game has at most nine moves. Factorial placement counts are not a general description of games such as chess, where pieces move repeatedly. Similarly, 361! is only a simplified ordering count for placing stones on distinct Go intersections, not an exact count of legal Go games with captures, passes, and termination rules.

## Terminal Utility or Cutoff Evaluation?

| Where search stops       | Value returned             |
|--------------------------|----------------------------|
| Terminal position        | Exact game utility, u_X(s) |
| Nonterminal depth cutoff | Heuristic estimate, h_X(s) |

**Would returning zero at every cutoff give useful guidance?**

. . .

The heuristic must distinguish promising and unfavorable nonterminal positions.

The optional [chess companion](../../lectures/22/chess-tournament.llms.md) compares random play with alpha–beta search using weighted piece counting, then investigates move ordering, search depth, and an endgame where material alone gives little guidance.

The current TicTacToe.evaluate method returns zero on every nonterminal board. That is sufficient for the full searches shown here, which evaluate only terminal positions. It is not an informative heuristic for an early cutoff. A static evaluation could use game-specific patterns or a learned value predictor, expressed consistently from X’s perspective.

Alpha–beta preserves the result of minimax under the same depth limit and evaluation function. A depth-limited result is optimal for that truncated evaluation model; it need not be the true game-theoretic value. Monte Carlo Tree Search offers another way to allocate a limited search budget, using sampled continuations rather than exhaustively expanding the entire tree.

# Epilogue

## Summary

- A policy must respond to the opponent’s possible actions.
- Minimax maximizes the utility guaranteed against the opponent’s best responses.
- Keep one utility perspective: X maximizes and O minimizes.
- Alpha–beta inherits bounds and skips remaining children when an ancestor’s alternative makes them irrelevant.
- Move ordering changes the work, while the minimax value is preserved.
- Compare recursive calls from the same position, player, and move order.

## Next Lecture

[Lecture 23: Monte Carlo Tree Search](../../lectures/23/index.llms.md) examines how simulations and selective exploration can guide decisions when full search is impractical.

The [appendix](#implementation-reference) retains implementation details, caching, symmetry, videos, and exercises for independent study.

## References

Russell, Stuart, and Peter Norvig. 2020. *Artificial Intelligence: A Modern Approach*. 4th ed. Pearson. <http://aima.cs.berkeley.edu/>.

# Appendix

## Textbook Minimax Pseudocode

[![](../../assets/images/minimax_rn-5_3.png)](../../assets/images/minimax_rn-5_3.png)

Where does terminal utility enter the recursion? How do MAX-VALUE and MIN-VALUE differ? ([Russell and Norvig 2020, fig. 5.3](#ref-Russell:2020aa))

## Memoization and Repeated Positions

[![](../../assets/images/tic-tac-toe_xxo.png)](../../assets/images/tic-tac-toe_xxo.png)

Different move histories can reach the same board and player to move. Under unchanged rules, their full-search minimax values are identical.

The core `MinimaxSolver` uses `lru_cache` to avoid recomputing these exact results. The board must be hashable, so `canonical()` converts the NumPy array into nested tuples. This is memoization, not symmetry reduction. The player to move remains explicit in the key. The cache is cleared when a new game instance is supplied; call `clear_cache()` if rules or evaluation change within an existing instance. Exact analysis for unchanged rules can remain available across matches.

The cached helper stores both a value and the first best move in the game’s legal-move order. Changing that order can change which tied move is returned. A cached choice remains fixed until its cache entry is discarded.

## Uncached Minimax Reference

Show the uncached full-search minimax implementation

``` python
class MinimaxSolverV1(Solver):
    """Full minimax without memoization; scores are always from X's perspective."""

    def select_move(self, game, state, player):
        _, move = self._minimax(game, state, player, player == "X")
        return move

    def _minimax(self, game, state, player, maximizing):
        if game.is_terminal(state):
            return game.evaluate(state), None

        best_value = -math.inf if maximizing else math.inf
        best_move = None
        for move in game.get_valid_moves(state):
            next_state = game.make_move(state, move, player)
            value, _ = self._minimax(
                game, next_state, game.get_opponent(player), not maximizing
            )
            improves = value > best_value if maximizing else value < best_value
            if improves:
                best_value, best_move = value, move
        return best_value, best_move
```

This version repeats analysis whenever the same state is reached through another move order. Its decision rule is the same as the cached version. Caching changes the computation required, not the exact full-search values for a fixed game.

## Timing One Fixed Position

Compare uncached, cold-cache, and warm-cache calls

``` python
import time

timing_game = TicTacToe()
timing_state = np.array([
    ["X", "O", "X"],
    [" ", "O", " "],
    [" ", "X", " "],
])
cached_solver = MinimaxSolver()
timing_rows = []
for label, solver in [
    ("Uncached", MinimaxSolverV1()),
    ("Cached: first call", cached_solver),
    ("Cached: repeated call", cached_solver),
]:
    start = time.perf_counter()
    move = solver.select_move(timing_game, timing_state, "O")
    timing_rows.append({
        "Search": label, "Move": move,
        "Seconds": time.perf_counter() - start,
    })
print(pd.DataFrame(timing_rows).to_string(index=False))
```

                   Search   Move  Seconds
                 Uncached (1, 0) 0.001870
       Cached: first call (1, 0) 0.002896
    Cached: repeated call (1, 0) 0.000003

The same nonterminal position, player, evaluation, and legal-move order are used in every call. The first cached call performs analysis; the repeated call can reuse it. These single timings illustrate cache reuse, not a reliable runtime ranking across machines or problem sizes. The position contains only four empty squares so the self-study example remains inexpensive to execute.

## Changing the Order of Legal Moves

The game rules need not change when the order of equally legal moves changes:

``` python
def get_valid_moves(self, state):
    moves = [
        (i, j)
        for i in range(self.size)
        for j in range(self.size)
        if state[i, j] == " "
    ]
    random.shuffle(moves)
    return moves
```

`random.shuffle` modifies the list in place and returns `None`. The list must therefore be returned separately. This excerpt shows the method change; it does not redefine the executable `TicTacToe` class. For reproducible experiments, use an explicitly seeded random generator. Randomized ordering may select another equally good move, but does not change the exact minimax value. The cached solver continues returning an already cached move until its cache is cleared.

## Counting Complete Games

There are **255,168 complete legal move sequences** from an empty Tic-Tac-Toe board. Play stops as soon as a player wins or the board is full.

Count terminal histories while reusing counts for repeated positions

``` python
def count_valid_sequences(game, state, player):
    """Count complete histories from this position, ending at the first terminal state."""
    @lru_cache(maxsize=None)
    def count(state_key, player):
        board = np.array(state_key)
        if game.is_terminal(board):
            return 1
        opponent = game.get_opponent(player)
        return sum(
            count(canonical(game.make_move(board, move, player)), opponent)
            for move in game.get_valid_moves(board)
        )

    return count(canonical(state), player)


counting_game = TicTacToe()
total_sequences = count_valid_sequences(
    counting_game, counting_game.initial_state(), "X"
)
print(f"Complete legal move sequences: {total_sequences:,}")
```

    Complete legal move sequences: 255,168

There are 3^9=19,683 ways to fill nine cells with X, O, or an empty symbol, but only 5,478 reachable legal boards when X starts and play stops at a terminal state. Boards and histories are different objects: different legal histories can end at the same board. Reusing the number of possible completions from a board still counts each distinct move history through the recurrence.

## Symmetry: Specify What Is Being Counted

The square has **eight symmetries**: four rotations, and a reflection combined with each rotation.

| Object and equivalence convention                            |  Count |
|--------------------------------------------------------------|-------:|
| Reachable legal boards                                       |  5,478 |
| Reachable boards identified by rotation/reflection           |    765 |
| Paths after merging symmetric child boards at every position | 26,830 |

The last row does not count complete ordered move histories modulo one fixed symmetry applied to the entire game. That global-history convention gives 255,168/8=31,896 orbits. Each complete game contains at least five distinct occupied cells, so no nonidentity symmetry can leave every individual move fixed. Reducing symmetric alternatives at every position is a different equivalence convention and gives the familiar 26,830 count.

## Verify the Symmetry-Reduced Counts

Count paths after deduplicating symmetric successors at each position

``` python
def symmetry_key(board):
    """Return the smallest board key among its eight square symmetries."""
    images = []
    for turns in range(4):
        images.append(canonical(np.rot90(board, turns)))
        images.append(canonical(np.rot90(np.fliplr(board), turns)))
    return min(images)


def count_symmetry_reduced_paths(game):
    """Return path and position counts in the symmetry-reduced state graph."""
    @lru_cache(maxsize=None)
    def count(state_key, player):
        board = np.array(state_key)
        if game.is_terminal(board):
            return 1
        child_keys = {
            symmetry_key(game.make_move(board, move, player))
            for move in game.get_valid_moves(board)
        }
        opponent = game.get_opponent(player)
        return sum(count(key, opponent) for key in child_keys)

    paths = count(symmetry_key(game.initial_state()), "X")
    return paths, count.cache_info().currsize


reduced_paths, unique_positions = count_symmetry_reduced_paths(counting_game)
print(f"Symmetry-reduced paths: {reduced_paths:,}")
print(f"Symmetry classes of reachable boards: {unique_positions:,}")
```

    Symmetry-reduced paths: 26,830
    Symmetry classes of reachable boards: 765

The set of child keys removes symmetric choices locally. The cached function returns the number of terminal paths from a canonical position. A position reached by several nonsymmetric paths can still contribute multiple paths to the root count. To reuse a cached best move under symmetry reduction, its coordinates would also need to be transformed back to the actual board orientation; the core solver avoids that extra machinery.

## Large Game Trees

- **Chess:** 35^{80} leaves in a simplified tree with branching factor 35 and depth 80 plies.
- **Go (19 \times 19 board):** 361! placement orderings under the artificial rule that each of the 361 intersections is filled exactly once.
- Neither expression is an exact count of legal games.

A ply is one player’s move. Actual branching factors vary, games may finish early, and rules constrain continuations. In Go, captures and passes also invalidate a literal one-placement-per-location model. The classroom argument needs only the rapid growth of a game tree as branching and depth increase.

## Video Walkthrough: Minimax

# An error occurred.

Unable to execute JavaScript.

[Sebastian Lague](https://sebastian.itch.io). The opening section illustrates minimax and depth-limited evaluation.

## Explore Another Game

- Implement [Connect Four](https://en.wikipedia.org/wiki/Connect_Four) using the same game/solver interface.
- Compare full search with a depth cutoff and a nonterminal evaluation function.
- Investigate its vertical reflection symmetry, and distinguish symmetry reduction from memoization of identical positions.

[Connect 4: Principles and Techniques](https://web.stanford.edu/class/archive/cs/cs221/cs221.1192/2018/restricted/posters/yuex/poster.pdf) provides a supplementary case study.

## Alpha-Beta Implementation Details

The complete `MinimaxAlphaBetaSolverV1` definition is in the earlier reference cell. It keeps a local value, passes inherited bounds to children, and breaks only when the cutoff condition holds.

``` python
# MAX node: explanatory excerpt from the complete implementation.
value = -math.inf
for move in self.game.get_valid_moves(state):
    # Recursively evaluate the child with the current alpha and beta.
    value = max(value, child_value)
    alpha = max(alpha, value)
    if alpha >= beta:
        break
```

For MIN, initialize the local value to positive infinity, minimize it, and update beta. The `best_move` variable is updated only on a strict improvement, preserving the first equally good move in the given order.

This is an explanatory excerpt, not a second executable definition. The complete class is defined once before the main examples. `MinimaxSolverV2` counts full minimax calls, and `MinimaxAlphaBetaSolverV2` subclasses the alpha-beta implementation to add the same kind of recursive-call counter. Calling `reset()` clears per-game instrumentation; it is separate from choosing a move or restarting a random-number generator.

## Alpha-Beta with Memoization

A cutoff return can be a lower or upper bound rather than an exact value. This implementation keeps the search window in its cache key.

Window-specific memoization for alpha-beta

``` python
class AlphaBetaSolver(Solver):
    
    """
    A classical Minimax solver enhanced with Alpha-Beta pruning.

    - Assumes "X" is the maximizing player.
    - Uses memoization (lru_cache) to avoid recomputing states.
    - Performs a *full* search of Tic-Tac-Toe (depth=9).
    - Returns the optimal move for the current player.
    """

    # ------------------------------------------------------------
    # Solver interface
    # ------------------------------------------------------------

    def select_move(self, game, state, player):

        """
        Public interface required by Solver.
        Runs Alpha-Beta search from the current state.
        """

        self.game = game

        maximizing = (player == "X")   # X maximizes, O minimizes

        # Clear at each move; keys include the search window as well as the state
        self._alphabeta.cache_clear()

        value, move = self._alphabeta(
            canonical(state),
            player,
            maximizing,
            9,               # full-depth search
            -math.inf,       # alpha
            math.inf         # beta
        )
        return move

    # ------------------------------------------------------------
    # Internal alpha-beta with memoization
    # ------------------------------------------------------------

    @lru_cache(maxsize=None)
    def _alphabeta(self, state_key, player, maximizing, depth, alpha, beta):

        """
        Parameters
        ----------
        state_key : tuple-of-tuples board
        player    : player whose turn it is ('X' or 'O')
        maximizing: True if this node is a maximizing node for X
        depth     : remaining depth
        alpha     : inherited MAX alternative threshold
        beta      : inherited MIN alternative threshold
        """

        state = np.array(state_key)

        # Terminal or horizon case
        if self.game.is_terminal(state) or depth == 0:
            return self.game.evaluate(state), None

        moves = self.game.get_valid_moves(state)
        best_move = None

        # --------------------------------------------------------
        # MAX (X)
        # --------------------------------------------------------

        if maximizing:
            value = -math.inf

            for move in moves:
                st2 = self.game.make_move(state, move, player)

                child_val, _ = self._alphabeta(
                    canonical(st2),
                    self.game.get_opponent(player),
                    False,              # now minimizing
                    depth - 1,
                    alpha,
                    beta
                )

                if child_val > value:
                    value = child_val
                    best_move = move

                alpha = max(alpha, value)
                if beta <= alpha:
                    break  # β-cutoff

            return value, best_move

        # --------------------------------------------------------
        # MIN (O)
        # --------------------------------------------------------

        else:
            value = math.inf

            for move in moves:
                st2 = self.game.make_move(state, move, player)

                child_val, _ = self._alphabeta(
                    canonical(st2),
                    self.game.get_opponent(player),
                    True,               # now maximizing
                    depth - 1,
                    alpha,
                    beta
                )

                if child_val < value:
                    value = child_val
                    best_move = move

                beta = min(beta, value)
                if beta <= alpha:
                    break  # α-cutoff

            return value, best_move
```

The key contains the board, player, maximizing flag, depth, alpha, and beta. Reusing a result for the same window is safe here. Simplifying the key to the board alone would require distinguishing exact values from lower and upper bounds. The cache is cleared at each public `select_move` call, so results do not carry across different game objects. The remaining-depth parameter is 9 at the root, enough for full Tic-Tac-Toe search; a genuinely depth-limited version would require a useful evaluation of nonterminal positions.

## Supplementary Alpha-Beta Video

# An error occurred.

Unable to execute JavaScript.

[Sebastian Lague](https://sebastian.itch.io). The alpha-beta segment from **6 min 21 s to 8 min 10 s** revisits pruning and move order.

## Another View of Alpha-Beta

[![](../../assets/images/alpha_beta_rn-5_7.png)](../../assets/images/alpha_beta_rn-5_7.png)

([Russell and Norvig 2020, fig. 5.7](#ref-Russell:2020aa)). Identify a cutoff at a MAX node and one at a MIN node, and state the ancestor’s alternative in each case.

## Further Alpha-Beta Experiments

- Change only the legal-move order, then compare values and recursive-call counts from the same starting positions.
- Implement [Connect Four](https://en.wikipedia.org/wiki/Connect_Four), then compare minimax and alpha-beta at the same depth with the same evaluation function.
- Keep head-to-head outcomes separate from search-work comparisons. Swapping X and O changes which positions the algorithms examine.

------------------------------------------------------------------------

Marcel **Turcotte**

School of Electrical Engineering and **Computer Science** (EE**CS**)

University of Ottawa
