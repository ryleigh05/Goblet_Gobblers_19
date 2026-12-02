# Transposition table agent

The TT agent uses iterative deepening and alpha-beta search with a 1.90 s search budget per move. The table reuses scores and bounds for the same position and search depth. A separate cache shares static evaluations between move ordering and search. When the table fills up, deeper results can replace shallower ones. Both caches reset each turn.

Selected strict-mode results, with seats swapped for each seed:

- Greedy agent: 6 wins, 0 draws, 0 losses (seeds 5, 7, 12).
- Original Alpha-Beta: 1 win, 3 draws, 0 losses (retest on seeds 7 and 12).

Neither agent received a strike in these runs.
