# Member A: Search and Turn Management

- `student_agent(alpha-beta).py`: Iterative Deepening Alpha-Beta, root/internal Move Ordering, and early-exit terminal checks. Uses Member B's evaluation from `7949b00` without changing its weights.
- `student_agent(MCTS).py`: UCT, immediate-win/defense filtering, and tactical greedy Rollout Policy. Only completed simulations update statistics; it does not use the evaluation function.
- Both use a 0.25-second safety margin, legal fallback, and the official 100-ply cap. Rule and framework files are unchanged.
- Sources: COMP 424 L6-L8, L19's UCB/UCT connection, and the supplied greedy-agent example. No additional search or learning algorithms.

Run from the repository root:

```bash
python validate_submission.py "student_agent(alpha-beta).py"
python validate_submission.py "student_agent(MCTS).py"
python simulator.py --player_1 "student_agent(alpha-beta).py" --player_2 "student_agent(MCTS).py" --autoplay --autoplay_runs 2 --strict --seed 42
```

Verified with Python 3.11.15 / NumPy 1.26.4: 14 regression tests, six old-MCTS failure positions, and both validators passed (4/4 wins each against random, zero strikes).
Against Member B's Depth-2 baseline (`7949b00`), seed 45 with swapped seats: Alpha-Beta W0/D2/L0; MCTS W0/D0/L2. No timeouts or illegal moves. Prefer Alpha-Beta for now; two games do not establish a win rate.
The experimental filenames produce a validator naming warning; rename the selected final version to `student_agent.py` for submission. Quote filenames in shell commands because they contain parentheses.
These are Member A experiments. Keep the original `agents/student_agent.py`; submit only the selected final agent and `authors.yaml`.
