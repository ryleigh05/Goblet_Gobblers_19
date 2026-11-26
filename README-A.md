# Member A: Search and Turn Management

- `student_agent(alpha-beta).py`: baseline Minimax and evaluation, extended with Alpha-Beta, Iterative Deepening, root Move Ordering, and timeout fallback.
- `student_agent(MCTS).py`: new MCTS search using the same framework helpers, UCT, random rollouts, and completed-simulation backpropagation. It does not use the baseline evaluation function.
- Both use a 0.25-second safety margin and return a legal fallback when needed.

Run from the repository root:

```bash
python validate_submission.py "student_agent(alpha-beta).py"
python validate_submission.py "student_agent(MCTS).py"
python simulator.py --player_1 "student_agent(alpha-beta).py" --player_2 "student_agent(MCTS).py" --autoplay --autoplay_runs 2 --strict --seed 42
```

Use Python 3.11 and NumPy 1.26.4 for grading. Local checks use Python 3.13.9 / NumPy 2.3.5, so runtime compatibility with the grading environment still needs verification.
The experimental filenames produce a validator naming warning; rename the selected final version to `student_agent.py` for submission. Quote filenames in shell commands because they contain parentheses.
The original `agents/student_agent.py` and framework files are unchanged.
