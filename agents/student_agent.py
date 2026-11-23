"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, LINES, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time


class _SearchTimeout(Exception):
    """Stop a search that is about to run out of time."""


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    SEARCH_DEPTH = 2
    TIME_MARGIN = 0.25
    WIN_SCORE = 1000
    LINE_WEIGHTS = (0, 1, 4, 12, 12)

    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.turns_played = 0

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        deadline = start + STEP_TIME_LIMIT - self.TIME_MARGIN
        # Under tournament rules there are no passes, so we can count the real ply.
        ply = 2 * self.turns_played + player - 1
        self.turns_played += 1

        moves = get_valid_moves(board, reserves, player)
        best_move = moves[0]  # The referee calls step only when a legal move exists.
        best_score = float("-inf")

        for move in moves:
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board, child_reserves, player, move)
            try:
                score = self._search(
                    child_board, child_reserves, opponent, ply + 1, player,
                    self.SEARCH_DEPTH - 1, best_score, float("inf"), deadline,
                )
            except _SearchTimeout:
                break
            if score > best_score:
                best_score = score
                best_move = move
            if best_score == self.WIN_SCORE:
                break
        return best_move

    def _search(self, board, reserves, to_move, ply, perspective, depth, alpha, beta, deadline):
        """Score a position using depth-limited minimax with alpha-beta pruning."""
        if time.perf_counter() >= deadline:
            raise _SearchTimeout

        terminal = self._terminal_score(board, reserves, to_move, ply, perspective)
        if terminal is not None:
            return terminal
        if depth == 0:
            return self._evaluate(board, reserves, perspective)

        maximizing = to_move == perspective
        best = float("-inf") if maximizing else float("inf")
        next_player = 3 - to_move
        moves = get_valid_moves(board, reserves, to_move)
        if not moves:
            # A nonterminal position with no legal move requires a pass.
            return self._search(
                board, reserves, next_player, ply + 1, perspective,
                depth - 1, alpha, beta, deadline,
            )

        for move in moves:
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board, child_reserves, to_move, move)
            score = self._search(
                child_board, child_reserves, next_player, ply + 1, perspective,
                depth - 1, alpha, beta, deadline,
            )
            if maximizing:
                best = max(best, score)
                alpha = max(alpha, best)
            else:
                best = min(best, score)
                beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    def _evaluate(self, board, reserves, perspective):
        """Score nonterminal lines from the perspective of the root player."""
        owners, _ = top_view(board)
        opponent = 3 - perspective
        score = 0
        for line in LINES[WIN_LENGTH]:
            cells = [int(owners[row, col]) for row, col in line]
            if OBSTACLE in cells:
                continue
            own_count = cells.count(perspective)
            opponent_count = cells.count(opponent)
            if not opponent_count:
                score += self.LINE_WEIGHTS[own_count]
            elif not own_count:
                score -= self.LINE_WEIGHTS[opponent_count]
        return score

    def _terminal_score(self, board, reserves, to_move, ply, perspective):
        """Return an exact result, or None if the position can continue."""
        is_over, winner, _ = check_endgame(board, reserves, to_move, ply)
        if not is_over:
            return None
        if winner == 0:
            return 0
        return self.WIN_SCORE if winner == perspective else -self.WIN_SCORE
