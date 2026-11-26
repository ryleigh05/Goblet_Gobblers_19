import time

from agents.agent import Agent
from constants import MAX_PLIES, OBSTACLE, STEP_TIME_LIMIT, WIN_LENGTH
from helpers import LINES, check_endgame, copy_state, execute_move, get_valid_moves, top_view
from store import register_agent


class _SearchTimeout(Exception):
    pass


@register_agent("student_agent")
class StudentAgent(Agent):
    TIME_MARGIN = 0.25
    MAX_DEPTH = MAX_PLIES
    WIN_SCORE = 1000
    LINE_WEIGHTS = (0, 1, 4, 12, 12)

    def __init__(self):
        super().__init__()
        self.name = "AlphaBetaAgent"
        self.turns_played = 0
        self.stats = {}

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        deadline = start + STEP_TIME_LIMIT - self.TIME_MARGIN
        # Tournament turns alternate without passes.
        ply = 2 * self.turns_played + player - 1
        self.turns_played += 1
        self.stats = {"completed_depth": 0, "nodes": 0, "cutoffs": 0,
                      "score": None, "elapsed": 0.0}

        moves = get_valid_moves(board, reserves, player)
        best_move = moves[0]
        preferred_move = None
        try:
            for depth in range(1, min(self.MAX_DEPTH, MAX_PLIES - ply) + 1):
                move, score = self._search_root(
                    board, reserves, player, opponent, ply, depth,
                    moves, preferred_move, deadline,
                )
                # Commit only a completed depth, keeping the previous result on timeout.
                best_move = preferred_move = move
                self.stats["completed_depth"] = depth
                self.stats["score"] = score
                if score == self.WIN_SCORE:
                    break
        except _SearchTimeout:
            pass
        finally:
            self.stats["elapsed"] = time.perf_counter() - start
        return best_move

    def _search_root(self, board, reserves, player, opponent, ply, depth,
                     moves, preferred_move, deadline):
        self._check_time(deadline)
        ordered_moves = moves
        if preferred_move is not None:
            ordered_moves = [preferred_move] + [m for m in moves if m != preferred_move]

        best_move = ordered_moves[0]
        best_score = float("-inf")
        for move in ordered_moves:
            self._check_time(deadline)
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board, child_reserves, player, move)
            score = self._search(
                child_board, child_reserves, opponent, ply + 1, player,
                depth - 1, best_score, float("inf"), deadline,
            )
            if score > best_score:
                best_move, best_score = move, score
            if best_score == self.WIN_SCORE:
                break
        return best_move, best_score

    def _search(self, board, reserves, to_move, ply, perspective, depth,
                alpha, beta, deadline):
        self._check_time(deadline)
        self.stats["nodes"] += 1
        terminal = self._terminal_score(board, reserves, to_move, ply, perspective)
        if terminal is not None:
            return terminal
        if depth == 0:
            return self._evaluate(board, reserves, perspective)

        next_player = 3 - to_move
        moves = get_valid_moves(board, reserves, to_move)
        if not moves:
            return self._search(
                board, reserves, next_player, ply + 1, perspective,
                depth - 1, alpha, beta, deadline,
            )

        maximizing = to_move == perspective
        best = float("-inf") if maximizing else float("inf")
        for move in moves:
            self._check_time(deadline)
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
                self.stats["cutoffs"] += 1
                break
        return best

    def _terminal_score(self, board, reserves, to_move, ply, perspective):
        is_over, winner, _ = check_endgame(board, reserves, to_move, ply)
        if not is_over:
            return None
        if winner == 0:
            return 0
        return self.WIN_SCORE if winner == perspective else -self.WIN_SCORE

    def _evaluate(self, board, reserves, perspective):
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

    def _check_time(self, deadline):
        if time.perf_counter() >= deadline:
            raise _SearchTimeout
