import time

from agents.agent import Agent
from constants import (ALLOW_MOVES, BOARD_SIZE, EMPTY, MAX_PLIES, NUM_SIZES,
                       OBSTACLE, STEP_TIME_LIMIT, WIN_LENGTH)
from helpers import LINES, copy_state, execute_move, get_valid_moves, has_line, top_view
from store import register_agent


class _SearchTimeout(Exception):
    pass


@register_agent("student_agent")
class StudentAgent(Agent):
    TIME_MARGIN = 0.25
    MAX_DEPTH = MAX_PLIES
    WIN_SCORE = 1000
    LINE_WEIGHTS = (0, 1, 4, 12, 12)
    REVEAL_WEIGHTS = (0.0, 0.0, 0.1, 0.5, 2.0)
    ORDER_MIN_DEPTH = 2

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
        self.stats = {"completed_depth": 0, "nodes": 0, "cutoffs": 0, "ordered_nodes": 0,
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
        best_move = moves[0]
        best_score = float("-inf")
        for move, child_board, child_reserves in self._children(
            board, reserves, player, ply, player, depth, moves, preferred_move, deadline
        ):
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
        for move, child_board, child_reserves in self._children(
            board, reserves, to_move, ply, perspective, depth, moves, None, deadline
        ):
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

    def _children(self, board, reserves, to_move, ply, perspective, depth,
                  moves, preferred_move, deadline):
        if depth < self.ORDER_MIN_DEPTH and preferred_move is None:
            for move in moves:
                self._check_time(deadline)
                child_board, child_reserves = copy_state(board, reserves)
                execute_move(child_board, child_reserves, to_move, move)
                yield move, child_board, child_reserves
            return

        self.stats["ordered_nodes"] = self.stats.get("ordered_nodes", 0) + 1
        candidates = []
        sign = 1 if to_move == perspective else -1
        for move in moves:
            self._check_time(deadline)
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board, child_reserves, to_move, move)
            score = self._terminal_score(child_board, child_reserves, 3 - to_move,
                                         ply + 1, perspective)
            if score is None:
                score = self._evaluate(child_board, child_reserves, perspective)
            candidates.append((move == preferred_move, sign * score,
                               move, child_board, child_reserves))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, move, child_board, child_reserves in candidates:
            yield move, child_board, child_reserves

    def _terminal_score(self, board, reserves, to_move, ply, perspective):
        owners, sizes = top_view(board)
        last_mover = 3 - to_move
        # The last mover's opponent has priority when both players have a line.
        if has_line(owners, to_move):
            winner = to_move
        elif has_line(owners, last_mover):
            winner = last_mover
        elif ply >= MAX_PLIES:
            return 0
        elif self._has_move(reserves, to_move, owners, sizes):
            return None
        elif ALLOW_MOVES:
            winner = last_mover
        elif not self._has_move(reserves, last_mover, owners, sizes):
            return 0
        else:
            return None
        return self.WIN_SCORE if winner == perspective else -self.WIN_SCORE

    def _has_move(self, reserves, player, owners, sizes):
        largest = -1
        for size in range(NUM_SIZES - 1, -1, -1):
            if reserves[player, size] > 0:
                largest = size
                break
        own, top_sizes = owners.tolist(), sizes.tolist()
        if ALLOW_MOVES:
            for row in range(BOARD_SIZE):
                for col in range(BOARD_SIZE):
                    if own[row][col] == player:
                        largest = max(largest, top_sizes[row][col])
        # A source cannot be its own destination because their sizes are equal.
        return any(own[row][col] != OBSTACLE and top_sizes[row][col] < largest
                   for row in range(BOARD_SIZE) for col in range(BOARD_SIZE))

    def _evaluate(self, board, reserves, perspective):
        owners, sizes = top_view(board)
        opponent = 3 - perspective
        score = 0
        reveal_threats = {}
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

            if not ALLOW_MOVES:
                continue
            # Lifting the only opposing top piece must leave this line with
            # revealed-player pieces and empty cells only.
            for revealed, count, blockers in ((perspective, own_count, opponent_count),
                                               (opponent, opponent_count, own_count)):
                if blockers != 1 or count < 1:
                    continue
                index = cells.index(3 - revealed)
                row, col = line[index]
                for size in range(int(sizes[row, col]) - 1, -1, -1):
                    underneath = int(board[row, col, size])
                    if underneath == EMPTY:
                        continue
                    # Only the immediately exposed piece counts; never lift
                    # multiple pieces or look through another occupied layer.
                    if underneath == revealed:
                        weight = self.REVEAL_WEIGHTS[count + 1]
                        reveal_threats[row, col] = max(reveal_threats.get((row, col), 0.0), weight)
                    break
        for (row, col), weight in reveal_threats.items():
            score += -weight if owners[row, col] == perspective else weight
        return score

    def _check_time(self, deadline):
        if time.perf_counter() >= deadline:
            raise _SearchTimeout
