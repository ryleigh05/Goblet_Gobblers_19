import math
import time

import numpy as np

from agents.agent import Agent
from constants import ALLOW_MOVES, MAX_PLIES, STEP_TIME_LIMIT, WIN_LENGTH
from helpers import (LINES, check_winner, copy_state, execute_move,
                     get_valid_moves, top_view)
from store import register_agent


class _SearchTimeout(Exception):
    pass


def _position(board, reserves, to_move, ply):
    winner = check_winner(board, 3 - to_move)
    if winner:
        return True, winner, []
    if ply >= MAX_PLIES:
        return True, 0, []
    moves = get_valid_moves(board, reserves, to_move)
    if not moves:
        if ALLOW_MOVES:
            return True, 3 - to_move, []
        if not get_valid_moves(board, reserves, 3 - to_move):
            return True, 0, []
    return False, 0, moves


class _Node:
    __slots__ = ("board", "reserves", "to_move", "ply", "move", "children",
                 "untried", "visits", "total", "terminal", "winner")

    def __init__(self, board, reserves, to_move, ply, move=None):
        self.board = board
        self.reserves = reserves
        self.to_move = to_move
        self.ply = ply
        self.move = move
        self.children = []
        self.visits = 0
        self.total = 0.0
        self.terminal, self.winner, self.untried = _position(board, reserves, to_move, ply)
        if not self.terminal and not self.untried:
            self.untried = [None]


@register_agent("student_agent")
class StudentAgent(Agent):
    TIME_MARGIN = 0.25
    EXPLORATION = 1.4142135623730951
    RANDOM_SEED = 0
    HEURISTIC_ROLLOUT = True

    def __init__(self):
        super().__init__()
        self.name = "MCTSAgent"
        self.turns_played = 0
        self.rng = np.random.default_rng(self.RANDOM_SEED)
        self.stats = {}

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        deadline = start + STEP_TIME_LIMIT - self.TIME_MARGIN
        # Tournament turns alternate without passes.
        ply = 2 * self.turns_played + player - 1
        self.turns_played += 1
        self.stats = {"simulations": 0, "nodes": 0, "root_visits": 0,
                      "safe_moves": 0, "tactical_rollouts": 0, "elapsed": 0.0}
        moves = get_valid_moves(board, reserves, player)
        fallback = moves[0]
        root = None

        try:
            safe = []
            for move, winning in self._safe_moves(board, reserves, player, ply, moves, deadline):
                if winning:
                    return move
                safe.append(move)
                fallback = safe[0]
                self.stats["safe_moves"] = len(safe)
            if not safe:
                return fallback
            if len(safe) == 1:
                return safe[0]

            self._check_time(deadline)
            root = _Node(board, reserves, player, ply)
            root.untried = safe
            self.stats["nodes"] = 1
            while True:
                self._check_time(deadline)
                node = root
                path = [node]

                while not node.terminal and not node.untried:
                    self._check_time(deadline)
                    node = self._select_child(node, player)
                    path.append(node)

                if not node.terminal and node.untried:
                    self._check_time(deadline)
                    index = int(self.rng.integers(len(node.untried)))
                    move = node.untried.pop(index)
                    child_board, child_reserves = copy_state(node.board, node.reserves)
                    if move is not None:
                        execute_move(child_board, child_reserves, node.to_move, move)
                    child = _Node(child_board, child_reserves, 3 - node.to_move,
                                  node.ply + 1, move)
                    node.children.append(child)
                    node = child
                    path.append(node)
                    self.stats["nodes"] += 1

                reward = self._rollout(node, player, deadline)
                self._backpropagate(path, reward)
                self.stats["simulations"] += 1
        except _SearchTimeout:
            pass
        finally:
            self.stats["elapsed"] = time.perf_counter() - start
            if root is not None:
                self.stats["root_visits"] = root.visits

        visited = [] if root is None else [child for child in root.children if child.visits]
        if not visited:
            return fallback
        best = max(visited, key=lambda child: (child.visits, child.total / child.visits))
        return best.move

    def _select_child(self, node, perspective):
        for child in node.children:
            if child.visits == 0:
                return child
        log_visits = math.log(max(1, node.visits))
        # Values use the root player's perspective; opponents prefer lower values.
        sign = 1 if node.to_move == perspective else -1
        return max(
            node.children,
            key=lambda child: sign * child.total / child.visits
            + self.EXPLORATION * math.sqrt(log_visits / child.visits),
        )

    def _rollout(self, node, perspective, deadline):
        board, reserves = copy_state(node.board, node.reserves)
        to_move, ply = node.to_move, node.ply
        terminal, winner = node.terminal, node.winner
        moves = [] if terminal else get_valid_moves(board, reserves, to_move)
        while not terminal:
            self._check_time(deadline)
            if moves:
                move = self._rollout_move(board, reserves, to_move, ply, moves, deadline)
                execute_move(board, reserves, to_move, move)
            to_move = 3 - to_move
            ply += 1
            terminal, winner, moves = _position(board, reserves, to_move, ply)
        self._check_time(deadline)
        if winner == 0:
            return 0.0
        return 1.0 if winner == perspective else -1.0

    def _safe_moves(self, board, reserves, player, ply, moves, deadline):
        opponent = 3 - player
        candidates = []
        # This is the immediate-win and defense check used by the project greedy agent.
        for move in moves:
            self._check_time(deadline)
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board, child_reserves, player, move)
            winner = check_winner(child_board, player)
            if winner == player:
                yield move, True
                return
            if winner != opponent:
                candidates.append((move, child_board, child_reserves))

        for move, child_board, child_reserves in candidates:
            self._check_time(deadline)
            if ply + 1 >= MAX_PLIES:
                yield move, False
                continue
            replies = get_valid_moves(child_board, child_reserves, opponent)
            if not replies and ALLOW_MOVES:
                yield move, True
                return
            unsafe = False
            for reply in replies:
                self._check_time(deadline)
                reply_board, reply_reserves = copy_state(child_board, child_reserves)
                execute_move(reply_board, reply_reserves, opponent, reply)
                if check_winner(reply_board, opponent) == opponent:
                    unsafe = True
                    break
            if not unsafe:
                yield move, False

    def _rollout_move(self, board, reserves, player, ply, moves, deadline):
        if self.HEURISTIC_ROLLOUT:
            owners, _ = top_view(board)
            tactical = any(
                sum(owners[row, col] == side for row, col in line) == WIN_LENGTH - 1
                for line in LINES[WIN_LENGTH] for side in (1, 2)
            )
            if tactical:
                self.stats["tactical_rollouts"] += 1
                ordered = list(moves)
                self.rng.shuffle(ordered)
                for move, _ in self._safe_moves(board, reserves, player, ply, ordered, deadline):
                    return move
        return moves[int(self.rng.integers(len(moves)))]

    def _backpropagate(self, path, reward):
        # Only completed simulations contribute to the statistics.
        for node in path:
            node.visits += 1
            node.total += reward

    def _check_time(self, deadline):
        if time.perf_counter() >= deadline:
            raise _SearchTimeout
