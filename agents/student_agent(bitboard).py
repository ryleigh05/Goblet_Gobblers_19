"""Iterative-deepening alpha-beta using packed board and reserve states."""

import time

from agents.agent import Agent
from constants import ALLOW_MOVES, BOARD_SIZE, MAX_PLIES, NUM_SIZES, OBSTACLE, STEP_TIME_LIMIT, WIN_LENGTH
from helpers import LINES, Move
from store import register_agent


# One bit per cell per layer, then two bits per reserve count.
CELL_COUNT = BOARD_SIZE * BOARD_SIZE
BOARD_MASK = (1 << CELL_COUNT) - 1
RESERVE_OFFSET = 2 * NUM_SIZES * CELL_COUNT
RESERVE_BITS = 2
RESERVE_MASK = (1 << (NUM_SIZES * RESERVE_BITS)) - 1


class _SearchTimeout(Exception):
    pass


def _pack(board, reserves):
    """Pack the six owner-size masks followed by the six reserve counts."""
    # Blocked cells stay fixed, so keep them outside the packed state.
    state = obstacle = 0
    for index, stack in enumerate(board.reshape(CELL_COUNT, NUM_SIZES).tolist()):
        if stack[0] == OBSTACLE:
            obstacle |= 1 << index
            continue
        for size, owner in enumerate(stack):
            if owner:
                state |= 1 << (((owner - 1) * NUM_SIZES + size) * CELL_COUNT + index)
    # The referee uses players 1 and 2. The packed state uses 0 and 1.
    for player in (0, 1):
        for size, count in enumerate(reserves[player + 1].tolist()):
            state |= count << (RESERVE_OFFSET + (player * NUM_SIZES + size) * RESERVE_BITS)
    return state, obstacle


def _reserve(state, player):
    return (state >> (RESERVE_OFFSET + player * NUM_SIZES * RESERVE_BITS)) & RESERVE_MASK


def _view(state):
    """Return size-specific masks of the visible pieces for each player."""
    small_a = state & BOARD_MASK
    medium_a = (state >> CELL_COUNT) & BOARD_MASK
    large_a = (state >> (2 * CELL_COUNT)) & BOARD_MASK
    small_b = (state >> (3 * CELL_COUNT)) & BOARD_MASK
    medium_b = (state >> (4 * CELL_COUNT)) & BOARD_MASK
    large_b = (state >> (5 * CELL_COUNT)) & BOARD_MASK
    # Hide pieces covered by larger pieces of either player.
    no_large = ~(large_a | large_b)
    only_smaller = no_large & ~(medium_a | medium_b)
    return ((small_a & only_smaller, medium_a & no_large, large_a),
            (small_b & only_smaller, medium_b & no_large, large_b))


def _destinations(view, free):
    # A piece can land on an empty cell or cover a strictly smaller piece.
    large = free & ~(view[0][2] | view[1][2])
    medium = large & ~(view[0][1] | view[1][1])
    small = medium & ~(view[0][0] | view[1][0])
    return small, medium, large


def _moves(state, player, view, destinations):
    """Yield source bit, destination bit and size in referee order."""
    # A zero source marks a reserve placement.
    reserve = _reserve(state, player)
    for size, possible in enumerate(destinations):
        if not (reserve & (3 << (size * RESERVE_BITS))):
            continue
        while possible:
            # Take the lowest set bit to keep row-major order.
            target = possible & -possible
            possible ^= target
            yield 0, target, size
    if not ALLOW_MOVES:
        return
    # Only the top piece of each stack is available to move.
    small, medium, large = view[player]
    sources = small | medium | large
    while sources:
        source = sources & -sources
        sources ^= source
        size = 2 if source & large else 1 if source & medium else 0
        # The source has this size on top, so it is already outside the target mask.
        possible = destinations[size]
        while possible:
            target = possible & -possible
            possible ^= target
            yield source, target, size


def _apply(state, player, move):
    source, target, size = move
    layer = player * NUM_SIZES + size
    # XOR clears the source and sets the destination in the same layer.
    child = state ^ ((source | target) << (layer * CELL_COUNT))
    if not source:
        # A placement spends one piece from the reserve for this size.
        child -= 1 << (RESERVE_OFFSET + layer * RESERVE_BITS)
    return child


def _to_move(move):
    source, target, size = move
    # Convert bit positions back to the referee's row and column.
    start = divmod(source.bit_length() - 1, BOARD_SIZE) if source else None
    return Move(start, divmod(target.bit_length() - 1, BOARD_SIZE), size)


@register_agent("student_agent")
class StudentAgent(Agent):
    TIME_MARGIN = 0.25
    MAX_DEPTH = MAX_PLIES
    WIN_SCORE = 10000
    # Cap the transposition table to keep memory use predictable.
    TABLE_LIMIT = 32768
    LINE_WEIGHTS = (0, 10, 40, 120, 120)
    REVEAL_WEIGHTS = (0, 0, 1, 5, 20)
    SECURE_WEIGHTS = (0, 2, 5, 10, 0)
    COVER_WEIGHTS = (0, 2, 15, 75, 0)
    RESERVE_WEIGHTS = (0, 3, 9)

    def __init__(self):
        super().__init__()
        self.name = "PackedAlphaBeta"
        self.turns_played = 0
        self.position_visits = {}
        self.stats = {}
        self._table = {}
        self._all_lines = tuple(
            sum(1 << (row * BOARD_SIZE + col) for row, col in line)
            for line in LINES[WIN_LENGTH]
        )
        self._lines = self._all_lines
        self._free = BOARD_MASK

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        # Setup and all search depths share this deadline.
        deadline = start + STEP_TIME_LIMIT - self.TIME_MARGIN
        ply = 2 * self.turns_played + player - 1
        self.turns_played += 1
        self.stats = {"completed_depth": 0, "nodes": 0, "score": None}
        # Drop cached search scores each turn. Keep visits from actual play.
        self._table.clear()
        state, obstacle = _pack(board, reserves)
        self._set_obstacle(obstacle)
        side = player - 1
        key = (state, side)
        self.position_visits[key] = self.position_visits.get(key, 0) + 1
        repeated = self.position_visits[key] > 1
        view = _view(state)
        moves = list(_moves(state, side, view, _destinations(view, self._free)))
        # Keep a legal fallback until a full depth finishes.
        best_move = moves[0]
        try:
            root_options = self._root_options(state, side, ply, moves, deadline)
            preferred = None
            for depth in range(1, min(self.MAX_DEPTH, MAX_PLIES - ply) + 1):
                best_move, score = self._search_root(
                    root_options, side, ply, depth, preferred, repeated, deadline,
                )
                preferred = best_move
                self.stats["completed_depth"] = depth
                self.stats["score"] = score
                if score == self.WIN_SCORE:
                    break
        except _SearchTimeout:
            pass
        key = (_apply(state, side, best_move), 1 - side)
        self.position_visits[key] = self.position_visits.get(key, 0) + 1
        self.stats["elapsed"] = time.perf_counter() - start
        return _to_move(best_move)

    def _set_obstacle(self, obstacle):
        self._free = BOARD_MASK & ~obstacle
        # A line through a blocked cell can never win.
        self._lines = tuple(line for line in self._all_lines if not line & obstacle)

    def _root_options(self, state, side, ply, moves, deadline):
        # Build each root child once and reuse it at every depth.
        options = []
        for move in moves:
            self._check_time(deadline)
            child = _apply(state, side, move)
            view = _view(child)
            terminal, visible = self._terminal(child, 1 - side, ply + 1, side, view)
            estimate = terminal if terminal is not None else self._evaluate(child, side, view, visible)
            visits = self.position_visits.get((child, 1 - side), 0)
            options.append((move, child, view, terminal, estimate, visits))
        return options

    def _search_root(self, options, side, ply, depth, preferred, repeated, deadline):
        # At repeated roots, try less-visited children first to break score ties.
        # Use the last completed depth's best move when visit counts tie.
        ordered = sorted(options, key=lambda entry: (
            -entry[5] if repeated else 0, entry[0] == preferred, entry[4]
        ), reverse=True)
        alpha = float("-inf")
        best_move = ordered[0][0]
        for move, child, view, terminal, estimate, _ in ordered:
            value = self._search(
                child, 1 - side, ply + 1, side, depth - 1, alpha, float("inf"),
                deadline, view, terminal, estimate,
            )
            if value > alpha:
                alpha, best_move = value, move
            if alpha == self.WIN_SCORE:
                break
        return best_move, alpha

    def _search(self, state, player, ply, perspective, depth, alpha, beta, deadline,
                view, terminal, estimate):
        self._check_time(deadline)
        self.stats["nodes"] += 1
        if terminal is not None:
            return terminal
        if depth == 0:
            return self._evaluate(state, perspective, view) if estimate is None else estimate

        # Ply affects draws at the move cap. Depth affects the search horizon.
        key = (state, player, ply, depth)
        entry = self._table.get(key)
        if entry is not None:
            lower, upper = entry
            # An exact score is reusable. A bound needs to close the window.
            if lower == upper or lower >= beta:
                return lower
            if upper <= alpha:
                return upper

        moves = list(_moves(state, player, view, _destinations(view, self._free)))
        opponent = 1 - player
        if not moves:
            # In placement-only games, a player with no move can pass.
            value, _ = self._terminal(state, opponent, ply + 1, perspective, view)
            return self._search(state, opponent, ply + 1, perspective, depth - 1,
                                alpha, beta, deadline, view, value, None)
        maximizing = player == perspective
        alpha_start, beta_start = alpha, beta
        best = float("-inf") if maximizing else float("inf")
        for child, child_view, value, estimate in self._children(
            state, player, ply, perspective, depth, moves, maximizing, deadline,
        ):
            score = self._search(
                child, opponent, ply + 1, perspective, depth - 1, alpha, beta,
                deadline, child_view, value, estimate,
            )
            if maximizing:
                best = max(best, score)
                alpha = max(alpha, best)
            else:
                best = min(best, score)
                beta = min(beta, best)
            if alpha >= beta:
                break
        if entry is not None or len(self._table) < self.TABLE_LIMIT:
            lower, upper = entry if entry is not None else (-float("inf"), float("inf"))
            # A fail-low or fail-high gives a bound on the score.
            if best <= alpha_start:
                upper = min(upper, best)
            elif best >= beta_start:
                lower = max(lower, best)
            else:
                lower = upper = best
            self._table[key] = (lower, upper)
        return best

    def _children(self, state, player, ply, perspective, depth, moves, maximizing, deadline):
        scored = []
        for move in moves:
            self._check_time(deadline)
            child = _apply(state, player, move)
            view = _view(child)
            terminal, visible = self._terminal(child, 1 - player, ply + 1, perspective, view)
            estimate = self._evaluate(child, perspective, view, visible) if terminal is None else terminal
            entry = (child, view, terminal, estimate)
            if depth == 1:
                # A cutoff can skip scoring the remaining children.
                yield entry
            else:
                scored.append(entry)
        if scored:
            # At deeper nodes, try promising children first for earlier cutoffs.
            scored.sort(key=lambda entry: entry[3], reverse=maximizing)
            yield from scored

    @staticmethod
    def _has_move(state, player, view, destinations):
        reserve = _reserve(state, player)
        return any(targets and ((ALLOW_MOVES and view[player][size])
                                or (reserve & (3 << (size * RESERVE_BITS))))
                   for size, targets in enumerate(destinations))

    def _terminal(self, state, player, ply, perspective, view):
        visible = tuple(small | medium | large for small, medium, large in view)
        opponent = 1 - player
        # Check the next player first in case the move uncovered their line.
        if any(visible[player] & line == line for line in self._lines):
            winner = player
        elif any(visible[opponent] & line == line for line in self._lines):
            winner = opponent
        # A winning line on the last move still takes priority over the cap.
        elif ply >= MAX_PLIES:
            return 0, visible
        else:
            targets = _destinations(view, self._free)
            if self._has_move(state, player, view, targets):
                return None, visible
            if ALLOW_MOVES:
                winner = opponent
            elif self._has_move(state, opponent, view, targets):
                return None, visible
            else:
                return 0, visible
        return (self.WIN_SCORE if winner == perspective else -self.WIN_SCORE), visible

    def _evaluate(self, state, perspective, view, visible=None):
        if visible is None:
            visible = tuple(small | medium | large for small, medium, large in view)
        reserves = (_reserve(state, 0), _reserve(state, 1))
        coverers = []
        secure = [0, 0]
        for player, reserve in enumerate(reserves):
            small, medium, large = view[player] if ALLOW_MOVES else (0, 0, 0)
            # A reserve piece counts as a possible source outside any line.
            large = -1 if reserve & 48 else large
            medium_or_larger = -1 if reserve & 12 else medium | large
            any_size = -1 if reserve & 3 else small | medium_or_larger
            coverers.append((any_size, medium_or_larger, large))
            opposing_small, opposing_medium, opposing_large = view[1 - player]
            # A piece is secure if the other side has no larger piece available.
            secure[1 - player] = (opposing_large
                                  | (opposing_small if not medium_or_larger else 0)
                                  | (opposing_medium if not large else 0))

        scores = [0, 0]
        reveal = {}
        layers = (state & BOARD_MASK, (state >> CELL_COUNT) & BOARD_MASK,
                  (state >> (3 * CELL_COUNT)) & BOARD_MASK, (state >> (4 * CELL_COUNT)) & BOARD_MASK)
        for line in self._lines:
            for player in (0, 1):
                other = 1 - player
                friendly = line & visible[player]
                count = friendly.bit_count()
                if not count:
                    continue
                blocker = line & visible[other]
                if not blocker:
                    value = self.LINE_WEIGHTS[count]
                    value += self.SECURE_WEIGHTS[count] * (friendly & secure[player]).bit_count()
                    # Discount a nearly complete line with no outside source.
                    if count == WIN_LENGTH - 1 and not (coverers[player][0] & ~line):
                        value //= 3
                    scores[player] += value
                    continue
                # Give partial credit to lines with just one coverable blocker.
                if blocker & (blocker - 1):
                    continue
                _, medium, large = view[other]
                size = 2 if blocker & large else 1 if blocker & medium else 0
                # Only count potential covers from outside the line.
                if size < 2 and coverers[player][size + 1] & ~line:
                    scores[player] += self.COVER_WEIGHTS[count]
                if ALLOW_MOVES and size:
                    own_under = layers[2 * player]
                    # A medium piece under a large blocker hides the small piece.
                    if size == 2 and blocker & (layers[1] | layers[3]):
                        own_under = layers[2 * player + 1]
                    if blocker & own_under:
                        # Keep only the strongest reveal bonus for each square.
                        reveal[blocker] = max(reveal.get(blocker, 0), self.REVEAL_WEIGHTS[count + 1])
        for blocker, weight in reveal.items():
            scores[0 if blocker & visible[1] else 1] += weight
        for player, reserve in enumerate(reserves):
            scores[player] += sum(weight * ((reserve >> (size * RESERVE_BITS)) & 3)
                                  for size, weight in enumerate(self.RESERVE_WEIGHTS))
        return scores[perspective] - scores[1 - perspective]

    @staticmethod
    def _check_time(deadline):
        if time.perf_counter() >= deadline:
            raise _SearchTimeout
