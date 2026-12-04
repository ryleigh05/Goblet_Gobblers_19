"""Iterative-deepening alpha-beta with packed states and tactical leaf search."""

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


def _lower_layers(state):
    return (state & BOARD_MASK, (state >> CELL_COUNT) & BOARD_MASK,
            (state >> (3 * CELL_COUNT)) & BOARD_MASK, (state >> (4 * CELL_COUNT)) & BOARD_MASK)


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
    THREAT_WEIGHTS = (0, 140, 400, 550)
    DEVELOPMENT_BONUS = 18

    def __init__(self):
        super().__init__()
        self.name = "PackedAlphaBetaTacticsV4"
        self.turns_played = 0
        self.position_visits = {}
        self._root_actions = {}
        self._recent_moves = []
        self._table = {}
        self._leaf_table = {}
        self._move_hints = {}
        self._all_lines = tuple(
            sum(1 << (row * BOARD_SIZE + col) for row, col in line)
            for line in LINES[WIN_LENGTH]
        )
        self._lines = self._all_lines
        self._free = BOARD_MASK

    def step(self, board, reserves, player, opponent):
        # Setup and all search depths share this deadline.
        deadline = time.perf_counter() + (STEP_TIME_LIMIT - self.TIME_MARGIN)
        ply = 2 * self.turns_played + player - 1
        self.turns_played += 1
        depth_limit = min(self.MAX_DEPTH, MAX_PLIES - ply)
        # Drop cached search scores each turn. Keep visits from actual play.
        self._table.clear()
        self._leaf_table.clear()
        self._move_hints.clear()

        state, obstacle = _pack(board, reserves)
        self._set_obstacle(obstacle)
        side = player - 1
        key = (state, side)
        self.position_visits[key] = self.position_visits.get(key, 0) + 1
        prior_actions = self._root_actions.setdefault(key, {})
        view = _view(state)
        moves = list(_moves(state, side, view, _destinations(view, self._free)))
        # Keep a legal fallback until a full depth finishes.
        best_move = moves[0]
        try:
            root_options = self._root_options(state, side, ply, moves, prior_actions, deadline)
            preferred = None
            for depth in range(1, depth_limit + 1):
                best_move, score = self._search_root(
                    root_options, side, ply, depth, preferred, deadline,
                )
                preferred = best_move
                if score > 0 and self._is_proven(score):
                    break
        except _SearchTimeout:
            # Use the best move from the last completed depth or the legal fallback.
            pass

        child_key = (_apply(state, side, best_move), 1 - side)
        self.position_visits[child_key] = self.position_visits.get(child_key, 0) + 1
        prior_actions[best_move] = prior_actions.get(best_move, 0) + 1
        self._recent_moves.append(best_move)
        if len(self._recent_moves) > 8:
            del self._recent_moves[0]
        return _to_move(best_move)

    def _set_obstacle(self, obstacle):
        self._free = BOARD_MASK & ~obstacle
        # A line through a blocked cell can never win.
        self._lines = tuple(line for line in self._all_lines if not line & obstacle)

    def _root_options(self, state, side, ply, moves, prior_actions, deadline):
        # Build each root child once and reuse it at every depth.
        options = []
        for move in moves:
            self._check_time(deadline)
            child = _apply(state, side, move)
            info = self._inspect_child(child, 1 - side, ply + 1, side)
            visits = self.position_visits.get((child, 1 - side), 0)
            penalty = self._repetition_penalty(move, visits, prior_actions.get(move, 0))
            options.append((move, child, info, penalty))
        return options

    def _repetition_penalty(self, move, child_visits, action_uses):
        # A repeated action already contributes to child_visits. Apply the stronger
        # penalty for that case without counting the same visit twice.
        penalty = min(220, 65 * action_uses + 20 * max(0, child_visits - action_uses))
        source, target, size = move
        if source:
            reverse = (target, source, size)
            for age, previous in enumerate(reversed(self._recent_moves)):
                if previous == reverse:
                    penalty += 24 if age == 0 else 10
                    break
        return penalty

    def _is_proven(self, score):
        return abs(score) >= self.WIN_SCORE - MAX_PLIES

    def _search_root(self, options, side, ply, depth, preferred, deadline):
        ordered = sorted(options, key=lambda entry: (
            entry[2][1] == self.WIN_SCORE - ply - 1, entry[0] == preferred,
            entry[2][3] - entry[3],
        ), reverse=True)
        alpha = float("-inf")
        best_move = ordered[0][0]
        for move, child, info, penalty in ordered:
            raw = self._search(
                child, 1 - side, ply + 1, side, depth - 1, alpha, float("inf"),
                deadline, info,
            )
            score = raw if self._is_proven(raw) else raw - penalty
            if score > alpha:
                alpha, best_move = score, move
            if alpha == self.WIN_SCORE - ply - 1:
                break
        return best_move, alpha

    def _search(self, state, player, ply, perspective, depth, alpha, beta, deadline, info=None):
        self._check_time(deadline)

        # Ply affects draws at the move cap. Depth affects the search horizon.
        position_key = (state, player, ply)
        key = (*position_key, depth)
        # Keep leaf entries from filling the space used by interior search bounds.
        table = self._table if depth else self._leaf_table
        entry = table.get(key)
        if entry is not None:
            lower, upper = entry
            # An exact score is reusable. A bound needs to close the window.
            if lower == upper or lower >= beta:
                return lower
            if upper <= alpha:
                return upper

        if info is None:
            view = _view(state)
            terminal, visible = self._terminal(state, player, ply, perspective, view)
            estimate = None
        else:
            view, terminal, visible, estimate = info
        if terminal is not None:
            return terminal
        if depth == 0:
            winning, pins = self._threats(state, view, visible)
            score = self._tactical_leaf(state, player, ply, perspective, view, winning, deadline)
            if score is None:
                if estimate is None:
                    estimate = self._evaluate(state, perspective, view, visible)
                score = estimate + self._tactical_bonus(view, winning, pins, perspective)
                score += self._development_bonus(state, player, ply, perspective, view, visible,
                                                 winning, pins)
            if len(table) < self.TABLE_LIMIT:
                table[key] = (score, score)
            return score

        opponent = 1 - player
        destinations = _destinations(view, self._free)
        if not ALLOW_MOVES and not self._has_move(state, player, view, destinations):
            # In placement-only games, a player with no move can pass.
            return self._search(state, opponent, ply + 1, perspective, depth - 1,
                                alpha, beta, deadline)
        maximizing = player == perspective
        alpha_start, beta_start = alpha, beta
        best = float("-inf") if maximizing else float("inf")
        best_move = None
        hint = self._move_hints.get(position_key)
        preferred = hint[1] if hint is not None else None
        for move, child, child_info in self._children(
            state, player, ply, perspective, depth, view, destinations, preferred, deadline,
        ):
            score = self._search(
                child, opponent, ply + 1, perspective, depth - 1, alpha, beta,
                deadline, child_info,
            )
            if maximizing:
                if score > best:
                    best, best_move = score, move
                alpha = max(alpha, best)
            else:
                if score < best:
                    best, best_move = score, move
                beta = min(beta, best)
            if alpha >= beta:
                break
        if (hint is None and len(self._move_hints) < self.TABLE_LIMIT) or (
            hint is not None and depth >= hint[0]
        ):
            self._move_hints[position_key] = (depth, best_move)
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

    def _inspect_child(self, child, player, ply, perspective):
        view = _view(child)
        terminal, visible = self._terminal(child, player, ply, perspective, view)
        estimate = terminal if terminal is not None else self._evaluate(child, perspective, view, visible)
        return view, terminal, visible, estimate

    def _children(self, state, player, ply, perspective, depth, view, destinations, preferred, deadline):
        if preferred is not None:
            # This hint came from the same packed position and side to move.
            # A cutoff here skips generation and static scoring of the other moves.
            yield preferred, _apply(state, player, preferred), None
        scored = []
        for move in _moves(state, player, view, destinations):
            if move == preferred:
                continue
            self._check_time(deadline)
            child = _apply(state, player, move)
            if depth == 1:
                yield move, child, None
            else:
                info = self._inspect_child(child, 1 - player, ply + 1, perspective)
                scored.append((move, child, info))
        if scored:
            scored.sort(key=lambda entry: entry[2][3], reverse=player == perspective)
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
        return self._win_score(winner, perspective, ply), visible

    def _win_score(self, winner, perspective, ply):
        return self.WIN_SCORE - ply if winner == perspective else -self.WIN_SCORE + ply

    def _threats(self, state, view, visible, *, reply_player=None):
        """Find winning destinations and moves constrained by a revealed line."""
        winning = [0, 0]
        pins = ({}, {})
        if reply_player is not None and visible[reply_player].bit_count() < WIN_LENGTH - 1:
            return winning, pins
        if max(visible[0].bit_count(), visible[1].bit_count()) < WIN_LENGTH - 1:
            return winning, pins

        small_a, medium_a, small_b, medium_b = _lower_layers(state)
        large = view[0][2] | view[1][2]
        medium = view[0][1] | view[1][1]
        small = view[0][0] | view[1][0]
        medium_under_large = large & (medium_a | medium_b)
        reveals_small = medium | (large & ~medium_under_large)
        reveals = ((small_a & reveals_small) | (medium_a & large),
                   (small_b & reveals_small) | (medium_b & large))
        near = ([], [])
        for line in self._lines:
            for player in (0, 1):
                other = 1 - player
                missing = line & ~visible[player]
                if not missing or missing & (missing - 1):
                    continue
                if ALLOW_MOVES and missing & visible[other] & reveals[player]:
                    # A move from this square must block every line that it uncovers.
                    pins[other][missing] = pins[other].get(missing, BOARD_MASK) & line
                if not missing & large and (reply_player is None or player == reply_player):
                    min_size = 2 if missing & medium else 1 if missing & small else 0
                    near[player].append((line, missing, min_size))

        for player in (0, 1):
            if not near[player]:
                continue
            reserve = _reserve(state, player)
            sources = view[player]
            for line, dest, min_size in near[player]:
                if not dest & winning[player] and self._can_complete_line(
                    line, dest, min_size, reserve, sources, reveals[player], pins[player],
                ):
                    winning[player] |= dest
                    if reply_player is not None:
                        return winning, pins
        return winning, pins

    @staticmethod
    def _can_complete_line(line, dest, min_size, reserve, sources, reveals_own, pins):
        if reserve >> (min_size * RESERVE_BITS):
            return True
        if not ALLOW_MOVES:
            return False
        for size in range(min_size, NUM_SIZES):
            # Moving within the line can work if the lift leaves a friendly piece.
            eligible = sources[size] & (~line | reveals_own)
            if eligible and not pins:
                return True
            while eligible:
                source = eligible & -eligible
                if pins.get(source, BOARD_MASK) & dest:
                    return True
                eligible ^= source
        return False

    def _tactical_leaf(self, state, player, ply, perspective, view, winning, deadline):
        attacker = 1 - player
        if winning[player]:
            return self._win_score(player, perspective, ply + 1)
        if not winning[attacker]:
            return None

        # Verify every defense before treating an opponent threat as a forced loss.
        destinations = _destinations(view, self._free)
        if not self._has_move(state, player, view, destinations):
            return None
        end_ply = ply + 1
        # Occupying a winning square is often a quick escape. If that fails, try every other move.
        threat = winning[attacker]
        direct = tuple(mask & threat for mask in destinations)
        other = tuple(mask & ~threat for mask in destinations)
        for targets in (direct, other):
            for move in _moves(state, player, view, targets):
                self._check_time(deadline)
                child = _apply(state, player, move)
                child_view = _view(child)
                result, visible = self._terminal(child, attacker, ply + 1, player, child_view)
                if result is not None:
                    if result >= 0:
                        return None
                    continue
                replies, _ = self._threats(child, child_view, visible, reply_player=attacker)
                if not replies[attacker]:
                    return None
                end_ply = ply + 2
        return self._win_score(attacker, perspective, end_ply)

    def _tactical_bonus(self, view, winning, pins, perspective):
        destinations = _destinations(view, self._free)
        scores = []

        for player in (0, 1):
            bonus = self.THREAT_WEIGHTS[min(3, winning[player].bit_count())]

            for source, allowed in pins[player].items():
                size = 2 if source & view[player][2] else 1
                weight = 90 if size == 2 else 50
                if allowed & destinations[size]:
                    weight //= 2
                # A pin has less value when the attacker has no immediate winning move.
                if not winning[1 - player]:
                    weight //= 2
                bonus -= weight

            scores.append(bonus)

        return scores[perspective] - scores[1 - perspective]

    def _development_bonus(self, state, to_move, ply, perspective, view, visible, winning, pins):
        # A developing line needs two turns by the same player to score a win.
        if ply + 3 > MAX_PLIES or all(winning):
            return 0

        destinations = _destinations(view, self._free)
        scores = [0, 0]
        for player in (0, 1):
            if winning[player] or ply + 3 + (player != to_move) > MAX_PLIES:
                continue

            reserve = _reserve(state, player)
            sources = list(view[player]) if ALLOW_MOVES else [0, 0, 0]
            if reserve:
                for size in range(NUM_SIZES):
                    # Give each reserve piece its own bit outside the board masks.
                    count = (reserve >> (size * RESERVE_BITS)) & 3
                    sources[size] |= ((1 << count) - 1) << (CELL_COUNT + 3 * size)
            if self._can_develop_line(visible[player], sources, destinations, pins[player]):
                scores[player] = self.DEVELOPMENT_BONUS

        return scores[perspective] - scores[1 - perspective]

    def _can_develop_line(self, visible, sources, destinations, pins):
        small_targets, medium_targets, large_targets = destinations
        small, medium, large = sources
        any_size = small | medium | large
        medium_or_large = medium | large
        for line in self._lines:
            missing = line & ~visible
            if missing.bit_count() != 2 or missing & ~large_targets:
                continue
            outside = any_size & ~line
            if outside.bit_count() < 2:
                continue

            first = missing & -missing
            eligible = []
            for target in (first, missing ^ first):
                candidates = outside
                if not target & small_targets:
                    candidates &= medium_or_large if target & medium_targets else large
                for source, allowed in pins.items():
                    if not allowed & target:
                        candidates &= ~source
                eligible.append(candidates)

            # Both gaps must have a source, and one piece cannot fill both.
            if all(eligible) and (eligible[0] | eligible[1]).bit_count() >= 2:
                return True
        return False

    @staticmethod
    def _buried_own(view, layers):
        _, medium, large = view
        small_layer, medium_layer = layers
        return (small_layer & (medium | large)).bit_count() + (medium_layer & large).bit_count()

    def _evaluate(self, state, perspective, view, visible):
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
        layers = _lower_layers(state)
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
            scores[player] -= 8 * self._buried_own(view[player], layers[2 * player:2 * player + 2])
        return scores[perspective] - scores[1 - perspective]

    @staticmethod
    def _check_time(deadline):
        if time.perf_counter() >= deadline:
            raise _SearchTimeout
