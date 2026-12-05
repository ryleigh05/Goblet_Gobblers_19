"Check the agent on fixed tests & short games in both seats"
import sys
import numpy as np

import test_tactics
from constants import *
from helpers import *
from runners import *

def can_win_now(board,reserves,player):
    for move in get_valid_moves(board, reserves, player):
        next_board, next_reserves = copy_state(board, reserves)
        execute_move(next_board, next_reserves, player, move)
        if check_winner(next_board, player) == player:
            return True
    return False

def move_is_safe(board, reserves, player, opponent, ply):
    over, winner, _ = check_endgame(board, reserves, opponent, ply)
    if over:
        return winner != opponent
    return not can_win_now(board, reserves, opponent)

def can_defend(board, reserves, player, opponent, ply):
    for move in get_valid_moves(board, reserves, player):
        next_board, next_reserves = copy_state(board, reserves)
        execute_move(next_board, next_reserves, player, move)
        if move_is_safe(next_board, next_reserves, player, opponent, ply + 1):
            return True
    return False

def check_rules():
    board, reserves, _, _ = new_game(0)
    assert check_endgame(board, reserves, PLAYER_2, MAX_PLIES - 1) == (False, 0, "")
    assert check_endgame(board, reserves, PLAYER_1, MAX_PLIES) == (True, 0, "ply_cap")

    # setup pos where brown can finish row -
    board, reserves = test_tactics.setup([
        (2, 0, SMALL), (0, 0, SMALL),
        (2, 1, MEDIUM), (0, 1, MEDIUM),
        (3, 0, SMALL), (0, 2, LARGE),
        ])
    execute_move(board, reserves, PLAYER_1, Move(None, (3, 1), 
    MEDIUM))
    execute_move(board, reserves, PLAYER_2, Move(None, (0, 3), LARGE))

        # a winning line still counts when referee checks at ply 100
    assert check_endgame(board, reserves, PLAYER_1, MAX_PLIES) == (
        True, PLAYER_2, "line"
        )
    print("PASS: ply cap & winning line on final move")

def check_game(agent_class, agent_seat, seed, turns):
    board, reserves, obstacle, removed_size = new_game(seed)
    rng = np.random.default_rng(seed)
    agent = agent_class()
    player, opponent = PLAYER_1, PLAYER_2

    checked = 0
    win_chances = 0
    missed_wins = 0
    defense_chances = 0
    missed_defenses = 0
    revealed_losses = 0

    for ply in range(turns):
        over, _, _ = check_endgame(board, reserves, player, ply)
        if over:
            break
        
        if player == agent_seat:
            win_available = can_win_now(board, reserves, player)
            defense_available = False
            if not win_available and can_win_now(board, reserves, opponent):
                defense_available = can_defend(board, reserves, player, opponent, ply)
            board_copy, reserves_copy = copy_state(board, reserves)
            move = agent.step(board_copy, reserves_copy, player, opponent)

            if not check_move_validity(board, reserves, player, move):
                raise AssertionError(
                    f"Illegal move: seed {seed}, ply {ply}, player {player}, {move!r}")
            checked += 1
        else:
            move = random_move(board, reserves, player, rng)

        execute_move(board, reserves, player, move)
        if player == agent_seat:
            winner = check_winner(board, player)
            if win_available:
                win_chances += 1
                if winner != player:
                    missed_wins += 1
            if winner == opponent:
                revealed_losses += 1
            if defense_available:
                defense_chances += 1
                if not move_is_safe(board, reserves, player, opponent, 
    ply + 1):
                         missed_defenses += 1
        player, opponent = opponent, player
    print(f"Legality PASS: seed {seed}, seat {agent_seat}, {checked} moves")
    print(f"  Obstacle: {obstacle}, removed size: {removed_size}")
    print(f"  Missed wins: {missed_wins}/{win_chances}")
    print(f"  Missed defenses: {missed_defenses}/{defense_chances}")
    print(f" Losses from uncovering: {revealed_losses}")
    return missed_wins == 0 and missed_defenses == 0 and revealed_losses == 0

if __name__ == "__main__":
    agent_name = "student_agent"
    if len(sys.argv) > 1:
        agent_name = sys.argv[1]
    
    check_rules()
    agent_class = load_agent_class(agent_name)
    test_tactics.Agent = agent_class
    passed = True

    fixed_tests = [
        test_tactics.test_win,
        test_tactics.test_defense,
        test_tactics.test_uncovering,
        test_tactics.test_brown_win,
        test_tactics.test_both_lines,
    ]

    for test in fixed_tests:
        if test():
            print(test.__name__, "PASS")
        else:
            print(test.__name__, "FAIL")
            passed = False
    
    for seed in [884017, 669305]:
        for seat in [PLAYER_1, PLAYER_2]:
            if not check_game(agent_class, seat, seed, turns=12):
                passed = False
    
    if passed:
        print("Overall: PASS")
    else:
        print("Overall: FAIL")
        sys.exit(1)

