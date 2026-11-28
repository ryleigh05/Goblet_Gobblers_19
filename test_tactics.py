"""Basic checks for our agent. to run: python -B test_tactics.py"""
import numpy as np
from agents.student_agent import StudentAgent
from agents.greedy_agent import GreedyAgent
from constants import *
from helpers import *

# change student agent to greedy for comparing
Agent = StudentAgent

def setup(moves):
    # our board: empty, bottom right square blocked
    board = np.zeros((BOARD_SIZE, BOARD_SIZE, NUM_SIZES), dtype=np.int8)
    board[3,3] = OBSTACLE
    # row 0: unused
    # blue & brown have 2 small, 3 medium, 3 large
    reserves = np.array([[0, 0, 0], [2, 3, 3], [2, 3, 3]], dtype=np.int8)

    player = PLAYER_1
    for row, column, size in moves:
        execute_move(board, reserves, player, Move(None, (row, column), size))
        if player == PLAYER_1:
            player = PLAYER_2
        else:
            player = PLAYER_1
    return board, reserves

def play_blue(board, reserves):
    agent = Agent()
    b, r = copy_state(board, reserves)
    move = agent.step(b, r, PLAYER_1, PLAYER_2)
    print('Blue chose:', move)
    execute_move(board, reserves, PLAYER_1, move)

def test_win():
    # setup moves: Blue, Brown, Blue, Brown ....
    # Blue ends up with 3 pcs across row 0
    board, reserves = setup([
        (0, 0, SMALL), (2, 0, SMALL),
        (0, 1, MEDIUM), (2, 1, MEDIUM),
        (0, 2, LARGE), (3, 0, SMALL),
        ])
    play_blue(board, reserves)
    return check_winner(board, PLAYER_1) == PLAYER_1

def test_defense():
    # brown has 3 pcs across row 0, blue must stop next move win
    board, reserves = setup([
        (2, 0, SMALL), (0, 0, SMALL),
        (2, 1, MEDIUM), (0, 1, MEDIUM),
        (3, 0, SMALL), (0, 2, LARGE),
        ])
    play_blue(board, reserves)
    winner = check_winner(board, PLAYER_1)
    if winner == PLAYER_1: 
        return True
    if winner == PLAYER_2: 
        return False

        # try each Brown move on fresh copy of board
    for move in get_valid_moves(board, reserves, PLAYER_2):
        b, r = copy_state(board, reserves)            
        execute_move(b, r, PLAYER_2, move)
        if check_winner(b, PLAYER_2) == PLAYER_2:
            return False
    return True

def test_uncovering():
    # Blue's large piece is covering Brown's small piece
    # moving it can reveal 4 pieces in row 0
    board, reserves = setup([
        (1, 0, SMALL), (0, 0, SMALL),
        (0, 0, LARGE), (0, 1, MEDIUM),
        (1, 1, MEDIUM), (0, 2, MEDIUM),
        (1, 2, MEDIUM), (0, 3, SMALL),
    ])
    play_blue(board, reserves)
    return check_winner(board, PLAYER_1) != PLAYER_2

def test_brown_win():
    # brown has 3 pcs in row0
    board, reserves = setup ([
        (2, 0, SMALL), (0, 0, SMALL),
        (2, 1, MEDIUM), (0, 1, MEDIUM),
        (3, 0, SMALL), (0, 2, LARGE),
        ])

    # play 1 more blue move to make it brown's turn
    execute_move(board, reserves, PLAYER_1, Move(None, (3, 1), MEDIUM))

    agent = Agent()
    b, r = copy_state(board, reserves)
    move = agent.step(b, r, PLAYER_2, PLAYER_1)
    print('Brown chose:', move)
    execute_move(board, reserves, PLAYER_2, move)
    return check_winner(board, PLAYER_2) == PLAYER_2

def test_both_lines():
    # blue's large at (0,0) covering brown's small
    board, reserves = setup([
        (1, 0, SMALL), (0, 0, SMALL),
        (0, 0, LARGE), (0, 1, MEDIUM),
        (1, 1, MEDIUM), (0, 2, MEDIUM),
        (1, 2, MEDIUM), (0, 3, SMALL),
    ])

    # blue completes row 1 & uncovers brown's row 0
    move = Move((0,0), (1,3), LARGE)
    execute_move(board, reserves, PLAYER_1, move)

    # brown wins because Blue uncovered Brown's line
    return check_winner(board, PLAYER_1) == PLAYER_2

if __name__ == "__main__":
    for test in [test_win, test_defense, test_uncovering,
    test_brown_win, test_both_lines]:
        print('\n' + test.__name__)
        if test():
            print('PASS')
        else:
            print('FAIL')