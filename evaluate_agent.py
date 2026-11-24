"""Benchmark student_agent against greedy_agent: python evaluate_agent.py.

Adjacent games share a board seed and swap seats, as in official autoplay.
Defaults to 16 games with isolated processes and the framework's standard limits.
Only initial boards are seeded; greedy_agent retains its original randomness.
"""
import argparse
from statistics import mean

from runners import SubprocessRunner
from world import World


class TimedRunner:
    """Keep every attempted step's agent time, including a forfeiting step."""

    def __init__(self, runner):
        self.runner = runner
        self.times = []

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def step(self, snapshot, player, opponent, hard_limit):
        result = self.runner.step(snapshot, player, opponent, hard_limit)
        self.times.append(result.agent_time)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=int, default=16)
    parser.add_argument('--seed', type=int, default=0,
                        help='First board seed only (nonnegative; default: 0)')
    parser.add_argument('--strict', action='store_true',
                        default=True, help='Use isolated processes (always enabled; kept for compatibility)')
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error('--games must be positive')
    if args.games % 2:
        parser.error('--games must be even, matching official seat-swapped autoplay')
    if args.seed < 0:
        parser.error('--seed must be nonnegative')

    runner_class = SubprocessRunner
    wins = losses = draws = strikes = 0
    winning_plies = []
    step_times = []
    print(f'student_agent vs greedy_agent | {args.games} games | strict={args.strict}')

    for index in range(args.games):
        seat = 1 if index % 2 == 0 else 2
        seed = args.seed + index // 2
        student = TimedRunner(runner_class('student_agent'))
        greedy = runner_class('greedy_agent')
        runners = (student, greedy) if seat == 1 else (greedy, student)
        record = World(seed, *runners).play()
        if record.load_error:
            raise RuntimeError(record.load_error)
        step_times.extend(student.times)
        strikes += record.strikes[seat]
        if record.winner == seat:
            wins += 1
            winning_plies.append(record.plies)
            result = 'WIN'
        elif record.winner == 0:
            draws += 1
            result = 'DRAW'
        else:
            losses += 1
            result = 'LOSS'
        print(f'Game {index + 1:2d}/{args.games}: student=P{seat} seed={seed} '
              f'{result:4s} | {record.plies} plies | {record.reason}', flush=True)

    print('\nStudent results')
    print(f'Wins: {wins} | Losses: {losses} | Draws: {draws}')
    print(f'Win rate: {wins / args.games:.1%}')
    print(f'Points (win=1, draw=0.5, loss=0): {wins + 0.5 * draws:g}/{args.games}')
    win_mean = f'{mean(winning_plies):.2f}' if winning_plies else 'N/A (no wins)'
    print(f'Average plies in wins (both players combined): {win_mean}')
    print(f'Student step calls: {len(step_times)} | Strikes: {strikes}')
    if step_times:
        print(f'Mean student step time: {mean(step_times):.6f} s')
        print(f'Max student step time:  {max(step_times):.6f} s')
    else:
        print('Mean/max student step time: N/A (no step calls)')
    print('Times measure agent step execution, excluding initialization and IPC; passes are excluded.')


if __name__ == '__main__':
    main()
