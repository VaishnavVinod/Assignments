"""
N-Queens Solver: Simulated Annealing (SA)
Uses a temperature schedule to escape local optima.
State: permutation of columns (one queen per row, one per column).
Energy: number of diagonal conflicts.
"""
import time
import tracemalloc
import random
import math


def diagonal_conflicts(board, n):
    """Count diagonal conflicts only (row/column conflicts = 0 by construction)."""
    conflicts = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(board[i] - board[j]) == abs(i - j):
                conflicts += 1
    return conflicts


def solve_sa(n, T_start=2.0, T_end=0.01, cooling=0.9995, restarts=5):
    """
    Solve N-Queens with Simulated Annealing.
    Returns (found: bool, time_s, peak_memory_kb)
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    found = False
    for _ in range(restarts):
        board = list(range(n))
        random.shuffle(board)
        energy = diagonal_conflicts(board, n)
        T = T_start

        while T > T_end:
            # Random swap of two positions
            i, j = random.sample(range(n), 2)
            board[i], board[j] = board[j], board[i]
            new_energy = diagonal_conflicts(board, n)
            delta = new_energy - energy

            if delta < 0 or random.random() < math.exp(-delta / T):
                energy = new_energy
            else:
                board[i], board[j] = board[j], board[i]  # revert

            T *= cooling

            if energy == 0:
                found = True
                break

        if found:
            break

    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return found, elapsed, peak / 1024


if __name__ == "__main__":
    sizes = [10, 30, 50, 100, 200, 500]
    print(f"{'N':>6} | {'Found':>6} | {'Time (s)':>12} | {'Memory (KB)':>12}")
    print("-" * 46)
    for n in sizes:
        found, t, mem = solve_sa(n)
        print(f"{n:>6} | {'Yes' if found else 'No':>6} | {t:>12.4f} | {mem:>12.2f}")
