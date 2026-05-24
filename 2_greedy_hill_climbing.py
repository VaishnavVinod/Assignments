"""
N-Queens Solver: Greedy Local Search (Hill Climbing / Min-Conflicts)
Uses min-conflicts heuristic: place each queen in the column
with fewest conflicts, with random restarts on failure.
"""
import time
import tracemalloc
import random


def count_conflicts(board, row, col, n):
    """Count conflicts for placing a queen at (row, col)."""
    conflicts = 0
    for i in range(n):
        if i == row:
            continue
        if board[i] == col:
            conflicts += 1
        if abs(board[i] - col) == abs(i - row):
            conflicts += 1
    return conflicts


def total_conflicts(board, n):
    total = 0
    for row in range(n):
        total += count_conflicts(board, row, board[row], n)
    return total // 2  # each conflict counted twice


def min_conflicts_step(board, n):
    """One step of min-conflicts: pick a conflicted queen, move it."""
    # Find conflicted rows
    conflicted = [r for r in range(n) if count_conflicts(board, r, board[r], n) > 0]
    if not conflicted:
        return True  # solved
    row = random.choice(conflicted)
    # Find column with min conflicts
    min_c = float('inf')
    best_cols = []
    for col in range(n):
        c = count_conflicts(board, row, col, n)
        if c < min_c:
            min_c = c
            best_cols = [col]
        elif c == min_c:
            best_cols.append(col)
    board[row] = random.choice(best_cols)
    return False


def solve_greedy(n, max_restarts=200, max_steps_factor=10):
    """
    Solve N-Queens with Greedy Min-Conflicts (Hill Climbing).
    Returns (found: bool, time_s, peak_memory_kb)
    """
    max_steps = max(1000, n * max_steps_factor)
    tracemalloc.start()
    t0 = time.perf_counter()

    found = False
    for _ in range(max_restarts):
        # Random initial placement (one queen per row)
        board = list(range(n))
        random.shuffle(board)

        for _ in range(max_steps):
            if min_conflicts_step(board, n):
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
        found, t, mem = solve_greedy(n)
        print(f"{n:>6} | {'Yes' if found else 'No':>6} | {t:>12.4f} | {mem:>12.2f}")
