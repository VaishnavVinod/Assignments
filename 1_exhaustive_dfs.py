"""
N-Queens Solver: Exhaustive Depth-First Search (DFS)
Explores all configurations recursively, backtracking on conflicts.
"""
import time
import tracemalloc


def is_safe(board, row, col, n):
    for i in range(row):
        if board[i] == col:
            return False
        if abs(board[i] - col) == abs(i - row):
            return False
    return True


def dfs(board, row, n, solutions):
    if row == n:
        solutions.append(board[:])
        return
    for col in range(n):
        if is_safe(board, row, col, n):
            board[row] = col
            dfs(board, row + 1, n, solutions)
            board[row] = -1


def solve_dfs(n, find_all=False):
    """
    Solve N-Queens with exhaustive DFS.
    For large N, only find first solution to avoid timeout.
    Returns (num_solutions, time_s, peak_memory_kb)
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    if find_all:
        solutions = []
        board = [-1] * n
        dfs(board, 0, n, solutions)
        count = len(solutions)
    else:
        # Find first solution only (for large N)
        count = _dfs_first(n)

    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return count, elapsed, peak / 1024


def _dfs_first(n):
    """Find first solution only using iterative DFS."""
    stack = [[-1] * n]
    while stack:
        board = stack.pop()
        row = sum(1 for x in board if x != -1)
        if row == n:
            return 1
        for col in range(n - 1, -1, -1):
            if is_safe(board, row, col, n):
                new_board = board[:]
                new_board[row] = col
                stack.append(new_board)
    return 0


if __name__ == "__main__":
    import sys

    sizes = [10, 30, 50, 100, 200, 500]
    print(f"{'N':>6} | {'Solutions':>12} | {'Time (s)':>12} | {'Memory (KB)':>12}")
    print("-" * 52)

    for n in sizes:
        find_all = n <= 10
        try:
            if n > 50:
                # Hard cap to avoid multi-hour runs
                count, t, mem = solve_dfs(n, find_all=False)
                sol_str = "1 (first)" if count else "0"
            else:
                count, t, mem = solve_dfs(n, find_all=find_all)
                sol_str = str(count) + (" (all)" if find_all else " (first)")
            print(f"{n:>6} | {sol_str:>12} | {t:>12.4f} | {mem:>12.2f}")
        except Exception as e:
            print(f"{n:>6} | {'ERROR':>12} | {str(e)[:20]:>12} | {'N/A':>12}")
