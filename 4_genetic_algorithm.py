"""
N-Queens Solver: Genetic Algorithm (GA)
Chromosome: permutation of [0..N-1] (column per row, no row/col conflicts).
Fitness: number of non-attacking queen pairs (maximize).
Operators: order crossover (OX), swap mutation, tournament selection.
"""
import time
import tracemalloc
import random


def fitness(board):
    """Count non-attacking pairs (higher = better). Max = N*(N-1)/2."""
    n = len(board)
    conflicts = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(board[i] - board[j]) == abs(i - j):
                conflicts += 1
    max_pairs = n * (n - 1) // 2
    return max_pairs - conflicts


def order_crossover(p1, p2):
    """Order Crossover (OX): preserves relative order, no duplicates."""
    n = len(p1)
    a, b = sorted(random.sample(range(n), 2))
    child = [-1] * n
    child[a:b] = p1[a:b]
    segment = set(p1[a:b])
    pos = b
    for gene in p2[b:] + p2[:b]:
        if gene not in segment:
            child[pos % n] = gene
            pos += 1
    return child


def swap_mutation(board, rate=0.02):
    board = board[:]
    n = len(board)
    for i in range(n):
        if random.random() < rate:
            j = random.randint(0, n - 1)
            board[i], board[j] = board[j], board[i]
    return board


def tournament_select(population, fitnesses, k=5):
    candidates = random.sample(range(len(population)), k)
    best = max(candidates, key=lambda i: fitnesses[i])
    return population[best]


def solve_ga(n, pop_size=None, max_gen=2000, elite_frac=0.1, mut_rate=0.02, restarts=3):
    """
    Solve N-Queens with Genetic Algorithm.
    Returns (found: bool, time_s, peak_memory_kb)
    """
    if pop_size is None:
        pop_size = max(100, n * 2)

    max_fit = n * (n - 1) // 2
    elite_n = max(2, int(pop_size * elite_frac))

    tracemalloc.start()
    t0 = time.perf_counter()

    found = False
    for _ in range(restarts):
        # Initial population: random permutations
        population = [random.sample(range(n), n) for _ in range(pop_size)]

        for gen in range(max_gen):
            fitnesses = [fitness(ind) for ind in population]
            best_fit = max(fitnesses)

            if best_fit == max_fit:
                found = True
                break

            # Elitism
            sorted_idx = sorted(range(pop_size), key=lambda i: fitnesses[i], reverse=True)
            new_pop = [population[i] for i in sorted_idx[:elite_n]]

            # Fill rest via crossover + mutation
            while len(new_pop) < pop_size:
                p1 = tournament_select(population, fitnesses)
                p2 = tournament_select(population, fitnesses)
                child = order_crossover(p1, p2)
                child = swap_mutation(child, mut_rate)
                new_pop.append(child)

            population = new_pop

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
        found, t, mem = solve_ga(n)
        print(f"{n:>6} | {'Yes' if found else 'No':>6} | {t:>12.4f} | {mem:>12.2f}")
