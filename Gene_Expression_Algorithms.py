import math
import random
from typing import Callable, Dict, List, Tuple


FUNCTION_SET: Dict[str, Tuple[int, Callable[..., float]]] = {
    "+": (2, lambda a, b: a + b),
    "-": (2, lambda a, b: a - b),
    "*": (2, lambda a, b: a * b),
    "/": (2, lambda a, b: a / b if abs(b) > 1e-6 else 1.0),
    "sin": (1, lambda a: math.sin(max(-50.0, min(50.0, a)))),
    "cos": (1, lambda a: math.cos(max(-50.0, min(50.0, a)))),
}
MAX_ARITY = 2


def compute_tail_length(head_length: int, max_arity: int = MAX_ARITY) -> int:
    return head_length * (max_arity - 1) + 1


def generate_random_gene(head_length: int, terminals: List[str]) -> List[str]:
    tail_length = compute_tail_length(head_length)
    head_alphabet = list(FUNCTION_SET.keys()) + terminals
    head = [random.choice(head_alphabet) for _ in range(head_length)]
    tail = [random.choice(terminals) for _ in range(tail_length)]
    return head + tail


def generate_random_chromosome(
    num_genes: int, head_length: int, terminals: List[str]
) -> List[List[str]]:
    return [generate_random_gene(head_length, terminals) for _ in range(num_genes)]


def decode_gene_to_tree(gene: List[str]) -> Dict:
    root = {"symbol": gene[0], "children": []}
    nodes = [root]
    queue_idx = 0
    gene_idx = 1

    while queue_idx < len(nodes) and gene_idx < len(gene):
        current = nodes[queue_idx]
        sym = current["symbol"]
        arity = FUNCTION_SET[sym][0] if sym in FUNCTION_SET else 0
        for _ in range(arity):
            if gene_idx < len(gene):
                child = {"symbol": gene[gene_idx], "children": []}
                current["children"].append(child)
                nodes.append(child)
                gene_idx += 1
        queue_idx += 1

    return root


def evaluate_tree(node: Dict, env: Dict[str, float]) -> float:
    sym = node["symbol"]
    if sym in FUNCTION_SET:
        arity, fn = FUNCTION_SET[sym]
        args = [evaluate_tree(child, env) for child in node["children"]]
        if len(args) < arity:
            return 0.0
        result = fn(*args)
        if math.isnan(result) or math.isinf(result) or abs(result) > 1e12:
            return 1e6
        return result
    if sym in env:
        return env[sym]
    return float(sym)


def tree_to_infix(node: Dict) -> str:
    sym = node["symbol"]
    if sym in FUNCTION_SET:
        arity, _ = FUNCTION_SET[sym]
        if arity == 2 and len(node["children"]) == 2:
            left = tree_to_infix(node["children"][0])
            right = tree_to_infix(node["children"][1])
            return f"({left} {sym} {right})"
        if arity == 1 and len(node["children"]) == 1:
            inner = tree_to_infix(node["children"][0])
            return f"{sym}({inner})"
    return str(sym)


def evaluate_chromosome(
    chromosome: List[List[str]],
    dataset: List[Tuple[float, float]],
    linking_func: str = "+",
) -> Tuple[float, float]:
    trees = [decode_gene_to_tree(gene) for gene in chromosome]
    sse = 0.0
    for x_val, y_true in dataset:
        env = {"x": x_val}
        sub_outputs = [evaluate_tree(tree, env) for tree in trees]
        y_pred = math.prod(sub_outputs) if linking_func == "*" else sum(sub_outputs)
        diff = y_true - y_pred
        sse += min(diff * diff, 1e12)

    fitness = 1000.0 / (1.0 + sse)
    return fitness, sse


def compute_r_squared(
    chromosome: List[List[str]],
    dataset: List[Tuple[float, float]],
    linking_func: str = "+",
) -> float:
    trees = [decode_gene_to_tree(gene) for gene in chromosome]
    y_mean = sum(y for _, y in dataset) / len(dataset)
    ss_res = 0.0
    ss_tot = 0.0
    for x_val, y_true in dataset:
        env = {"x": x_val}
        sub_outputs = [evaluate_tree(tree, env) for tree in trees]
        y_pred = math.prod(sub_outputs) if linking_func == "*" else sum(sub_outputs)
        ss_res += (y_true - y_pred) ** 2
        ss_tot += (y_true - y_mean) ** 2
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return max(0.0, 1.0 - (ss_res / ss_tot))


def tournament_select(
    population: List[List[List[str]]],
    fitness_scores: List[float],
    tournament_size: int = 3,
) -> List[List[str]]:
    candidates = random.sample(range(len(population)), min(tournament_size, len(population)))
    winner_idx = max(candidates, key=lambda idx: fitness_scores[idx])
    return [gene[:] for gene in population[winner_idx]]


def apply_dgep_regeneration(
    population: List[List[List[str]]],
    fitness_scores: List[float],
    gen: int,
    max_generations: int,
    r_min: float,
    r_max: float,
    alpha: float,
    num_genes: int,
    head_length: int,
    terminals: List[str],
) -> Tuple[List[List[List[str]]], float, float]:
    n = len(population)
    f_ave = sum(fitness_scores) / n
    f_max = max(fitness_scores)
    f_min = min(fitness_scores)
    denom = f_max + f_min
    f_coeff = (2.0 * f_ave / denom) if denom > 1e-12 else 1.0

    r_i = r_min + (r_max - r_min) * math.exp(-alpha * f_coeff * (gen / max_generations))
    n_new = int(round(r_i * n))
    n_select = max(0, n - n_new)

    regenerated = [
        generate_random_chromosome(num_genes, head_length, terminals)
        for _ in range(n_new)
    ]
    selected = [
        tournament_select(population, fitness_scores)
        for _ in range(n_select)
    ]
    return regenerated + selected, f_coeff, r_i


def apply_dgep_mutation(
    population: List[List[List[str]]],
    f_curr: float,
    f_prev: float,
    p_prev: float,
    p_min: float,
    p_max: float,
    head_length: int,
    terminals: List[str],
) -> Tuple[List[List[List[str]]], float]:
    n = len(population)
    ratio = (f_curr / f_prev) if f_prev > 1e-12 else 1.0

    if ratio > 1.0 + 1e-9:
        p_curr = p_min
    elif abs(ratio - 1.0) <= 1e-9:
        p_curr = p_prev
    else:
        inv_ratio = (f_prev / f_curr) if f_curr > 1e-12 else 1.0
        p_curr = min(inv_ratio * p_prev, p_max)

    n_mutate = int(round(p_curr * n))
    head_alphabet = list(FUNCTION_SET.keys()) + terminals
    mutated_pop = [[gene[:] for gene in chrom] for chrom in population]

    if n_mutate > 0:
        targets = random.sample(range(n), min(n_mutate, n))
        for idx in targets:
            g_idx = random.randrange(len(mutated_pop[idx]))
            gene = mutated_pop[idx][g_idx]
            pos = random.randrange(len(gene))
            if pos < head_length:
                gene[pos] = random.choice(head_alphabet)
            else:
                gene[pos] = random.choice(terminals)

    return mutated_pop, p_curr


def apply_transposition_and_recombination(
    population: List[List[List[str]]],
    head_length: int,
    transposition_rate: float,
    recomb_1p_rate: float,
    recomb_2p_rate: float,
) -> List[List[List[str]]]:
    n = len(population)
    for i in range(n):
        if random.random() < transposition_rate and head_length > 2:
            g_idx = random.randrange(len(population[i]))
            gene = population[i][g_idx]
            src = random.randint(1, len(gene) - 2)
            frag_len = random.randint(1, min(3, head_length - 1))
            dst = random.randint(1, head_length - frag_len)
            gene[dst : dst + frag_len] = gene[src : src + frag_len]

        if random.random() < recomb_1p_rate and n > 1:
            partner = random.randrange(n)
            g_idx = random.randrange(len(population[i]))
            cut = random.randint(1, len(population[i][g_idx]) - 1)
            g1, g2 = population[i][g_idx], population[partner][g_idx]
            population[i][g_idx] = g1[:cut] + g2[cut:]
            population[partner][g_idx] = g2[:cut] + g1[cut:]

        if random.random() < recomb_2p_rate and n > 1:
            partner = random.randrange(n)
            g_idx = random.randrange(len(population[i]))
            g_len = len(population[i][g_idx])
            if g_len > 3:
                c1, c2 = sorted(random.sample(range(1, g_len), 2))
                g1, g2 = population[i][g_idx], population[partner][g_idx]
                population[i][g_idx] = g1[:c1] + g2[c1:c2] + g1[c2:]
                population[partner][g_idx] = g2[:c1] + g1[c1:c2] + g2[c2:]

    return population


def run_dgep_solver(
    dataset: List[Tuple[float, float]],
    pop_size: int = 80,
    max_generations: int = 100,
    num_genes: int = 3,
    head_length: int = 6,
    linking_func: str = "+",
    r_min: float = 0.05,
    r_max: float = 0.15,
    p_min: float = 0.05,
    p_max: float = 0.15,
    alpha: float = 1.5,
    transposition_rate: float = 0.10,
    recomb_1p_rate: float = 0.20,
    recomb_2p_rate: float = 0.20,
    tolerance: float = 1e-6,
    seed: int = 42,
) -> Dict:
    random.seed(seed)
    terminals = ["x", "1.0", "2.0"]
    population = [
        generate_random_chromosome(num_genes, head_length, terminals)
        for _ in range(pop_size)
    ]

    best_chromosome = None
    best_fitness = -1.0
    best_sse = float("inf")
    f_prev = None
    p_prev = (p_min + p_max) / 2.0
    operator_history = []

    for gen in range(1, max_generations + 1):
        evaluations = [
            evaluate_chromosome(chrom, dataset, linking_func)
            for chrom in population
        ]
        fitness_scores = [ev[0] for ev in evaluations]
        sse_scores = [ev[1] for ev in evaluations]

        gen_best_idx = max(range(pop_size), key=lambda idx: fitness_scores[idx])
        if fitness_scores[gen_best_idx] > best_fitness:
            best_fitness = fitness_scores[gen_best_idx]
            best_sse = sse_scores[gen_best_idx]
            best_chromosome = [gene[:] for gene in population[gen_best_idx]]

        if best_sse <= tolerance:
            operator_history.append((gen, best_fitness, best_sse, 1.0, r_min, p_min))
            break

        next_pop, f_curr, r_curr = apply_dgep_regeneration(
            population=population,
            fitness_scores=fitness_scores,
            gen=gen,
            max_generations=max_generations,
            r_min=r_min,
            r_max=r_max,
            alpha=alpha,
            num_genes=num_genes,
            head_length=head_length,
            terminals=terminals,
        )
        if f_prev is None:
            f_prev = f_curr

        next_pop, p_curr = apply_dgep_mutation(
            population=next_pop,
            f_curr=f_curr,
            f_prev=f_prev,
            p_prev=p_prev,
            p_min=p_min,
            p_max=p_max,
            head_length=head_length,
            terminals=terminals,
        )

        next_pop = apply_transposition_and_recombination(
            population=next_pop,
            head_length=head_length,
            transposition_rate=transposition_rate,
            recomb_1p_rate=recomb_1p_rate,
            recomb_2p_rate=recomb_2p_rate,
        )

        next_pop[0] = [gene[:] for gene in best_chromosome]
        population = next_pop
        f_prev = f_curr
        p_prev = p_curr

        operator_history.append((gen, best_fitness, best_sse, f_curr, r_curr, p_curr))

    decoded_sub_expressions = [
        tree_to_infix(decode_gene_to_tree(gene)) for gene in best_chromosome
    ]
    full_expression = f" {linking_func} ".join(decoded_sub_expressions)
    r_squared = compute_r_squared(best_chromosome, dataset, linking_func)

    return {
        "expression": full_expression,
        "best_fitness": best_fitness,
        "best_sse": best_sse,
        "r_squared": r_squared,
        "history": operator_history,
    }


def main() -> None:
    while True:
        try:
            n_points = int(input("Enter problem size N (e.g., 10): ").strip())
            if n_points >= 2:
                break
        except ValueError:
            pass

    print("[1] Generate random dataset of size N (target: x^2 + x)")
    print("[2] Enter (x, y) data points manually")
    while True:
        mode = input("Enter choice [1 or 2]: ").strip()
        if mode in {"1", "2"}:
            break

    dataset: List[Tuple[float, float]] = []
    if mode == "1":
        rng = random.Random(123)
        for _ in range(n_points):
            x_val = round(rng.uniform(-2.0, 2.0), 4)
            y_val = round((x_val ** 2) + x_val, 6)
            dataset.append((x_val, y_val))
        dataset.sort(key=lambda pair: pair[0])
    else:
        for idx in range(1, n_points + 1):
            while True:
                try:
                    raw = input(f"Point {idx}/{n_points} (x y): ").strip().split()
                    if len(raw) != 2:
                        raise ValueError
                    dataset.append((float(raw[0]), float(raw[1])))
                    break
                except ValueError:
                    pass

    result = run_dgep_solver(dataset=dataset)

    print("\n--- INPUT DATASET ---")
    print(f"{'Index':<6} | {'x':<12} | {'y':<12}")
    for idx, (x_val, y_val) in enumerate(dataset, start=1):
        print(f"{idx:<6} | {x_val:<12.4f} | {y_val:<12.4f}")

    print("\n--- DYNAMIC OPERATOR ADJUSTMENT TRAJECTORY ---")
    print(f"{'Gen':<6} | {'Fitness Coeff (F_i)':<20} | {'Regen Rate (R_i)':<18} | {'Mut Rate (P_i)':<16} | {'Best SSE':<14}")
    history = result["history"]
    sample_indices = sorted(set([0, len(history) // 4, len(history) // 2, (3 * len(history)) // 4, len(history) - 1]))
    for idx in sample_indices:
        gen, _, sse, f_coeff, r_i, p_i = history[idx]
        print(f"{gen:<6} | {f_coeff:<20.6f} | {r_i:<18.6f} | {p_i:<16.6f} | {sse:<14.6f}")

    print("\n--- FINAL OPTIMAL SOLUTION ---")
    print(f"Optimal Mathematical Expression : f(x) = {result['expression']}")
    print(f"Final Objective Cost (SSE)      : {result['best_sse']:.6f}")
    print(f"Normalized Fitness Score        : {result['best_fitness']:.6f} / 1000.0")
    print(f"Goodness-of-Fit (R^2)           : {result['r_squared']:.6f}")


if __name__ == "__main__":
    main()
