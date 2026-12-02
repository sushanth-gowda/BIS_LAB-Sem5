import math
import random
import matplotlib.pyplot as plt

def fitness_function(x):
    return x * math.sin(10 * math.pi * x) + 1.0

POPULATION_SIZE = 50
CHROMOSOME_LENGTH = 10
NUM_GENERATIONS = 100
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.05

def create_individual(length=10):
    """Generates a random binary chromosome array."""
    return [random.randint(0, 1) for _ in range(length)]

def create_population(size=50, length=10, initial_chromosome=None):
    """Generates a population seeded with an initial chromosome."""
    population = []
    if initial_chromosome:
        population.append(initial_chromosome)

    while len(population) < size:
        population.append(create_individual(length))
    return population

def decode(chromosome, min_val=0.0, max_val=1.0):
    """Converts binary array to a real number in range [min_val, max_val]."""
    binary_str = "".join(map(str, chromosome))
    decimal = int(binary_str, 2)
    max_decimal = (2 ** len(chromosome)) - 1
    return min_val + (decimal / max_decimal) * (max_val - min_val)

def evaluate_population(population):
    return [fitness_function(decode(ind)) for ind in population]

def tournament_selection(population, fitness_scores, k=3):
    selected_indices = random.sample(range(len(population)), k)
    best_idx = max(selected_indices, key=lambda i: fitness_scores[i])
    return population[best_idx]

def single_point_crossover(parent1, parent2, crossover_rate=0.8):
    if random.random() < crossover_rate:
        point = random.randint(1, len(parent1) - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2
    return parent1[:], parent2[:]

def mutate(individual, rate=0.05):
    for i in range(len(individual)):
        if random.random() < rate:
            individual[i] = 1 - individual[i]
    return individual

def run_genetic_algorithm():
    print("=======================================================")
    print("        GENETIC ALGORITHM SELECTION SETUP             ")
    print("=======================================================")
    print("1. Select a chromosome randomly (Default)")
    print("2. Enter a custom binary chromosome (e.g., 1010011010)")

    choice = input("\nEnter choice (1 or 2): ").strip()

    if choice == "2":
        user_input = input(f"Enter a {CHROMOSOME_LENGTH}-bit binary string: ").strip()
        if len(user_input) == CHROMOSOME_LENGTH and all(bit in '01' for bit in user_input):
            selected_chromosome = [int(b) for b in user_input]
            selection_mode = "User-Provided Chromosome"
        else:
            print(f"Invalid input! Falling back to random chromosome.")
            selected_chromosome = create_individual(CHROMOSOME_LENGTH)
            selection_mode = "Randomly Selected Chromosome"
    else:
        selected_chromosome = create_individual(CHROMOSOME_LENGTH)
        selection_mode = "Randomly Selected Chromosome"

    initial_x = decode(selected_chromosome)
    initial_fitness = fitness_function(initial_x)

    print("\n" + "=" * 55)
    print("INITIAL CHROMOSOME SUMMARY")
    print("=" * 55)
    print(f"Selection Mode      : {selection_mode}")
    print(f"Initial Chromosome  : {selected_chromosome}")
    print(f"Decoded x Value     : {initial_x:.6f}")
    print(f"Initial Fitness f(x): {initial_fitness:.6f}")

    population = create_population(POPULATION_SIZE, CHROMOSOME_LENGTH, selected_chromosome)

    best_solution = None
    best_fitness = float('-inf')
    fitness_history = []

    for gen in range(NUM_GENERATIONS):
        fitness_scores = evaluate_population(population)

        current_best_idx = max(range(len(fitness_scores)), key=lambda i: fitness_scores[i])
        if fitness_scores[current_best_idx] > best_fitness:
            best_fitness = fitness_scores[current_best_idx]
            best_solution = population[current_best_idx][:]

        fitness_history.append(best_fitness)

        new_population = []
        for _ in range(POPULATION_SIZE // 2):
            parent1 = tournament_selection(population, fitness_scores)
            parent2 = tournament_selection(population, fitness_scores)
            child1, child2 = single_point_crossover(parent1, parent2, CROSSOVER_RATE)
            child1 = mutate(child1, MUTATION_RATE)
            child2 = mutate(child2, MUTATION_RATE)
            new_population.extend([child1, child2])

        population = new_population

    theoretical_best_x = 0.851190
    theoretical_best_f = fitness_function(theoretical_best_x)

    ga_found_x = decode(best_solution)

    print("\n" + "=" * 55)
    print("        OPTIMIZATION RESULTS vs BEST CASE              ")
    print("=" * 55)
    print(f"GA Found Chromosome : {best_solution}")
    print(f"GA Found x Value    : {ga_found_x:.6f}")
    print(f"GA Found Best f(x)  : {best_fitness:.6f}")
    print("-" * 55)
    print(f"THEORETICAL BEST CASE:")
    print(f"Best Target x Value : {theoretical_best_x:.6f}")
    print(f"Global Max f(x)     : {theoretical_best_f:.6f}")
    print(f"GA Accuracy/Yield   : {(best_fitness / theoretical_best_f) * 100:.2f}%")
    print("=" * 55)

    plt.figure(figsize=(8, 4))
    plt.plot(range(NUM_GENERATIONS), fitness_history, color='crimson', linewidth=2, label="GA Fitness")
    plt.axhline(y=theoretical_best_f, color='navy', linestyle='--', label="Theoretical Best Case")
    plt.title("Genetic Algorithm Convergence vs Theoretical Best Case")
    plt.xlabel("Generation")
    plt.ylabel("Fitness Score")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()

if __name__ == "__main__":
    run_genetic_algorithm()
