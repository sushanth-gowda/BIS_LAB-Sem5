import numpy as np

def fitness_function(x):
    return x**2 - 4*x + 4

GRID_ROWS, GRID_COLS = 10, 10  
NUM_ITERATIONS = 100           
X_MIN, X_MAX = -10.0, 10.0     

grid = np.random.uniform(X_MIN, X_MAX, size=(GRID_ROWS, GRID_COLS))

def get_3x3_neighborhood(matrix, r, c):
    """Extracts the 3x3 neighborhood around cell (r, c)."""
    r_start, r_end = max(0, r - 1), min(matrix.shape[0], r + 2)
    c_start, c_end = max(0, c - 1), min(matrix.shape[1], c + 2)
    return matrix[r_start:r_end, c_start:c_end]

global_best_x = None
global_best_fitness = float('inf')

for gen in range(1, NUM_ITERATIONS + 1):
    fitness_grid = fitness_function(grid)

    min_idx = np.unravel_index(np.argmin(fitness_grid), fitness_grid.shape)
    current_best_fitness = fitness_grid[min_idx]

    if current_best_fitness < global_best_fitness:
        global_best_fitness = current_best_fitness
        global_best_x = grid[min_idx]

    new_grid = np.copy(grid)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            neighborhood = get_3x3_neighborhood(grid, r, c)
            neighbor_fitness = fitness_function(neighborhood)

            best_neighbor_idx = np.unravel_index(np.argmin(neighbor_fitness), neighbor_fitness.shape)
            best_neighbor_val = neighborhood[best_neighbor_idx]

            new_state = 0.5 * (grid[r, c] + best_neighbor_val) + np.random.normal(0, 0.05)
            new_grid[r, c] = new_state

    grid = np.clip(new_grid, X_MIN, X_MAX)

print(f"Execution complete after {NUM_ITERATIONS} iterations.")
print(f"Best solution found (x): {global_best_x:.6f}")
print(f"Minimum value f(x):      {global_best_fitness:.6f}")
