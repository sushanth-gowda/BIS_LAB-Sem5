import random

def fitness_function(x):
    return (x - 5) ** 2

def grey_wolf_optimizer(N=30, MaxIter=100, lower_bound=-10, upper_bound=10):
    X = [random.uniform(lower_bound, upper_bound) for _ in range(N)]
    a = 2

    for t in range(1, MaxIter + 1):
        fitness = [fitness_function(x) for x in X]

        sorted_indices = sorted(range(N), key=lambda i: fitness[i])

        A = X[sorted_indices[0]]
        B = X[sorted_indices[1]]
        D = X[sorted_indices[2]]
        a = 2 - 2 * (t / MaxIter)

        for i in range(N):
            r1 = random.random()
            r2 = random.random()
            A1 = 2 * a * r1 - a
            C1 = 2 * r2
            DA = abs(C1 * A - X[i])
            X1 = A - A1 * DA

            r1 = random.random()
            r2 = random.random()
            A2 = 2 * a * r1 - a
            C2 = 2 * r2
            DB = abs(C2 * B - X[i])
            X2 = B - A2 * DB

            r1 = random.random()
            r2 = random.random()
            A3 = 2 * a * r1 - a
            C3 = 2 * r2
            DD = abs(C3 * D - X[i])
            X3 = D - A3 * DD

            X[i] = (X1 + X2 + X3) / 3

    return A, fitness_function(A)

if __name__ == "__main__":
    best_solution, best_fitness = grey_wolf_optimizer(N=30, MaxIter=100)
    print(f"Best Solution: {best_solution}")
    print(f"Best Fitness: {best_fitness}")
