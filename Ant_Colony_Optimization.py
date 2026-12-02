import numpy as np

class AntSystemQAP:
    
    def __init__(self, distance_matrix, flow_matrix, n_ants=15, n_iterations=100,
                 alpha=1.0, beta=1.0, rho=0.5, tau_0=0.1, Q=100.0):
        self.D = np.array(distance_matrix, dtype=float)
        self.F = np.array(flow_matrix, dtype=float)
        self.n = len(distance_matrix)

        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.tau_0 = tau_0
        self.Q = Q

        F_pot = np.sum(self.F, axis=1)
        D_pot = np.sum(self.D, axis=1)

        S = np.outer(F_pot, D_pot)
        self.eta = np.zeros_like(S, dtype=float)
        mask = S > 0
        self.eta[mask] = 1.0 / S[mask]
        self.eta[~mask] = 1e-6 

        self.tau = np.ones((self.n, self.n)) * self.tau_0

        self.facility_order = np.argsort(-F_pot)

    def compute_cost(self, solution):
      
        cost = 0.0
        for i in range(self.n):
            for j in range(self.n):
                cost += self.F[i, j] * self.D[solution[i], solution[j]]
        return cost

    def solve(self):
        best_solution = None
        best_cost = float('inf')

        for iteration in range(self.n_iterations):
            solutions = []
            costs = []

            for ant in range(self.n_ants):
                solution = [-1] * self.n
                unassigned_locations = set(range(self.n))

                for fac in self.facility_order:
                    avail_locs = list(unassigned_locations)

                    probs = []
                    for loc in avail_locs:
                        tau_val = self.tau[fac, loc] ** self.alpha
                        eta_val = self.eta[fac, loc] ** self.beta
                        probs.append(tau_val * eta_val)

                    probs = np.array(probs)
                    prob_sum = probs.sum()
                    if prob_sum > 0:
                        probs /= prob_sum
                    else:
                        probs = np.ones(len(avail_locs)) / len(avail_locs)

                    chosen_loc = np.random.choice(avail_locs, p=probs)
                    solution[fac] = chosen_loc
                    unassigned_locations.remove(chosen_loc)

                cost = self.compute_cost(solution)
                solutions.append(solution)
                costs.append(cost)

                if cost < best_cost:
                    best_cost = cost
                    best_solution = list(solution)

            self.tau *= (1.0 - self.rho)

            for sol, cost in zip(solutions, costs):
                delta_tau = self.Q / cost
                for fac, loc in enumerate(sol):
                    self.tau[fac, loc] += delta_tau

        return best_solution, best_cost


def get_positive_int(prompt):
    """Utility to prompt for a positive integer input."""
    while True:
        try:
            val = int(input(prompt))
            if val > 1:
                return val
            print("Please enter an integer greater than 1.")
        except ValueError:
            print("Invalid input! Please enter a valid integer.")

def input_manual_matrix(n, name):
    """Prompt user to input an N x N matrix row by row."""
    print(f"\n--- Enter {n}x{n} {name} Matrix ---")
    print(f"Provide {n} space-separated numbers per row:")
    matrix = []
    for i in range(n):
        while True:
            try:
                row = list(map(float, input(f"Row {i+1}: ").strip().split()))
                if len(row) != n:
                    print(f"Error: Row must contain exactly {n} values. Try again.")
                    continue
                matrix.append(row)
                break
            except ValueError:
                print("Error: Invalid numbers. Please enter numerical values separated by spaces.")
    return matrix

def generate_random_matrices(n):
    D = np.random.randint(1, 51, size=(n, n)).astype(float)
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)

    F = np.random.randint(0, 31, size=(n, n)).astype(float)
    np.fill_diagonal(F, 0.0)

    return D.tolist(), F.tolist()

def print_matrix(name, matrix):
    """Pretty print an N x N matrix."""
    print(f"\n{name} Matrix:")
    for row in matrix:
        print("  [" + " ".join(f"{val:6.1f}" for val in row) + " ]")


def main():
    print("=" * 60)
    print("      Quadratic Assignment Problem (QAP) - ACO Solver      ")
    print("=" * 60)

    n = get_positive_int("\nEnter the number of locations/facilities (N): ")

    print("\nHow would you like to populate the Distance and Flow matrices?")
    print("  [1] Generate randomly based on N")
    print("  [2] Fill manually")

    while True:
        choice = input("Enter choice (1 or 2): ").strip()
        if choice in ['1', '2']:
            break
        print("Invalid choice! Please enter 1 or 2.")

    if choice == '1':
        distance_matrix, flow_matrix = generate_random_matrices(n)
        print("\n--> Matrices generated successfully!")
    else:
        distance_matrix = input_manual_matrix(n, "Distance")
        flow_matrix = input_manual_matrix(n, "Flow")

    print_matrix("Distance", distance_matrix)
    print_matrix("Flow", flow_matrix)

    n_ants = max(10, n * 2)
    n_iterations = 100

    print("\nRunning ACO solver...")
    qap_solver = AntSystemQAP(
        distance_matrix=distance_matrix,
        flow_matrix=flow_matrix,
        n_ants=n_ants,
        n_iterations=n_iterations,
        alpha=1.0,
        beta=1.0,
        rho=0.5,
        tau_0=0.1,
        Q=100.0
    )

    best_assignment, min_cost = qap_solver.solve()

    print("\n" + "=" * 60)
    print("                     OPTIMAL RESULTS                        ")
    print("=" * 60)
    print("Optimal Facility -> Location Assignment:")
    for fac, loc in enumerate(best_assignment):
        print(f"  Facility {fac + 1}  --->  Location {loc + 1}")
    print("-" * 60)
    print(f"Minimum Quadratic Assignment Cost: {min_cost:.2f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
