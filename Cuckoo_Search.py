import math
import random
from dataclasses import dataclass
from typing import List, Tuple

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


@dataclass
class PVModule:
    module_id: int
    irradiance: float      
    temperature: float     
    v_oc_stc: float = 21.6
    i_sc_stc: float = 8.20
    v_mp_stc: float = 17.5
    i_mp_stc: float = 7.65
    r_series: float = 0.22
    k_i: float = 0.0005    
    k_v: float = -0.0031   

    def __post_init__(self) -> None:
        g_ratio = max(self.irradiance, 1.0) / 1000.0
        delta_t = self.temperature - 25.0

        self.i_sc = self.i_sc_stc * g_ratio * (1.0 + self.k_i * delta_t)
        self.v_t = 0.0257 * ((self.temperature + 273.15) / 298.15) * 36.0
        self.v_oc = max(
            0.5,
            self.v_oc_stc * (1.0 + self.k_v * delta_t) + self.v_t * math.log(g_ratio),
        )
        ratio_im = min(0.99, self.i_mp_stc / self.i_sc_stc)
        self.diode_factor = (
            (self.v_mp_stc + self.i_mp_stc * self.r_series - self.v_oc_stc)
            / (0.0257 * 36.0 * math.log(1.0 - ratio_im))
        )

    def module_voltage(self, current: float) -> float:
        if current >= self.i_sc:
            return 0.0
        if current <= 0.0:
            return self.v_oc
        term = max(1e-12, 1.0 - (current / self.i_sc))
        v = self.v_oc + self.diode_factor * self.v_t * math.log(term) - current * self.r_series
        return max(0.0, v)


def array_voltage_from_current(current: float, modules: List[PVModule]) -> float:
    return sum(m.module_voltage(current) for m in modules)


def evaluate_pv_power(target_v: float, modules: List[PVModule]) -> float:
    v_oc_total = sum(m.v_oc for m in modules)
    if target_v <= 0.0 or target_v >= v_oc_total:
        return 0.0

    i_low = 0.0
    i_high = max(m.i_sc for m in modules)
    for _ in range(32):
        i_mid = 0.5 * (i_low + i_high)
        v_mid = array_voltage_from_current(i_mid, modules)
        if v_mid > target_v:
            i_low = i_mid
        else:
            i_high = i_mid

    i_pv = 0.5 * (i_low + i_high)
    return target_v * i_pv


def compute_mantegna_sigma(beta: float) -> float:
    """Calculate standard deviation sigma_u for Mantegna's Levy flight algorithm."""
    numerator = math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
    denominator = math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
    return (numerator / denominator) ** (1.0 / beta)


def cuckoo_search_mppt(
    modules: List[PVModule],
    num_nests: int = 15,
    pa: float = 0.25,
    max_iter: int = 60,
    alpha: float = 0.15,
    beta: float = 1.5,
    v_dc: float = 240.0,
) -> Tuple[float, float, float, float, List[float], List[float]]:

    v_min = 0.0
    v_max = sum(m.v_oc for m in modules)

    nests = [v_min + (i + 0.5) * (v_max - v_min) / num_nests for i in range(num_nests)]
    fitness = [evaluate_pv_power(v, modules) for v in nests]

    best_idx = max(range(num_nests), key=lambda i: fitness[i])
    best_v = nests[best_idx]
    best_power = fitness[best_idx]

    sigma_u = compute_mantegna_sigma(beta)
    convergence_history = [best_power]

    for _ in range(max_iter):
        for i in range(num_nests):
            u = random.gauss(0.0, sigma_u)
            v = random.gauss(0.0, 1.0)
            levy_step = u / (abs(v) ** (1.0 / beta))

            direction = (nests[i] - best_v) if abs(nests[i] - best_v) > 1e-6 else 0.05 * (v_max - v_min)
            candidate_v = nests[i] + alpha * levy_step * direction
            candidate_v = max(v_min, min(v_max, candidate_v))
            candidate_power = evaluate_pv_power(candidate_v, modules)

            j = random.randint(0, num_nests - 1)
            if candidate_power > fitness[j]:
                nests[j] = candidate_v
                fitness[j] = candidate_power

        ranked_indices = sorted(range(num_nests), key=lambda idx: fitness[idx], reverse=True)
        num_abandoned = max(1, int(pa * num_nests))

        for k in range(num_nests - num_abandoned, num_nests):
            idx = ranked_indices[k]
            if random.random() < pa:
                r1 = random.randint(0, num_nests - 1)
                r2 = random.randint(0, num_nests - 1)
                new_v = nests[idx] + random.random() * (nests[r1] - nests[r2])
                new_v = max(v_min, min(v_max, new_v))
                nests[idx] = new_v
                fitness[idx] = evaluate_pv_power(new_v, modules)

        current_best_idx = max(range(num_nests), key=lambda i: fitness[i])
        if fitness[current_best_idx] > best_power:
            best_v = nests[current_best_idx]
            best_power = fitness[current_best_idx]

        convergence_history.append(best_power)

    best_i = (best_power / best_v) if best_v > 0.0 else 0.0
    best_duty_cycle = max(0.0, min(0.95, 1.0 - (best_v / v_dc)))

    return best_v, best_i, best_duty_cycle, best_power, convergence_history, nests


def reference_grid_search(modules: List[PVModule], steps: int = 2000) -> Tuple[float, float]:
    v_max = sum(m.v_oc for m in modules)
    true_best_v, true_best_p = 0.0, 0.0
    for s in range(1, steps):
        v = (s / steps) * v_max
        p = evaluate_pv_power(v, modules)
        if p > true_best_p:
            true_best_p = p
            true_best_v = v
    return true_best_v, true_best_p


def plot_pv_curve(
    modules: List[PVModule],
    best_v: float,
    best_p: float,
    final_nests: List[float],
) -> None:
    if plt is None:
        print("\n[Note] Install matplotlib (`pip install matplotlib`) to view the P-V graph.")
        return

    v_max = sum(m.v_oc for m in modules)
    num_points = 500
    voltages = [(i / num_points) * v_max for i in range(num_points + 1)]
    powers = [evaluate_pv_power(v, modules) for v in voltages]
    nest_powers = [evaluate_pv_power(v, modules) for v in final_nests]

    plt.figure(figsize=(9, 5.5))
    plt.plot(voltages, powers, color="#1f77b4", linewidth=2.2, label="PV Array P-V Curve")
    plt.scatter(
        final_nests,
        nest_powers,
        color="#ff7f0e",
        s=45,
        zorder=4,
        alpha=0.85,
        label="Final Cuckoo Host Nests",
    )
    plt.scatter(
        [best_v],
        [best_p],
        color="#d62728",
        marker="*",
        s=220,
        zorder=5,
        label=f"Tracked GMPP ({best_v:.2f} V, {best_p:.2f} W)",
    )

    plt.annotate(
        f"GMPP\n({best_v:.2f} V, {best_p:.2f} W)",
        xy=(best_v, best_p),
        xytext=(best_v + 0.04 * v_max, best_p * 0.90),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        fontsize=9.5,
        fontweight="bold",
        color="#d62728",
    )

    plt.title(f"PV Array P-V Characteristic Curve ({len(modules)} Series Modules)", fontsize=12, fontweight="bold")
    plt.xlabel("Array Terminal Voltage $V_{pv}$ (V)", fontsize=10.5)
    plt.ylabel("Array Output Power $P_{pv}$ (W)", fontsize=10.5)
    plt.xlim(0, v_max * 1.03)
    plt.ylim(0, max(powers) * 1.15 if max(powers) > 0 else 10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.show()


def print_module_table(modules: List[PVModule]) -> None:
    print("\n" + "=" * 72)
    print(f"{'Module':<10} {'Irradiance (W/m^2)':<20} {'Temp (C)':<12} {'Eff. V_oc (V)':<15} {'Eff. I_sc (A)':<15}")
    print("-" * 72)
    for m in modules:
        print(
            f"PV-{m.module_id:<7} {m.irradiance:<20.1f} {m.temperature:<12.1f} "
            f"{m.v_oc:<15.2f} {m.i_sc:<15.2f}"
        )
    print("=" * 72)


def main() -> None:
    print("=== Cuckoo Search MPPT Solver for Series-Connected PV Systems ===")

    while True:
        try:
            n = int(input("\nEnter problem size N (number of series PV modules, e.g., 1 to 10): ").strip())
            if n >= 1:
                break
            print("Please enter a positive integer N >= 1.")
        except ValueError:
            print("Invalid input. Enter an integer.")

    print("\nSelect input mode:")
    print("  [1] Generate random irradiance & temperature profile (simulating partial shading)")
    print("  [2] Enter irradiance (W/m^2) and temperature (C) manually for each module")

    while True:
        choice = input("Enter choice [1 or 2]: ").strip()
        if choice in ("1", "2"):
            break
        print("Invalid choice. Please enter 1 or 2.")

    modules: List[PVModule] = []
    if choice == "1":
        for i in range(1, n + 1):
            g = round(random.uniform(250.0, 1000.0), 1)
            t = round(random.uniform(18.0, 45.0), 1)
            modules.append(PVModule(module_id=i, irradiance=g, temperature=t))
    else:
        for i in range(1, n + 1):
            while True:
                try:
                    g = float(input(f"  Module {i} Irradiance G_{i} (W/m^2, e.g., 1000): ").strip())
                    t = float(input(f"  Module {i} Temperature T_{i} (Celsius, e.g., 25): ").strip())
                    if g > 0:
                        modules.append(PVModule(module_id=i, irradiance=g, temperature=t))
                        break
                    print("  Irradiance must be > 0.")
                except ValueError:
                    print("  Invalid numeric input. Try again.")

    print_module_table(modules)

    v_dc = max(240.0, sum(m.v_oc for m in modules) * 1.5)
    num_nests = max(15, 4 * n)
    max_iter = 60

    print(f"\nRunning Cuckoo Search MPPT (Nests={num_nests}, Pa=0.25, MaxIter={max_iter}, V_dc={v_dc:.1f} V)...")
    best_v, best_i, best_d, best_p, history, final_nests = cuckoo_search_mppt(
        modules=modules,
        num_nests=num_nests,
        pa=0.25,
        max_iter=max_iter,
        alpha=0.15,
        beta=1.5,
        v_dc=v_dc,
    )

    ref_v, ref_p = reference_grid_search(modules)
    tracking_efficiency = (best_p / ref_p * 100.0) if ref_p > 0.0 else 100.0

    print("\n--- Optimal MPPT Tracking Results ---")
    print(f"Optimal Array Voltage (V_mpp) : {best_v:.4f} V")
    print(f"Optimal Array Current (I_mpp) : {best_i:.4f} A")
    print(f"Boost Converter Duty Cycle (D): {best_d:.4f} ({best_d * 100:.2f}%)")
    print(f"Maximum Tracked Power (P_max) : {best_p:.4f} W")
    print(f"Reference Global Peak (Sweep) : {ref_p:.4f} W at {ref_v:.4f} V")
    print(f"GMPP Tracking Efficiency      : {tracking_efficiency:.2f}%")
    print(f"Initial -> Final Best Power   : {history[0]:.2f} W -> {history[-1]:.2f} W")

    plot_pv_curve(modules, best_v, best_p, final_nests)


if __name__ == "__main__":
    main()
