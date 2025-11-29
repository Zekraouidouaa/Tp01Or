
"""
Knapsack experiments (deterministic + randomized) for n = 50 and n = 100
Uses dataset:
 - data/knapPI_1_500_1000_1_items.csv
 - data/knapPI_1_500_1000_1_info.csv

Capacity B is read from the info CSV (expected 2543).
Runs:
 - Deterministic: first n items
 - Randomized: 5 samples of size n for seeds 0..4

Solvers:
 - Exact: 0/1 ILP using PuLP
 - Greedy: sort by profit/weight ratio and pack

Outputs:
 - Per-run: selected indices, count, objective Z, CPU time
 - Randomized: mean ± std across seeds
 - Tables printed and results saved to results.csv
"""

import csv
import os
import time
import math
import statistics
import subprocess
import sys
from pathlib import Path

# Ensure PuLP is available (install if missing)
try:
    import pulp
except Exception:
    print("PuLP not found - installing pulp...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pulp"])
    import pulp

import random

# --- Config / paths ---
ROOT = Path('.')  # adjust if needed; assume you run from repo root where data/ exists
ITEMS_CSV = ROOT / 'data' / 'knapPI_1_500_1000_1_items.csv'
INFO_CSV = ROOT / 'data' / 'knapPI_1_500_1000_1_info.csv'
RESULTS_CSV = ROOT / 'results.csv'  # optional save
SEEDS = list(range(5))  # 0..4
NS = [50, 100]  # experiment sizes

# --- Utility functions ---
def load_items(items_csv):
    """
    Load items CSV. Expected columns:
    item, price, weight, sol
    Returns lists: indices (1-based), profits (v), weights (w)
    """
    indices = []
    profits = []
    weights = []
    with open(items_csv, newline='') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            # skip header heuristically if non-numeric first column
            try:
                item = int(row[0].strip())
                price = float(row[1].strip())
                weight = float(row[2].strip())
            except Exception:
                # skip header / malformed
                continue
            indices.append(item)
            profits.append(price)
            weights.append(int(weight))
    return indices, profits, weights

def load_info(info_csv):
    """
    Load info CSV - expects lines like 'n, 500' and 'c, 2543'
    Returns dict of key->value
    """
    info = {}
    with open(info_csv, newline='') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            key = row[0].strip()
            val = row[1].strip() if len(row) > 1 else ''
            # try int
            try:
                ival = int(float(val))
                info[key] = ival
            except Exception:
                info[key] = val
    return info

# Exact solver using PuLP (binary ILP)
def solve_exact(profits, weights, capacity, indices):
    """
    profits, weights: lists for the items considered
    indices: original item indices (for reporting)
    Returns: selected_indices (list), Z (objective), cpu_time (s)
    """
    n = len(profits)
    prob = pulp.LpProblem('knapsack', pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{i}", cat='Binary') for i in range(n)]
    # objective
    prob += pulp.lpSum(profits[i] * x[i] for i in range(n))
    # capacity constraint
    prob += pulp.lpSum(weights[i] * x[i] for i in range(n)) <= capacity
    # solve and time
    start = time.perf_counter()
    # Use default solver (CBC) that comes with PuLP
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    end = time.perf_counter()
    cpu = end - start
    selected = [indices[i] for i in range(n) if pulp.value(x[i]) is not None and pulp.value(x[i]) > 0.5]
    Z = sum(profits[i] for i in range(n) if pulp.value(x[i]) is not None and pulp.value(x[i]) > 0.5)
    return selected, Z, cpu

# Greedy by profit/weight ratio
def solve_greedy(profits, weights, capacity, indices):
    """
    Classic greedy: sort items by profit/weight desc and add while fits.
    Returns selected_indices, Z, cpu_time
    """
    start = time.perf_counter()
    items = list(range(len(profits)))
    # avoid division by zero
    ratios = [(profits[i] / weights[i]) if weights[i] > 0 else float('inf') for i in items]
    sorted_items = sorted(items, key=lambda i: ratios[i], reverse=True)
    remaining = capacity
    selected = []
    Z = 0.0
    for i in sorted_items:
        if weights[i] <= remaining:
            selected.append(indices[i])
            remaining -= weights[i]
            Z += profits[i]
    end = time.perf_counter()
    cpu = end - start
    return selected, Z, cpu

# Run one experiment (deterministic or one randomized sample)
def run_one_run(method_fn, profits, weights, capacity, indices):
    # method_fn is either solve_exact or solve_greedy
    selected, Z, cpu = method_fn(profits, weights, capacity, indices)
    return {
        'selected_indices': selected,
        'selected_count': len(selected),
        'Z': Z,
        'cpu_time': cpu
    }

# Pretty print helpers
def fmt_mean_std(values):
    if not values:
        return "N/A"
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.2f} ± {std:.2f}"

# --- Main experiment flow ---
def main():
    # Load data
    assert ITEMS_CSV.exists(), f"Items CSV not found at {ITEMS_CSV}"
    assert INFO_CSV.exists(), f"Info CSV not found at {INFO_CSV}"
    indices_all, profits_all, weights_all = load_items(ITEMS_CSV)
    info = load_info(INFO_CSV)
    capacity = info.get('c') or info.get('C') or info.get('capacity')
    if capacity is None:
        raise ValueError("Capacity not found in info CSV")
    print(f"Loaded {len(indices_all)} items. Capacity from info file: B = {capacity}")
    # Verify capacity requested
    if int(capacity) != 2543:
        print("Warning: capacity from info file is not 2543 as requested. Using value from file anyway.")
    else:
        print("Confirmed B = 2543 (from info file).")

    # Prepare results storage
    rows = []  # will be saved to CSV: per-run rows
    summary_lines = []

    for n in NS:
        print("\n")
        # --- Deterministic: first n items ---
        det_indices = indices_all[:n]
        det_profits = profits_all[:n]
        det_weights = weights_all[:n]

        # Exact
        det_exact = run_one_run(solve_exact, det_profits, det_weights, capacity, det_indices)
        det_exact['n'] = n
        det_exact['experiment'] = 'deterministic'
        det_exact['method'] = 'Exact'
        det_exact['seed'] = 'det'
        det_exact['gap_pct'] = 0.0  # exact
        rows.append(det_exact)

        # Greedy
        det_greedy = run_one_run(solve_greedy, det_profits, det_weights, capacity, det_indices)
        det_greedy['n'] = n
        det_greedy['experiment'] = 'deterministic'
        det_greedy['method'] = 'Greedy'
        det_greedy['seed'] = 'det'
        det_greedy['gap_pct'] = (det_exact['Z'] - det_greedy['Z']) / det_exact['Z'] * 100 if det_exact['Z'] > 0 else float('nan')
        rows.append(det_greedy)

        # Print deterministic table rows
        print(f"\n{'='*80}")
        print(f"RESULTS FOR n = {n} (Deterministic - first {n} items)")
        print(f"{'='*80}")
        print(f"{'Method':<15} {'Selected Items':<18} {'Profit (Z)':<15} {'CPU Time (s)':<18} {'Gap (%)':<12}")
        print(f"{'-'*80}")
        print(f"{'Exact':<15} {det_exact['selected_count']:<18} {det_exact['Z']:<15.2f} {det_exact['cpu_time']:<18.6f} {0.0:<12.2f}")
        print(f"{'Heuristic':<15} {det_greedy['selected_count']:<18} {det_greedy['Z']:<15.2f} {det_greedy['cpu_time']:<18.6f} {det_greedy['gap_pct']:<12.2f}")
        print(f"{'='*80}")
        print(f"\nSelected indices:")
        print(f"  Exact:     {det_exact['selected_indices']}")
        print(f"  Heuristic: {det_greedy['selected_indices']}")

        # --- Randomized: 5 seeds ---
        rand_exact_Z = []
        rand_exact_counts = []
        rand_exact_cpu = []
        rand_greedy_Z = []
        rand_greedy_counts = []
        rand_greedy_cpu = []
        rand_gaps = []

        print("\nRandomized experiments (sampling random items, seeds 0-4)...")
        for seed in SEEDS:
            random.seed(seed)
            # sample indices without replacement from full dataset (1..500)
            sampled_positions = random.sample(range(len(indices_all)), n)
            # maintain original indices (1-based labels) and corresponding profits/weights
            sampled_indices = [indices_all[i] for i in sampled_positions]
            sampled_profits = [profits_all[i] for i in sampled_positions]
            sampled_weights = [weights_all[i] for i in sampled_positions]

            # Exact
            e = run_one_run(solve_exact, sampled_profits, sampled_weights, capacity, sampled_indices)
            e_row = {
                'n': n,
                'experiment': 'random',
                'method': 'Exact',
                'seed': seed,
                'selected_indices': e['selected_indices'],
                'selected_count': e['selected_count'],
                'Z': e['Z'],
                'cpu_time': e['cpu_time'],
                'gap_pct': 0.0
            }
            rows.append(e_row)
            rand_exact_Z.append(e['Z'])
            rand_exact_counts.append(e['selected_count'])
            rand_exact_cpu.append(e['cpu_time'])

            # Greedy
            g = run_one_run(solve_greedy, sampled_profits, sampled_weights, capacity, sampled_indices)
            gap = (e['Z'] - g['Z']) / e['Z'] * 100 if e['Z'] > 0 else float('nan')
            g_row = {
                'n': n,
                'experiment': 'random',
                'method': 'Greedy',
                'seed': seed,
                'selected_indices': g['selected_indices'],
                'selected_count': g['selected_count'],
                'Z': g['Z'],
                'cpu_time': g['cpu_time'],
                'gap_pct': gap
            }
            rows.append(g_row)
            rand_greedy_Z.append(g['Z'])
            rand_greedy_counts.append(g['selected_count'])
            rand_greedy_cpu.append(g['cpu_time'])
            rand_gaps.append(gap if not math.isnan(gap) else 0.0)

            # Print per-seed brief (compact)
            print(f"  Seed {seed}: Exact Z={e['Z']:.0f} ({e['selected_count']} items, {e['cpu_time']:.4f}s) | Heuristic Z={g['Z']:.0f} ({g['selected_count']} items, {g['cpu_time']:.4f}s, Gap={gap:.2f}%)")

        # Summarize randomized results (means ± std)
        print(f"\n{'='*80}")
        print(f"RESULTS FOR n = {n} (Randomized - 5 samples with seeds 0-4)")
        print(f"{'='*80}")
        print(f"{'Method':<15} {'Selected Items':<18} {'Profit (Z)':<15} {'CPU Time (s)':<18} {'Gap (%)':<12}")
        print(f"{'-'*80}")
        
        # Exact summary
        ex_count_mean = statistics.mean(rand_exact_counts)
        ex_count_std = statistics.stdev(rand_exact_counts) if len(rand_exact_counts) > 1 else 0.0
        ex_Z_mean = statistics.mean(rand_exact_Z)
        ex_Z_std = statistics.stdev(rand_exact_Z) if len(rand_exact_Z) > 1 else 0.0
        ex_cpu_mean = statistics.mean(rand_exact_cpu)
        ex_cpu_std = statistics.stdev(rand_exact_cpu) if len(rand_exact_cpu) > 1 else 0.0
        print(f"{'Exact':<15} {f'{ex_count_mean:.1f} ± {ex_count_std:.1f}':<18} {f'{ex_Z_mean:.2f} ± {ex_Z_std:.2f}':<15} {f'{ex_cpu_mean:.4f} ± {ex_cpu_std:.4f}':<18} {'0.00':<12}")

        # Greedy summary
        g_count_mean = statistics.mean(rand_greedy_counts)
        g_count_std = statistics.stdev(rand_greedy_counts) if len(rand_greedy_counts) > 1 else 0.0
        g_Z_mean = statistics.mean(rand_greedy_Z)
        g_Z_std = statistics.stdev(rand_greedy_Z) if len(rand_greedy_Z) > 1 else 0.0
        g_cpu_mean = statistics.mean(rand_greedy_cpu)
        g_cpu_std = statistics.stdev(rand_greedy_cpu) if len(rand_greedy_cpu) > 1 else 0.0
        gap_mean = statistics.mean(rand_gaps)
        gap_std = statistics.stdev(rand_gaps) if len(rand_gaps) > 1 else 0.0
        print(f"{'Heuristic':<15} {f'{g_count_mean:.1f} ± {g_count_std:.1f}':<18} {f'{g_Z_mean:.2f} ± {g_Z_std:.2f}':<15} {f'{g_cpu_mean:.4f} ± {g_cpu_std:.4f}':<18} {f'{gap_mean:.2f}':<12}")
        print(f"{'='*80}\n")

    # Save results.csv (detailed per-run results)
    # Columns: n, experiment, method, seed, selected_count, Z, cpu_time, gap_pct, selected_indices
    with open(RESULTS_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['n','experiment','method','seed','selected_count','Z','cpu_time','gap_pct','selected_indices'])
        for r in rows:
            writer.writerow([
                r.get('n'),
                r.get('experiment'),
                r.get('method'),
                r.get('seed'),
                r.get('selected_count'),
                f"{r.get('Z'):.2f}",
                f"{r.get('cpu_time'):.6f}",
                f"{r.get('gap_pct'):.6f}" if r.get('gap_pct') is not None else '',
                " ".join(map(str, r.get('selected_indices', [])))
            ])
    print(f"\nDetailed per-run results saved to: {RESULTS_CSV}")

    # Short discussion (student-level)
    print("\n" + "="*60)
    print("SHORT DISCUSSION:")
    print(" - CPU time: Exact solver CPU time increases with n (more variables + constraints), greedy is extremely fast and scales near-linearly.")
    print(" - Gap: For these runs, greedy often achieves a solution close to optimal but can have a non-zero gap; the average gap (randomized) is reported above per n.")
    print(" - From n=50 to n=100 we typically expect exact solver time to increase (possibly more than linear) while greedy remains fast; gap may increase or decrease depending on item distribution but often stays modest.")
    print(" - Practical recommendation: For larger n (hundreds/thousands), use greedy or other approximation/metaheuristics for quick solutions; use exact ILP only when optimality is required and instance size permits or use specialized dynamic programming/branch-and-bound tuned solvers.")
    print("="*60)

if __name__ == "__main__":
    main()