# S7: Plotting G-Vg curves and 2D conductance maps
# Author: auto-generated per qmeq_ssh_brief_20260915.md

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt


def load_data(npz_file):
    """Load sweep results from .npz file"""
    data = np.load(npz_file, allow_pickle=True)
    return {
        'params': data['params'],
        'Vg': data['Vg'],
        'I': data['I'],
        'N': data['N'],
        'G': data['G'],
        'success': data['success'],
        'stage': int(data['stage']) if 'stage' in data else 2,
        'config': str(data['config']) if 'config' in data else ''
    }


def parse_results(data):
    """
    Parse raw arrays into structured results per parameter set.
    Returns list of dicts, one per parameter combination.
    """
    params = data['params']
    Vg = data['Vg']
    I = data['I']
    N = data['N']
    G = data['G']
    success = data['success']

    # Figure out how many Vg points per param set
    # For stage 1: 1 Vg point per param
    # For stage 2: len(Vg_range) points per param
    # Need to infer from params

    results = []
    idx = 0
    for p in params:
        Vg_range = p.get('Vg_range', [0.0])
        if Vg_range == 'max':
            n_vg = 1
        else:
            n_vg = len(Vg_range)

        vg_slice = Vg[idx:idx+n_vg]
        i_slice = I[idx:idx+n_vg]
        n_slice = N[idx:idx+n_vg]
        g_slice = G[idx:idx+n_vg]
        s_slice = success[idx:idx+n_vg]

        results.append({
            'params': p,
            'Vg': vg_slice,
            'I': i_slice,
            'N': n_slice,
            'G': g_slice,
            'success': s_slice
        })
        idx += n_vg

    return results


def plot_g_vg_curves(results, out_file, title=None):
    """
    Plot 1: Multiple G(Vg) curves on same plot (different t2/t1)
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Group by L and U, plot t2/t1 variations
    plotted = set()
    for r in results:
        p = r['params']
        key = (p['L'], p['U'], p['kerntype'])
        if key in plotted:
            continue
        plotted.add(key)

        # Filter for this group
        group = [r for r in results
                 if (r['params']['L'], r['params']['U'], r['params']['kerntype']) == key]

        # Sort by t2/t1
        group.sort(key=lambda x: x['params']['t2'] / x['params']['t1'])

        for r in group:
            p = r['params']
            vg = r['Vg']
            g = r['G']
            suc = r['success']

            # Only plot successful points
            mask = np.array(suc, dtype=bool)
            if not np.any(mask):
                continue

            t2_t1 = p['t2'] / p['t1']
            label = f'$t_2/t_1={t2_t1:.3f}$'

            ax.plot(np.array(vg)[mask], np.array(g)[mask],
                   'o-', label=label, markersize=4, linewidth=1.5)

    ax.set_xlabel('$V_g$', fontsize=14)
    ax.set_ylabel('Linear conductance $G$', fontsize=14)
    ax.set_title(title or f'$G(V_g)$ curves (L={group[0]["params"]["L"]}, $U={group[0]["params"]["U"]}$)', fontsize=14)
    ax.legend(fontsize=10, ncol=2, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved G(Vg) curves to {out_file}")


def plot_2d_conductance_map(results, out_file, title=None):
    """
    Plot 2: 2D heatmap G_max(t2/t1, U/t1)
    """
    # Extract G_max for each (t2/t1, U/t1) pair
    points = []
    for r in results:
        p = r['params']
        g = r['G']
        suc = r['success']

        if not np.any(suc):
            continue

        # Get max conductance
        mask = np.array(suc, dtype=bool)
        g_vals = np.array(g)[mask]
        g_max = np.nanmax(g_vals)

        t2_t1 = p['t2'] / p['t1']
        u_t1 = p['U'] / p['t1']
        L = p['L']

        points.append({
            't2_t1': t2_t1,
            'u_t1': u_t1,
            'L': L,
            'g_max': g_max
        })

    if not points:
        print("No valid data for 2D map")
        return

    # Create grid
    t2_vals = sorted(set(p['t2_t1'] for p in points))
    u_vals = sorted(set(p['u_t1'] for p in points))

    # Create 2D array for each L
    L_vals = sorted(set(p['L'] for p in points))

    fig, axes = plt.subplots(1, len(L_vals), figsize=(6*len(L_vals), 5), squeeze=False)

    for idx, L in enumerate(L_vals):
        ax = axes[0, idx]
        grid = np.full((len(u_vals), len(t2_vals)), np.nan)

        for p in points:
            if p['L'] != L:
                continue
            i = u_vals.index(p['u_t1'])
            j = t2_vals.index(p['t2_t1'])
            grid[i, j] = p['g_max']

        im = ax.imshow(grid, origin='lower', aspect='auto',
                       extent=[min(t2_vals), max(t2_vals), min(u_vals), max(u_vals)],
                       cmap='viridis', vmin=0)
        ax.set_xlabel('$t_2/t_1$', fontsize=12)
        ax.set_ylabel('$U/t_1$', fontsize=12)
        ax.set_title(f'$L={L}$: $G_{{max}}(t_2/t_1, U/t_1)$', fontsize=12)
        plt.colorbar(im, ax=ax, label='$G_{max}$')

    plt.suptitle(title or '2D Conductance Map: $G_{max}(t_2/t_1, U/t_1)$', fontsize=14)
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved 2D map to {out_file}")


def plot_n_vg(results, out_file, title=None):
    """
    Plot 3 (optional): N(Vg) curves for half-filling identification
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot first few parameter sets
    for i, r in enumerate(results[:6]):
        p = r['params']
        vg = r['Vg']
        n = r['N']
        suc = r['success']

        mask = np.array(suc, dtype=bool)
        if not np.any(mask):
            continue

        t2_t1 = p['t2'] / p['t1']
        u_t1 = p['U'] / p['t1']
        label = f'$t_2/t_1={t2_t1:.2f}, U/t_1={u_t1:.1f}$'

        ax.plot(np.array(vg)[mask], np.array(n)[mask],
               'o-', label=label, markersize=3, linewidth=1)

    ax.set_xlabel('$V_g$', fontsize=14)
    ax.set_ylabel('Particle number $N$', fontsize=14)
    ax.set_title(title or 'Particle number vs gate voltage', fontsize=14)
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=4, color='k', linestyle='--', alpha=0.5, label='Half-filling (L=4)')  # L=4, 2L=8 sites -> half = 4
    ax.axhline(y=6, color='r', linestyle='--', alpha=0.5, label='Half-filling (L=6)')  # L=6 -> half = 6

    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved N(Vg) to {out_file}")


def main():
    parser = argparse.ArgumentParser(description='Plot QMEQ SSH sweep results')
    parser.add_argument('--in', dest='in_file', required=True,
                        help='Input .npz file from sweep.py')
    parser.add_argument('--outdir', default='figs',
                        help='Output directory for figures')
    parser.add_argument('--all', action='store_true',
                        help='Generate all three plots')

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    data = load_data(args.in_file)
    results = parse_results(data)

    print(f"Loaded {len(results)} parameter sets from {args.in_file}")
    print(f"Stage: {data['stage']}, Config: {data['config']}")

    # Plot 1: G(Vg) curves
    plot_g_vg_curves(results,
                     os.path.join(args.outdir, 'fig1_g_vg.png'),
                     title=f'$G(V_g)$ curves ({data["config"]})')

    # Plot 2: 2D map
    plot_2d_conductance_map(results,
                            os.path.join(args.outdir, 'fig2_2d_map.png'),
                            title=f'2D Map ({data["config"]})')

    # Plot 3: N(Vg)
    if args.all:
        plot_n_vg(results,
                  os.path.join(args.outdir, 'fig3_n_vg.png'),
                  title='$N(V_g)$ curves')

    print("All plots generated successfully.")


if __name__ == "__main__":
    main()