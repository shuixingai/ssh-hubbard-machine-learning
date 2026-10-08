# S6: Parameter sweep with checkpointing and resume
# Author: auto-generated per qmeq_ssh_brief_20260915.md

import os
import sys
import time
import json
import argparse
import numpy as np
from qmeq_point import solve_Vg_sweep, solve_point

# Stage configurations per brief 6.4
STAGE_CONFIGS = {
    1: {
        'name': 'Single point',
        'L': [4],
        't2_t1': [0.893],
        'U_t1': [2.0],
        'Vg_range': [0.0],
        'kerntype': ['Pauli'],
        'desc': 'L=4, t2/t1=0.893, U/t1=2, Pauli'
    },
    2: {
        'name': 'Vg x t2/t1 scan',
        'L': [4],
        't2_t1': np.linspace(0.5, 1.5, 21).tolist(),
        'U_t1': [2.0],
        'Vg_range': np.linspace(-2, 2, 49).tolist(),
        'kerntype': ['Pauli'],
        'desc': 'L=4, Vg x t2/t1, U/t1=2'
    },
    3: {
        'name': 'L=6 verification',
        'L': [6],
        't2_t1': [0.893, 1.0, 1.12],
        'U_t1': [2.0],
        'Vg_range': np.linspace(-2, 2, 49).tolist(),
        'kerntype': ['Pauli'],
        'desc': 'L=6, few t2/t1 lines'
    },
    4: {
        'name': '2D conductance map',
        'L': [4],
        't2_t1': np.linspace(0.5, 1.5, 21).tolist(),
        'U_t1': np.linspace(0, 4, 11).tolist(),
        'Vg_range': 'max',  # Special: compute G_max over Vg
        'kerntype': ['Pauli'],
        'desc': '2D map G_max(t2/t1, U/t1)'
    }
}


def get_config(stage):
    """Get stage configuration"""
    if stage not in STAGE_CONFIGS:
        raise ValueError(f"Unknown stage: {stage}. Available: {list(STAGE_CONFIGS.keys())}")
    return STAGE_CONFIGS[stage]


def generate_parameter_grid(config):
    """Generate all parameter combinations for a stage"""
    params = []
    for L in config['L']:
        for t2_t1 in config['t2_t1']:
            for U_t1 in config['U_t1']:
                for kt in config.get('kerntype', ['Pauli']):
                    t1 = 1.0  # energy unit
                    t2 = t2_t1 * t1
                    U = U_t1 * t1
                    params.append({
                        'L': L,
                        't1': t1,
                        't2': t2,
                        'U': U,
                        'kerntype': kt,
                        'Vg_range': config['Vg_range']
                    })
    return params


def param_hash(p):
    """Create unique hash for parameter set"""
    return f"L{p['L']}_t2_{p['t2']:.4f}_U_{p['U']:.4f}_{p['kerntype']}"


def load_checkpoint(checkpoint_file):
    """Load existing checkpoint"""
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'r') as f:
            return json.load(f)
    return {'completed': {}, 'failed': {}, 'metadata': {}}


def save_checkpoint(checkpoint_file, data):
    """Save checkpoint atomically"""
    tmp_file = checkpoint_file + '.tmp'
    with open(tmp_file, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp_file, checkpoint_file)


def run_sweep(stage, out_file, resume=True, max_points=None, verbose=True):
    """
    Run parameter sweep with checkpointing.

    Parameters:
        stage : int, stage number (1-4)
        out_file : str, output .npz file
        resume : bool, resume from checkpoint
        max_points : int, limit total points (for testing)
        verbose : bool, print progress

    Returns:
        dict with results
    """
    config = get_config(stage)
    params = generate_parameter_grid(config)
    total_points = len(params)

    if max_points:
        params = params[:max_points]
        total_points = len(params)

    checkpoint_file = out_file + '.checkpoint.json'

    # Load checkpoint
    checkpoint = load_checkpoint(checkpoint_file) if resume else {'completed': {}, 'failed': {}}
    completed = checkpoint.get('completed', {})
    failed = checkpoint.get('failed', {})

    # Results storage
    results = {
        'params': [],
        'Vg': [],
        'I': [],
        'N': [],
        'G': [],
        'success': [],
        'timestamp': [],
        'stage': stage,
        'config': config['desc']
    }

    # Restore from checkpoint
    for phash, res in completed.items():
        results['params'].append(res['params'])
        results['Vg'].append(res['Vg'])
        results['I'].append(res['I'])
        results['N'].append(res['N'])
        results['G'].append(res['G'])
        results['success'].append(res['success'])
        results['timestamp'].append(res['timestamp'])

    start_time = time.time()
    completed_count = len(completed)

    for i, p in enumerate(params):
        phash = param_hash(p)

        if phash in completed:
            if verbose:
                print(f"[{i+1}/{total_points}] {phash} - SKIP (completed)")
            continue

        if phash in failed:
            if verbose:
                print(f"[{i+1}/{total_points}] {phash} - SKIP (previously failed)")
            continue

        L = p['L']
        t1 = p['t1']
        t2 = p['t2']
        U = p['U']
        kt = p['kerntype']
        Vg_range = p['Vg_range']

        if verbose:
            print(f"[{i+1}/{total_points}] {phash} -> running...", flush=True)

        try:
            if Vg_range == 'max':
                # Stage 4: compute G_max over Vg sweep
                # Use a fixed Vg range to find G_max
                Vg_fine = np.linspace(-4, 4, 81)
                res = solve_Vg_sweep(L, t1, t2, U, Vg_fine, kerntype=kt)
                G_max = np.nanmax(res['G']) if np.any(res['success']) else np.nan
                Vg_max = Vg_fine[np.nanargmax(res['G'])] if np.any(res['success']) else np.nan

                result = {
                    'params': p,
                    'Vg': [float(Vg_max)],
                    'I': [0.0],
                    'N': [0.0],
                    'G': [float(G_max)],
                    'success': [True],
                    'timestamp': time.time()
                }
            else:
                # Normal Vg sweep
                res = solve_Vg_sweep(L, t1, t2, U, Vg_range, kerntype=kt)
                result = {
                    'params': p,
                    'Vg': res['Vg'].tolist(),
                    'I': res['I'].tolist(),
                    'N': res['N'].tolist(),
                    'G': res['G'].tolist(),
                    'success': res['success'].tolist(),
                    'timestamp': time.time()
                }

            # Add to results
            results['params'].append(p)
            results['Vg'].extend(result['Vg'])
            results['I'].extend(result['I'])
            results['N'].extend(result['N'])
            results['G'].extend(result['G'])
            results['success'].extend(result['success'])
            results['timestamp'].extend([result['timestamp']] * len(result['Vg']))

            # Update checkpoint
            completed[phash] = result
            completed_count += 1

            # Save checkpoint every 10 points
            if completed_count % 10 == 0:
                save_checkpoint(checkpoint_file, {'completed': completed, 'failed': failed})

            if verbose:
                elapsed = time.time() - start_time
                rate = completed_count / elapsed if elapsed > 0 else 0
                print(f"  -> done (G_max={G_max:.2e})  [{completed_count}/{total_points}, {rate:.2f} pts/s]")

        except Exception as e:
            print(f"  -> FAILED: {e}")
            failed[phash] = {'params': p, 'error': str(e)}
            save_checkpoint(checkpoint_file, {'completed': completed, 'failed': failed})

    # Final save
    save_checkpoint(checkpoint_file, {'completed': completed, 'failed': failed})

    # Save final NPZ
    np.savez(out_file,
             params=results['params'],
             Vg=np.array(results['Vg']),
             I=np.array(results['I']),
             N=np.array(results['N']),
             G=np.array(results['G']),
             success=np.array(results['success']),
             timestamp=np.array(results['timestamp']),
             stage=stage,
             config=config['desc'])

    print(f"\nSweep complete: {completed_count} points, {len(failed)} failed")
    print(f"Results saved to {out_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description='QMEQ SSH sweep with checkpointing')
    parser.add_argument('--stage', type=int, default=2, choices=[1,2,3,4],
                        help='Sweep stage (1-4)')
    parser.add_argument('--out', type=str, default=None,
                        help='Output .npz file (default: stage{stage}.npz)')
    parser.add_argument('--no-resume', action='store_true',
                        help='Do not resume from checkpoint')
    parser.add_argument('--max-pts', type=int, default=None,
                        help='Limit total points (for testing)')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress progress output')

    args = parser.parse_args()

    out_file = args.out or f'stage{args.stage}.npz'

    run_sweep(args.stage, out_file, resume=not args.no_resume,
              max_points=args.max_pts, verbose=not args.quiet)


if __name__ == "__main__":
    main()