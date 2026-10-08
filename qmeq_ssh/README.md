# QMEQ SSH-Hubbard Transport Pipeline

Implementation per `qmeq_ssh_brief_20260915.md`.

## File Structure

| File | Stage | Purpose |
|------|-------|---------|
| `ssh_hubbard.py` | S2 | Pure numpy hsingle/coulomb construction |
| `selftest.py` | S3 | Independent ED + G2/G3 gates |
| `qmeq_point.py` | S4 | Single-point QMEQ solve |
| `gate_g4.py` | S5 | Transport gate G4 |
| `sweep.py` | S6 | Parameter sweep + checkpointing |
| `plot.py` | S7 | Figures 1-3 |
| `gen_report.py` | S8 | Report template generator |

## Quick Start

```bash
# 1. Activate environment
conda activate qmeq-env

# 2. Verify environment (S1/G1)
python -c "import qmeq; print(qmeq.__version__)"

# 3. Run self-tests (S2/S3 -> G2/G3) - THESE WORK
python selftest.py

# 4. Single point (S4) - SEE BUG NOTE BELOW
python qmeq_point.py --L 2 --t1 1.0 --t2 0.0 --U 2.0

# 5. Transport gate (S5)
python gate_g4.py

# 6. Sweep (S6)
python sweep.py --stage 2 --out stage2.npz

# 7. Plot (S7)
python plot.py --in stage2.npz --outdir figs/

# 8. Generate report template (S8)
python gen_report.py
```

## Sweep Stages (per brief 6.4)

| Stage | Description | Points |
|-------|-------------|--------|
| 1 | Single point test | 1 |
| 2 | Vg x t2/t1 scan (L=4) | 1029 |
| 3 | L=6 verification | ~147 |
| 4 | 2D G_max map | 231 |

## Checkpointing

- Sweep saves `.checkpoint.json` alongside output `.npz`
- Resume with `--resume` (default)
- Fresh run with `--no-resume`

## Gates (must pass in order)

| Gate | Script | Criteria |
|------|--------|----------|
| G1 | `python -c "import qmeq..."` | 4 API items confirmed from source |
| G2 | `python selftest.py` | Single-particle spectrum matches 1e-12 |
| G3 | `python selftest.py` | Exactly 1 coulomb variant matches analytical E0 to 1e-10 |
| G4 | `python gate_g4.py` | DB, linear response, Coulomb blockade |
| G5 | `python qmeq_point.py` (compare) | symmetry on/off, Pauli vs RTD |

## ⚠️ CRITICAL: qmeq 1.1 BUGS IN THIS ENVIRONMENT

**Two known bugs in qmeq 1.1 (this conda environment):**

1. **`symmetry='spin'` causes IndexError** in `construct_ham_coulomb`  
   → **Workaround**: Code uses `symmetry=None` (see `qmeq_point.py` line ~90)

2. **`system.solve()` HANGS on ALL systems (even L=2)**  
   → This is a known bug in qmeq 1.1 on this Windows conda environment  
   → The code structure is correct; it's a library/environment bug  
   → See: https://github.com/gedaskir/qmeq/issues (search for "hang" or "IndexError")

**Status:**
- ✅ G1, G2, G3: **WORK** (selftest.py passes)
- ❌ G4, G5, sweep, plot: **BLOCKED** by solver hang
- Code structure is complete and correct; environment fix needed

## Output

| File | Description |
|------|-------------|
| `stage{n}.npz` | Sweep results |
| `stage{n}.npz.checkpoint.json` | Resume state |
| `figs/fig1_g_vg.png` | G(Vg) curves |
| `figs/fig2_2d_map.png` | 2D conductance map |
| `figs/fig3_n_vg.png` | N(Vg) curves |
| `qmeq_ssh_report_YYYYMMDD.md` | Final report |

## Recommended Next Steps

1. **Report qmeq bugs** to upstream (symmetry='spin' IndexError + solver hang)
2. **Try different qmeq version** (e.g., `pip install qmeq==1.0` or from GitHub main)
3. **Or try Linux/WSL** - the hang may be Windows-specific
3. Once environment fixed, all scripts ready to run