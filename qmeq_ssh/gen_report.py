# S8: Report template generator
# Author: auto-generated per qmeq_ssh_brief_20260915.md
# Generates the markdown report template per brief section 8

from datetime import datetime
import os


REPORT_TEMPLATE = """# QMEQ SSH-Hubbard Transport Calculation Report

**Date**: {date}
**Author**: Auto-generated per qmeq_ssh_brief_20260915.md
**Status**: Template — fill in after running gates

---

## 1. Environment

| Item | Value |
|------|-------|
| qmeq version | {qmeq_version} |
| Python version | {python_version} |
| Conda environment | qmeq-env |
| Package path | {qmeq_path} |
| OS | {os_name} |

---

## 2. API Self-Certification (G1)

*Source: qmeq source code / docstring / examples*

### 4.2 Coulomb Index Ordering
```
{coulomb_source}
```

### 4.3 Tunneling / Lead Construction
```
{tunneling_source}
```

### 4.4 Kerntype Valid Strings
```
{kerntype_source}
```

### 4.5 Indexing / Symmetry
```
{indexing_source}
```

---

## 3. Deliverable Files

| File | Lines | Responsibility |
|------|-------|----------------|
| ssh_hubbard.py | {ssh_hubbard_lines} | Pure numpy hsingle/coulomb construction |
| selftest.py | {selftest_lines} | Independent ED + G2/G3 gates |
| qmeq_point.py | {qmeq_point_lines} | Single-point QMEQ solve |
| gate_g4.py | {gate_g4_lines} | Transport gate G4 |
| sweep.py | {sweep_lines} | Parameter grid + checkpointing |
| plot.py | {plot_lines} | Figures 1-3 |
| gen_report.py | {gen_report_lines} | This report generator |

---

## 4. Gate Results (Raw Output)

### G2 — Single-Particle Spectrum
```
{G2_output}
```
**Verdict**: {G2_verdict}

### G3 — Hubbard Dimer Analytical Comparison
```
{G3_output}
```
**Verdict**: {G3_verdict}
**Coulomb variant chosen**: {coulomb_variant} (reason: {variant_reason})

### G4 — Transport Sanity Checks
```
{G4_output}
```
**Verdict**: {G4_verdict}

### G5 — Size/Method Cross-Check
```
{G5_output}
```
**Verdict**: {G5_verdict}

---

## 5. Coulomb Index Adjudication

| Variant | E0 (ED) | Analytical E0 | Diff | Status |
|---------|---------|---------------|------|--------|
| A | {E0_A} | {E0_analytical} | {diff_A} | {status_A} |
| B | {E0_B} | {E0_analytical} | {diff_B} | {status_B} |
| C | {E0_C} | {E0_analytical} | {diff_C} | {status_C} |

**Selected variant**: {coulomb_variant}
**Reason**: {variant_reason}

**hsingle sign convention**: {hsingle_sign_result}

---

## 6. Measured Performance

| Configuration | Kernel | Time/point | Points run | Total time |
|---------------|--------|------------|------------|------------|
| L=4, Pauli | Pauli | {time_L4_Pauli} | {pts_L4_Pauli} | {total_L4_Pauli} |
| L=4, 2vN/RTD | {kernel_2nd} | {time_L4_2nd} | {pts_L4_2nd} | {total_L4_2nd} |
| L=6, Pauli | Pauli | {time_L6_Pauli} | {pts_L6_Pauli} | {total_L6_Pauli} |

---

## 7. Results (Figures)

| Figure | Path | Description |
|--------|------|-------------|
| Fig 1 | {fig1_path} | $G(V_g)$ curves, multiple $t_2/t_1$ |
| Fig 2 | {fig2_path} | 2D map $G_{max}(t_2/t_1, U/t_1)$ |
| Fig 3 | {fig3_path} | $N(V_g)$ curves (optional) |

**Observations** (describe only what is seen, no interpretation):
- Fig 1: {fig1_obs}
- Fig 2: {fig2_obs}
- Fig 3: {fig3_obs}

---

## 8. Deviations from Brief

| # | Deviation | Reason |
|---|-----------|--------|
| 1 | {dev1} | {dev1_reason} |
| 2 | {dev2} | {dev2_reason} |
| ... | ... | ... |

(If none, state "None")

---

## 9. Unresolved / Pending Verification

| # | Item | Status |
|---|------|--------|
| 1 | {pend1} | {pend1_status} |
| 2 | {pend2} | {pend2_status} |
| ... | ... | ... |

(If none, state "None")

---

## 10. Recommendations

1. **Next grid**: {rec_grid}
2. **Method choice**: {rec_method}
3. **Performance**: {rec_perf}
4. **Physics**: {rec_physics}

---

*End of report*
"""


def count_lines(filepath):
    """Count non-empty lines in a file"""
    try:
        with open(filepath, 'r') as f:
            return sum(1 for line in f if line.strip())
    except:
        return 0


def generate_report(output_path, context=None):
    """Generate report with context dict"""
    if context is None:
        context = {}

    # Default context values
    defaults = {
        'date': datetime.now().strftime('%Y-%m-%d'),
        'qmeq_version': 'TODO',
        'python_version': 'TODO',
        'qmeq_path': 'TODO',
        'os_name': 'TODO',
        'ssh_hubbard_lines': count_lines('ssh_hubbard.py'),
        'selftest_lines': count_lines('selftest.py'),
        'qmeq_point_lines': count_lines('qmeq_point.py'),
        'gate_g4_lines': count_lines('gate_g4.py'),
        'sweep_lines': count_lines('sweep.py'),
        'plot_lines': count_lines('plot.py'),
        'gen_report_lines': count_lines('gen_report.py'),
        'coulomb_source': 'TODO: paste qmeq source',
        'tunneling_source': 'TODO: paste qmeq source',
        'kerntype_source': 'TODO: paste qmeq source',
        'indexing_source': 'TODO: paste qmeq source',
        'G2_output': 'TODO: paste raw output',
        'G2_verdict': 'PASS/FAIL',
        'G3_output': 'TODO: paste raw output',
        'G3_verdict': 'PASS/FAIL',
        'coulomb_variant': 'A/B/C',
        'variant_reason': 'TODO',
        'G4_output': 'TODO: paste raw output',
        'G4_verdict': 'PASS/FAIL',
        'G5_output': 'TODO: paste raw output',
        'G5_verdict': 'PASS/FAIL',
        'E0_A': 'TODO',
        'E0_B': 'TODO',
        'E0_C': 'TODO',
        'E0_analytical': 'TODO',
        'diff_A': 'TODO',
        'diff_B': 'TODO',
        'diff_C': 'TODO',
        'status_A': 'PASS/FAIL',
        'status_B': 'PASS/FAIL',
        'status_C': 'PASS/FAIL',
        'coulomb_variant': 'A/B/C',
        'variant_reason': 'TODO',
        'hsingle_sign_result': 'TODO',
        'time_L4_Pauli': 'TODO',
        'pts_L4_Pauli': 'TODO',
        'total_L4_Pauli': 'TODO',
        'kernel_2nd': '2vN/RTD',
        'time_L4_2nd': 'TODO',
        'pts_L4_2nd': 'TODO',
        'total_L4_2nd': 'TODO',
        'time_L6_Pauli': 'TODO',
        'pts_L6_Pauli': 'TODO',
        'total_L6_Pauli': 'TODO',
        'fig1_path': 'figs/fig1_g_vg.png',
        'fig2_path': 'figs/fig2_2d_map.png',
        'fig3_path': 'figs/fig3_n_vg.png',
        'fig1_obs': 'TODO',
        'fig2_obs': 'TODO',
        'fig3_obs': 'TODO',
        'dev1': 'None',
        'dev1_reason': 'N/A',
        'pend1': 'None',
        'pend1_status': 'N/A',
        'rec_grid': 'TODO',
        'rec_method': 'TODO',
        'rec_perf': 'TODO',
        'rec_physics': 'TODO',
    }

    # Merge context
    for k, v in defaults.items():
        context.setdefault(k, v)

    report = REPORT_TEMPLATE.format(**context)

    with open(output_path, 'w') as f:
        f.write(report)

    print(f"Report template written to {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Generate report template')
    parser.add_argument('--out', default=None,
                        help='Output .md file (default: qmeq_ssh_report_YYYYMMDD.md)')
    args = parser.parse_args()

    out = args.out or f'qmeq_ssh_report_{datetime.now().strftime("%Y%m%d")}.md'
    generate_report(out)


if __name__ == "__main__":
    main()