# Fixed-path TTC experiments · December 2, 2026

## Two-vehicle full-path replay

The swept safety controller was evaluated on 125,932 vehicle pairs. The TTC and fixed discount variants shared the candidate set and execution checks. The main table includes both action spaces, MPC, human replay, and a separate matched subset for the fixed-release baseline. [Protocol](../../fixed_path_replay.md) · [Main table](two-car/main_metrics.csv) · [Paired discount comparison](two-car/ttc_vs_fixed_paired.json) · [Contact severity](two-car/swept_contact_severity.json)

## Two-vehicle proposal scoring pilot

The pilot uses 4,096 vehicle pairs, sampled as 512 pairs from each of eight shards. It tests the existing discount formulations and scores alternative longitudinal offers by additional travel time and predicted entry into a 2 m body-clearance buffer. A flat penalty applies the same cost to any predicted entry. The timed penalty is larger when entry is predicted sooner. The selected offer still passes the swept execution checks.

| Smallest observed clearance below 2 m | Continuous | Discrete |
| --- | ---: | ---: |
| Fixed discount | 581 | 528 |
| Fixed discount with flat buffer penalty | 221 | 214 |
| Fixed discount with timed buffer penalty | 204 | 208 |

Each tested variant recorded the same 6 contacts, 45 near misses at the 1 m threshold, and 4,087 contact-free completions per action space. Relative to fixed discount, the timed penalty added a mean 2.8 ms in continuous control and 4.7 ms in discrete control among common contact-free completions. [Proposal comparison](two-car/formula_comparison.json) · [Discount probe](two-car/discount_probe.json) · [Discount parameter sweep](two-car/alpha_sensitivity.json)

Prepare the eight fixed-path input shards and complete the swept full-path replay as described in the [reproduction instructions](../../fixed_path_replay.md#reproduce-locally). From the repository root, run with NumPy, pandas, and MinGW g++ available.

```powershell
python test/ttc_proposal/replay_probe.py
python test/ttc_proposal/run_sweep.py
python test/ttc_proposal/compare_formulas.py
```

The parameter sweep supplies the sample and baseline comparisons for proposal scoring. The commands write compiled libraries, per-pair results, and summaries under `Result/full_path_ttc_swept_15mps/`.

## Multi-vehicle replay

The network study covers 6,448 groups with 3 to 16 vehicles. The ZS study evaluates directed three-vehicle merging and includes a comparison through the same mapped merge boundary. [Network study and reproduction commands](multicar/report.md) · [ZS study and reproduction commands](zs-three-car/report.md) · [December 4 briefing](../../reports/2026-12-04/12.4.md)
