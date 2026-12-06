# Fixed-path two-vehicle replay

Each of the 125,932 vehicle pairs starts at a common observed timestamp. The recorded paths and their individual endpoints define the task. The simulator changes the timing along each path through longitudinal control. The joint completion time is the later of the two first-arrival times. A vehicle leaves the interaction upon reaching its endpoint, so collision and near-miss scoring stops at the first arrival.

Vehicle footprints are oriented rectangles evaluated at the same time. Safety scoring samples them every 0.02 s and at the first arrival. A near miss occurs when an episode's minimum clearance is greater than zero and at most 1 m. A repeated unchanged state during execution counts as a stall.

## Methods

- **Bargaining.** Discrete and continuous offers use either a discount calculated from constant-speed TTC extrapolation or a fixed discount. Both variants replan every 0.4 s. The speed cap is 15 m/s, the discrete target speeds are 7, 10, and 13 m/s, and continuous target speeds span 0–15 m/s.
- **Predictive screening.** The bargaining controller screens offers every 0.2 s over a 12 s forecast. Before executing an offer it checks the swept rectangles along both interpolated paths, including turns between recorded vertices and the exact first exit. A bound on translation and rotation can certify a whole interval. The controller subdivides ambiguous intervals and rejects them if separation remains unresolved. It prefers 1 m clearance and can use physical separation for close starts or narrow passages.
- **Recovery.** Each accepted plan includes a checked continuation to first exit or a joint stop. When a new proposal fails, the controller can follow the saved continuation, compare the two passing orders, or brake. With no certified continuation, it ranks bounded emergency actions for the next 0.4 s by immediate clearance. This last branch can still produce contact. The outcome scorer checks the original 0.02 s grid and first-exit boundary.
- **References.** The two-layer MPC-style controller enumerates and scores paired profiles. Human motion is replayed from the source timestamps. The 5 m fixed-release rule uses 6,107 paired scenes from the earlier common-window comparison. The simulator represents the two selected vehicles and uses their recorded paths, while the human recordings reflect signals and surrounding traffic.

## Full endpoint comparison with swept checks

The December 2 run repeated all 761,699 evaluations. Each of six methods ran on the same 125,932 pairs and the 5 m release reference ran on its original 6,107 pairs. The paired audit matched the episode records of the MPC, human and fixed-release references to the archive.

| Method | Contact, old → new | Near miss, old → new | Contact-free completion, old → new | Stalls, old → new | Mean extra joint time on common contact-free completions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous TTC | 1,969 → 181 | 8,852 → 1,478 | 123,948 → 125,677 | 123 → 171 | 0.025 s |
| Discrete TTC | 1,332 → 181 | 8,475 → 1,469 | 124,499 → 125,679 | 221 → 169 | 0.020 s |
| Continuous fixed discount | 2,051 → 181 | 8,876 → 1,478 | 123,866 → 125,676 | 123 → 172 | 0.023 s |
| Discrete fixed discount | 1,378 → 181 | 8,455 → 1,469 | 124,453 → 125,679 | 221 → 169 | 0.019 s |

All four new bargaining configurations recorded contact on the same 181 pairs (0.144%). Of those, 139 began in contact. The remaining 42 first contacted during execution, including 5 with a pre-contact closing speed of at least 5 m/s. The corresponding high-speed counts were 586 for archived continuous TTC and 549 for archived discrete TTC. All four paired comparisons recorded zero newly affected pairs relative to the corresponding archived configuration.

Per-pair outcomes, paired changes and closing-speed counts are saved under `Result/full_path_ttc_swept_15mps/` in `episodes.csv`, `paired_full.json` and `contact_severity/summary.json`.

The [December 2 results](results/2026-12-02/README.md) include aggregate tables and a separate 4,096-pair pilot that scores candidates by the predicted time to enter a 2 m buffer.

## Archived results from the 0.2 s screen

The six full-cohort methods each evaluate 125,932 pairs. The total contact rate includes the 139 pairs already in contact at initialization (0.110% for each method). Mean joint time uses all pairs in which both vehicles arrived. All rate denominators include every pair evaluated for the method.

| Method | Contact-free completion | Total contact | Lower severity | Higher severity | Near miss | Mean joint time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Continuous TTC | 98.42% | 1.564% | 0.988% | 0.465% | 7.03% | 8.164 s |
| Continuous fixed discount | 98.36% | 1.629% | 0.986% | 0.532% | 7.05% | 8.161 s |
| Discrete TTC | 98.86% | 1.058% | 0.511% | 0.436% | 6.73% | 8.746 s |
| Discrete fixed discount | 98.83% | 1.094% | 0.492% | 0.492% | 6.71% | 8.743 s |
| Two-layer MPC-style baseline | 98.77% | 1.153% | 0.486% | 0.557% | 6.82% | 8.729 s |
| Human replay | 98.22% | 1.781% | 1.479% | 0.192% | 5.09% | 21.736 s |

In the 6,107-pair subset, the 5 m fixed-release reference recorded 15 lower-severity and 46 higher-severity contacts (0.246% and 0.753%), with no initial contacts.

The run recorded 123 stalls with continuous TTC and 221 with discrete TTC. All 221 discrete stalls ended with no feasible candidate, and 18 continuous stalls selected zero target speeds for both cars.

## Reproduce locally

Use Python with NumPy, Shapely 2, and protobuf, together with a Windows C++17 compiler such as MinGW-w64. For the same cohort, prepare the four sets of original recordings and the fixed-path candidate indexes described in the [repository README](../README.md#screen-fixed-paths-for-close-encounters). The Waymo reader uses the selected interactive validation shards in the user's Downloads folder by default. Keep source files, synchronized paths, and episode outputs under their local data and results directories.

From the repository root, build the synchronized windows:

```powershell
python -m traffic_data.fixed_path.build_common_windows index
0..7 | ForEach-Object { python -m traffic_data.fixed_path.build_common_windows build --shard $_ }
python -m traffic_data.fixed_path.build_common_windows combine
```

To run the endpoint comparison with the swept controller, use the following commands.

```powershell
$out = 'Result/full_path_ttc_swept_15mps'
python test/run_full_path_ttc.py init
g++ -std=c++17 -O3 -shared -static-libgcc -static-libstdc++ test/common_window_ttc_kernel.cpp -o "$out/full_path_ttc_kernel.dll"
0..7 | ForEach-Object { python test/run_full_path_ttc.py run --shard $_ }
python test/run_full_path_ttc.py combine
```

Initialization reads the 6,107 eligible pair IDs from the locally archived `Result/common_window_ttc_15mps/episodes.csv`. For a fresh run of the six full-cohort methods alone, pass `--without-fixed-release` to `init`. The full run writes `episodes.csv` and `summary.json` with pairwise comparisons and breakdowns by dataset and road type. Completed shards resume from their saved blocks.

The historical comparison above used `Result/full_path_ttc_15mps`. Use that build directory and pass `--legacy-shield` to all three stages to reproduce it. The archived severity and stall analyses below read that historical run.

After building the new DLL, `python test/compare_endpoint_shields.py` replays 128 randomly selected pairs from each of eight shards and a separate sample of 16 pairs per shard where at least one archived TTC method recorded a new contact from a separated start. The script checks the reference methods against their archived outcomes and writes per-pair results and a summary under `Result/full_path_ttc_swept_15mps/paired_check/`. After combining all shards, `python test/compare_endpoint_shields.py --full` checks the paired outcomes and writes `paired_full.json` in the new result directory.

### Contact severity

The analysis uses the first contact for each method and vehicle pair. At the last separated sample, it finds the separating axis with the largest projected gap and projects the relative motion of the vehicle centers onto that axis over the interval to contact. A closing speed below 5 m/s counts as lower severity, and a speed of at least 5 m/s counts as higher severity. This threshold defines an experimental split by pre-contact motion. Contacts already present at the start are reported separately.

After generating the full-path episode file, run:

```powershell
New-Item -ItemType Directory -Force Result/contact_severity | Out-Null
g++ -std=c++17 -O3 -shared -static-libgcc -static-libstdc++ test/common_window_ttc_kernel.cpp -o Result/contact_severity/contact_severity.dll
python test/run_full_path_contact_severity.py
```

The analysis writes counts and rates to `Result/contact_severity/summary.json` and first-contact measurements to `Result/contact_severity/episodes.csv`. To score the swept controller, build the same DLL under `Result/full_path_ttc_swept_15mps/contact_severity/` and pass `--swept` to the severity runner.

To inspect the screened TTC stalls, build the diagnostic library and run the replay:

```powershell
$out = 'Result/full_path_ttc_15mps/stall_diagnostics'
New-Item -ItemType Directory -Force $out | Out-Null
g++ -std=c++17 -O3 -shared -static-libgcc -static-libstdc++ test/diagnose_full_path_ttc_stalls.cpp -o "$out/stall_diagnostics.dll"
python test/diagnose_full_path_ttc_stalls.py
```

The diagnostic records every control update for the 344 incomplete TTC method–pair combinations, verifies the records against the endpoint experiment, and tests alternate offers at each stopped state.
