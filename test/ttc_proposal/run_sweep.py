"""Paired TTC-alpha sensitivity on 512 reproducibly sampled pairs per shard."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import ctypes
import json
import random
import subprocess
import sys

import numpy as np
import pandas as pd

source_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(source_dir.parent))
import run_full_path_ttc as replay
from replay_probe import probe_source

folder = replay.DEST / "alpha_sensitivity"

alphas = (.003, .03, .3, 1., 3., 30.)
fields = ["any_contact", "near_miss", "stalled", "joint_finish_s", "decision_count",
          "fallback_count", "continuous_trials", "min_clearance_m", "finish_a_s", "finish_b_s"]
counts = ["joint_ticks", "negotiated", "offer_changed", "prefix_changed", "execution_changed",
          "prefix_change_canceled", "finite_positive_ttc", "zero_ttc", "changed_at_finite_positive_ttc"]
arm_names = ["continuous_ttc", "discrete_ttc", "continuous_fixed_discount", "discrete_fixed_discount"]


def build():
    folder.mkdir(parents=True, exist_ok=True)
    code = probe_source()

    def replace(old, new, times=1):
        nonlocal code
        assert code.count(old) == times, old
        code = code.replace(old, new)

    replace("thread_local DiscountProbe probe;", """thread_local DiscountProbe probe;
thread_local double sweep_alpha = .3;
thread_local int finite_positive = 0, zero_ttc = 0, changed_at_finite_positive = 0;""")
    replace("bool probed=false, different_prefix=false;", "bool probed=false, different_prefix=false, sensitive=false;")
    replace("const double delta=use_ttc?1-std::exp(-.3*ttc(paths,state,sizes)):.8;",
            """const double collision_time=ttc(paths,state,sizes);
                    sensitive=std::isfinite(collision_time)&&collision_time>0;
                    const double adaptive=1.-std::exp(-sweep_alpha*collision_time);
                    const double delta=use_ttc?adaptive:.8;""")
    replace("++probe.negotiated;", """have=true;
                    if(!use_ttc) {
                    ++probe.negotiated;
                    finite_positive+=sensitive;
                    zero_ttc+=collision_time==0;""")
    replace("const double alt_delta=1.-std::exp(-.3*ttc(paths,state,sizes));", "const double alt_delta=adaptive;")
    replace("                    have=true;\n                }\n            }\n        }\n        const bool shield_active",
            "                    }\n                }\n            }\n        }\n        const bool shield_active")
    replace("probe.applied+=changed;", "probe.applied+=changed;\n            changed_at_finite_positive+=changed&&sensitive;")
    replace("double *initial,int arm,double *out){", "double *initial,int arm,double alpha,double *out){")
    replace("    probe={};", "    probe={}; sweep_alpha=alpha; finite_positive=zero_ttc=changed_at_finite_positive=0;")
    replace("double(probe.applied),double(probe.canceled),double(m.ever)",
            "double(probe.applied),double(probe.canceled),double(finite_positive),double(zero_ttc),double(changed_at_finite_positive),double(m.ever)")
    source = folder / "alpha_probe.cpp"
    source.write_text(code, encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-static", str(source),
                    "-o", str(folder / "alpha_probe.dll")], check=True)


def run_shard(shard):
    lib = ctypes.CDLL(str(folder / "alpha_probe.dll"))
    audit = lib.audit_discount
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    audit.argtypes = [array, ctypes.c_int, array, ctypes.c_int, array, array, array, array,
                      ctypes.c_int, ctypes.c_double, array]
    audit.restype = None
    with (replay.SOURCE / f"index_{shard:02}.csv").open(encoding="utf-8") as stream:
        scenes = sorted(csv.DictReader(stream), key=lambda row: row["scene_id"])
    rows = random.Random(20261202 + shard).sample(scenes, 512)
    arrays = replay.read_arrays(replay.SOURCE, f"windows_{shard:02}.npz")
    records = []
    for row in rows:
        (a, b), entry, leave, sizes, initial, *_ = replay.inputs(row, arrays, False)

        def simulate(arm, alpha):
            out = np.empty(len(counts) + len(fields))
            audit(a, len(a), b, len(b), entry, leave, sizes, initial, arm, alpha, out)
            return out[:len(counts)].astype(int), out[len(counts):]

        for idx, space in enumerate(["continuous", "discrete"]):
            base_counts, base_metrics = simulate(idx + 2, .3)
            for alpha in alphas:
                ticks = base_counts
                if alpha != .3 and base_counts[counts.index("finite_positive_ttc")] > 0:
                    ticks, metrics = simulate(idx + 2, alpha)
                    np.testing.assert_array_equal(metrics, base_metrics)
                # Before the first negotiation, every operation is independent of alpha.
                metrics = simulate(idx, alpha)[1] if base_counts[1] else base_metrics
                records.append(dict(scene_id=row["scene_id"], dataset=row["dataset"], source_file=row["source_file"],
                                    space=space, alpha=alpha, **dict(zip(counts, ticks)), **dict(zip(fields, metrics)),
                                    **{"fixed_" + key: value for key, value in zip(fields, base_metrics)}))
    pd.DataFrame(records).to_csv(folder / f"shard_{shard:02}.csv", index=False)
    return shard


def summarize():
    data = pd.concat([pd.read_csv(folder / f"shard_{i:02}.csv", float_precision="round_trip") for i in range(8)])
    archived = pd.read_csv(folder.parent / "episodes.csv", usecols=["scene_id", "arm", *fields],
                           float_precision="round_trip")
    archived = archived[archived.scene_id.isin(data.scene_id.unique())].set_index(["scene_id", "arm"])
    for space, group in data[data.alpha == .3].groupby("space"):
        for arm, prefix in [(space + "_ttc", ""), (space + "_fixed_discount", "fixed_")]:
            expected = archived.xs(arm, level="arm").loc[group.scene_id, fields].fillna(np.inf)
            np.testing.assert_allclose(group[[prefix + x for x in fields]], expected, rtol=1e-10, atol=1e-8)
    rows = []
    for space, g in data.groupby("space"):
        default = g[g.alpha == .3].set_index("scene_id")
        for alpha, h in g.groupby("alpha"):
            x = h.set_index("scene_id")
            good = np.isfinite(x.joint_finish_s) & (x.any_contact == 0)
            fixed_good = np.isfinite(x.fixed_joint_finish_s) & (x.fixed_any_contact == 0)
            paired = x[good & fixed_good].copy()
            diff = paired.joint_finish_s - paired.fixed_joint_finish_s
            clusters = diff.groupby([paired.dataset, paired.source_file]).agg(["sum", "count"])
            rng = np.random.default_rng(20261202)
            pick = rng.integers(len(clusters), size=(5000, len(clusters)))
            boot = clusters["sum"].to_numpy()[pick].sum(axis=1) / clusters["count"].to_numpy()[pick].sum(axis=1)
            same_default_status = np.isfinite(default.loc[x.index].joint_finish_s)
            both_default = good & same_default_status & (default.loc[x.index].any_contact == 0)
            diff_default = (x.joint_finish_s[both_default] - default.loc[x.index].joint_finish_s[both_default])
            rows.append(dict(space=space, alpha=alpha, pairs=len(x), **x[counts].sum().astype(int).to_dict(),
                             changed_pairs=int((x.execution_changed>0).sum()),
                             safe_completed=int(good.sum()), fixed_safe_completed=int(fixed_good.sum()),
                             discordant_safe=int((good!=fixed_good).sum()), contacts=int(x.any_contact.sum()),
                             discordant_contacts=int((x.any_contact!=x.fixed_any_contact).sum()),
                             near_misses=int(x.near_miss.sum()), discordant_near=int((x.near_miss!=x.fixed_near_miss).sum()),
                             common_safe=len(diff), mean_delta_ms=1000*diff.mean(),
                             ci95_ms=(1000*np.quantile(boot,[.025,.975])).tolist(),
                             mean_delta_a_ms=1000*(paired.finish_a_s-paired.fixed_finish_a_s).mean(),
                             mean_delta_b_ms=1000*(paired.finish_b_s-paired.fixed_finish_b_s).mean(),
                             pairs_changed_joint_time_vs_default=int((diff_default.abs()>1e-8).sum())))
    assert len(data.scene_id.unique()) == 4096 and len(data) == 4096 * 2 * len(alphas)
    result = dict(design="512 random scenes from each of 8 shards, seeds 20261202 + shard. Same-state one-step changes along fixed delta=0.8 trajectories. Endpoints use closed-loop adaptive rollouts. Both fixed and alpha=0.3 were verified against all 16384 archived sample-arm outcomes. Time differences are adaptive minus fixed among joint contact-free completions. 95% paired bootstrap intervals resample dataset/source-file clusters (5000 draws).", rows=rows)
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows)[["space","alpha","negotiated","finite_positive_ttc","execution_changed","changed_at_finite_positive_ttc","safe_completed","contacts","near_misses","mean_delta_ms","pairs_changed_joint_time_vs_default"]].to_string(index=False))


if __name__ == "__main__":
    build()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for shard in pool.map(run_shard, range(8)):
            print(f"Finished shard {shard}", flush=True)
    summarize()
