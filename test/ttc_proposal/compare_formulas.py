"""Replay the same sampled pairs as the alpha sweep. Experimental variants only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import ctypes
import json
import subprocess
import sys

import numpy as np
import pandas as pd

source_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(source_dir.parent))
import run_full_path_ttc as replay

folder = replay.DEST / "formula_comparison"

modes = ["fixed", "legacy", "mapped", "timed", "mapped_timed", "flat"]
metrics = ["contact", "near", "stalled", "joint_s", "a_s", "b_s", "gap_m", "replans", "fallback", "refinements"]
differences = ["vs_" + m + "_m" for m in modes]


def build():
    folder.mkdir(parents=True, exist_ok=True)
    code = (source_dir.parent / "common_window_ttc_kernel.cpp").read_text(encoding="utf-8-sig")

    def replace(old, new):
        nonlocal code
        assert code.count(old) == 1, old
        code = code.replace(old, new)

    replace("Metrics simulate(", '#include "risk_formula.h"\nMetrics simulate(')
    replace("bool fail_on_contact=false,bool unfiltered=false,bool execution_shield=false) {",
            "bool fail_on_contact=false,bool unfiltered=false,bool execution_shield=false, "
            "Formula mode=Formula::Legacy,std::vector<double>* executed=nullptr) {")
    replace("use_ttc?1-std::exp(-.3*ttc(paths,state,sizes)):.8", "bargaining_discount(mode,use_ttc,paths,state,sizes)")
    replace("        const bool shield_active=execution_shield&&!alone;", """
        const bool shield_active=execution_shield&&!alone;
        if (shield_active && have && (mode==Formula::Timed || mode==Formula::MappedTimed || mode==Formula::Flat))
            consider_buffer(chosen,paths,sizes,state,continuous,checks,mode==Formula::Flat);""")
    replace("    result.replans=work.replans;result.fallback=work.fallback;result.refinements=work.refinements;",
            "    if (executed) *executed=std::move(progress);\n"
            "    result.replans=work.replans;result.fallback=work.fallback;result.refinements=work.refinements;")
    code += r"""
extern "C" __declspec(dllexport) void compare_formulas(const double *pa,int na,const double *pb,int nb,
    const double *entry,const double *leave,const double *dims,const double *initial,int arm,double *out) {
    Path paths[2]{{pa,na,entry[0],leave[0]},{pb,nb,entry[1],leave[1]}};
    Size sizes[2]{{dims[0]/2,dims[1]/2},{dims[2]/2,dims[3]/2}};
    const double goals[2]{paths[0].end(),paths[1].end()};
    constexpr int count=int(Formula::Count);
    std::array<std::vector<double>,count> tracks;
    for (int i=0;i<count;++i) {
        const auto m=simulate(paths,sizes,initial,0,arm,goals,true,nullptr,false,false,true,Formula(i),&tracks[i]);
        const double v[]{double(m.ever),double(m.near),double(m.stalled),m.finish,m.finish_a,m.finish_b,m.minimum,
                         double(m.replans),double(m.fallback),double(m.refinements)};
        auto slot=out+i*(10+count);
        std::copy(std::begin(v),std::end(v),slot);
        // Clamp progress to the recorded route endpoint. Pad terminal states on the common 0.1 s clock.
        for (int j=0;j<=i;++j) {
            double distance=0.;
            for (std::size_t k=0;k<std::max(tracks[i].size(),tracks[j].size());++k) {
                int car=k%2;
                auto pos=[&](const std::vector<double>& p) {
                    return std::min(goals[car],p[std::min(k,p.size()-2+car)]);
                };
                distance=std::max(distance,std::abs(pos(tracks[i])-pos(tracks[j])));
            }
            slot[10+j]=distance;
            out[j*(10+count)+10+i]=distance;
        }
    }
}
"""
    source = folder / "formula_kernel.cpp"
    source.write_text(code, encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-static", "-I", str(source_dir), str(source),
                    "-o", str(folder / "formula_kernel.dll")], check=True)


def run(shard):
    old = pd.read_csv(folder.parent / "alpha_sensitivity" / f"shard_{shard:02}.csv", float_precision="round_trip")
    old = old[old.alpha == .3].set_index(["scene_id", "space"])
    ids = set(old.index.get_level_values(0))
    assert len(ids) == 512
    lib = ctypes.CDLL(str(folder / "formula_kernel.dll"))
    f = lib.compare_formulas
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    f.argtypes = [arr, ctypes.c_int, arr, ctypes.c_int, arr, arr, arr, arr, ctypes.c_int, arr]
    f.restype = None
    windows = replay.read_arrays(replay.SOURCE, f"windows_{shard:02}.npz")
    with (replay.SOURCE / f"index_{shard:02}.csv").open(encoding="utf-8") as stream:
        scenes = [r for r in csv.DictReader(stream) if r["scene_id"] in ids]
    assert len(scenes) == 512
    history = ["any_contact","near_miss","stalled","joint_finish_s","finish_a_s","finish_b_s",
               "min_clearance_m","decision_count","fallback_count","continuous_trials"]
    records = []
    for row in scenes:
        (a, b), en, le, size, initial, *_ = replay.inputs(row, windows, False)
        for arm, space in enumerate(["continuous", "discrete"]):
            out = np.full((len(modes),len(metrics)+len(modes)),np.nan)
            f(a,len(a),b,len(b),en,le,size,initial,arm,out)
            ref = old.loc[(row["scene_id"],space), :]
            for i, prefix in enumerate(["fixed_", ""]):
                np.testing.assert_allclose(out[i,:len(metrics)],ref[[prefix+k for k in history]].to_numpy(float),
                                           rtol=1e-10,atol=1e-8)
            distances=out[:,len(metrics):]
            np.testing.assert_array_equal(distances,distances.T)
            assert np.isfinite(distances).all() and np.all(distances>=0) and np.all(distances.diagonal()==0)
            for mode, values in zip(modes,out):
                records.append(dict(scene_id=row["scene_id"], dataset=row["dataset"],source_file=row["source_file"],
                                    space=space, mode=mode, **dict(zip(metrics+differences,values))))
    pd.DataFrame(records).to_csv(folder / f"pairs_{shard:02}.csv",index=False)
    return shard


def summarize():
    data = pd.concat(pd.read_csv(folder / f"pairs_{i:02}.csv", float_precision="round_trip") for i in range(8))
    assert len(data) == 4096 * 2 * len(modes)
    overview=[]
    for space, group in data.groupby("space"):
        arms={k:v.set_index("scene_id").sort_index() for k,v in group.groupby("mode")}
        for name,x in arms.items():
            for ref_name,ref in arms.items():
                assert x.index.equals(ref.index)
                success=(x.contact==0)&np.isfinite(x.joint_s)
                ref_success=(ref.contact==0)&np.isfinite(ref.joint_s)
                common=success&ref_success
                diff=x.loc[common,"joint_s"]-ref.loc[common,"joint_s"]
                clusters=diff.groupby([x.loc[common,"dataset"],x.loc[common,"source_file"]]).agg(["sum","count"])
                rng=np.random.default_rng(20261202)
                idx=rng.integers(len(clusters),size=(5000,len(clusters)))
                boot=clusters["sum"].to_numpy()[idx].sum(axis=1)/clusters["count"].to_numpy()[idx].sum(axis=1)
                dist=x["vs_"+ref_name+"_m"]
                overview.append(dict(space=space,mode=name,reference=ref_name,pairs=len(x),
                                     changed=int((dist>1e-6).sum()),changed_half_m=int((dist>=.5).sum()),
                                     contact=int(x.contact.sum()),near=int(x.near.sum()),safe_completed=int(success.sum()),
                                     contact_gained=int(((x.contact==1)&(ref.contact==0)).sum()),
                                     contact_avoided=int(((x.contact==0)&(ref.contact==1)).sum()),
                                     near_added=int(((x.near==1)&(ref.near==0)).sum()),
                                     near_avoided=int(((x.near==0)&(ref.near==1)).sum()),
                                     below_2m=int((x.gap_m<2).sum()),
                                     below_2m_added=int(((x.gap_m<2)&(ref.gap_m>=2)).sum()),
                                     below_2m_avoided=int(((x.gap_m>=2)&(ref.gap_m<2)).sum()),
                                     clearance_gain_half_m=int((x.gap_m-ref.gap_m>=.5).sum()),
                                     clearance_loss_half_m=int((ref.gap_m-x.gap_m>=.5).sum()),
                                     safe_gained=int((success&~ref_success).sum()),safe_lost=int((~success&ref_success).sum()),
                                     common_safe=int(common.sum()),mean_joint_delta_ms=1000.*diff.mean(),
                                     ci95_ms=(1000*np.quantile(boot,[.025,.975])).tolist()))
    (folder/"summary.json").write_text(json.dumps(dict(design="4096 identical alpha-sweep pairs, six deterministic closed-loop policies per space. Position difference measured after shielding on each 0.1s tick, on either recorded path. Common-safe joint finish uses paired recording-cluster bootstrap, 5000 draws.",comparisons=overview),indent=2)+"\n",encoding="utf-8")
    keep=pd.DataFrame(overview)
    print(keep[keep.reference=="fixed"][["space","mode","changed","changed_half_m","safe_completed","contact","near","mean_joint_delta_ms"]].to_string(index=False),flush=True)


if __name__ == "__main__":
    build()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for shard in pool.map(run, range(8)):
            print(f"Finished shard {shard}",flush=True)
    summarize()
