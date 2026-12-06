"""Probe the one-step effect of changing the discount on a fixed reference rollout."""
import csv
import ctypes
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pandas as pd

source_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(source_dir.parent))
import run_full_path_ttc as replay

folder = replay.DEST / "discount_probe"


def probe_source():
    code = (source_dir.parent / "common_window_ttc_kernel.cpp").read_text(encoding="utf-8-sig")

    def replace(old, new):
        assert code.count(old) == 1, old
        return code.replace(old, new, 1)

    anchor = '// Fixed-path pair simulation with shared-window and independent-endpoint scoring.\n'
    code = replace(anchor, """#include <cstdlib>
""" + anchor)

    before = '\n'
    after = 'Metrics simulate(const Path*paths,const Size*sizes,const double*initial,double horizon,int arm,const double* goals,\n'
    code = replace(before + after, before + """
struct DiscountProbe { int joint=0, negotiated=0, offer=0, prefix=0, applied=0, canceled=0; };
thread_local DiscountProbe probe;
bool different_motion(const JointState& a,const JointState& b) {
    for (int j=0;j<2;++j)
        if(std::abs(a[j].p-b[j].p)>1e-8 || std::abs(a[j].v-b[j].v)>1e-8) return true;
    return false;
}
""" + after)

    before = '        const bool alone=endpoint_exit&&(done_a||done_b);\n'
    after = '        if (alone&&mpc) {int j=done_a?1:0;chosen[j]=solo_mpc(paths[j],state[j]);}\n'
    code = replace(before + after, before + """
        if (!alone) ++probe.joint;
        bool probed=false, different_prefix=false;
        JointPlan alternate_plan;
""" + after)

    before = '                    else {Pair p=discrete_selection(banks,valid,delta,first,mpc);chosen={banks[0][p[0]],banks[1][p[1]]};}\n'
    after = '                    have=true;\n'
    code = replace(before + after, before + """
                    ++probe.negotiated;
                    probed=true;
                    const double alt_delta=1.-std::exp(-.3*ttc(paths,state,sizes));
                    std::array<Profile,2> alt;
                    Metrics ignored;
                    if(continuous) alt=continuous_selection(banks,valid,paths,state,sizes,checks,alt_delta,first,ignored,endpoint_exit);
                    else {
                        Pair p=discrete_selection(banks,valid,alt_delta,first,false);
                        alt={banks[0][p[0]],banks[1][p[1]]};
                    }
                    bool different_offer=false;
                    for(int j=0;j<2;++j) {
                        const auto a=alt[j].offer,b=chosen[j].offer;
                        different_offer |= std::abs(a.target-b.target)>1e-8 || std::abs(a.wait-b.wait)>1e-8 || std::abs(a.ramp-b.ramp)>1e-8;
                    }
                    probe.offer+=different_offer;
                    for(int k=1;k<=execute;++k) {
                        JointState a{alt[0].trajectory[k],alt[1].trajectory[k]}, b{chosen[0].trajectory[k],chosen[1].trajectory[k]};
                        different_prefix |= different_motion(a,b);
                        if(departed(paths,a)||departed(paths,b)) break;
                    }
                    probe.prefix+=different_prefix;
                    alternate_plan=reserve;
                    double alt_margin=reserve_margin;
                    choose_execution_plan(alternate_plan,alt_margin,paths,sizes,{state[0],state[1]},alt,true);
                    if(alternate_plan.size()<=1) alternate_plan=emergency_segment(paths,sizes,{state[0],state[1]});
""" + after)

    before = '        if(shield_active&&!use_reserve) emergency=emergency_segment(paths,sizes,{state[0],state[1]});\n'
    after = '        work.fallback+=!nominal;\n'
    code = replace(before + after, before + """
        if(probed) {
            const auto& reference=use_reserve?reserve:emergency;
            if(reference.size()<=1) std::abort();
            bool changed=false;
            for(int k=1;k<=execute;++k) {
                const auto& a=alternate_plan[std::min<std::size_t>(k,alternate_plan.size()-1)];
                const auto& b=reference[std::min<std::size_t>(k,reference.size()-1)];
                changed |= different_motion(a,b);
                if(departed(paths,a)||departed(paths,b)) break;
            }
            probe.applied+=changed;
            probe.canceled+=different_prefix&&!changed;
        }
""" + after)

    anchor = '    out[13]=m.exposure;out[14]=m.elapsed;out[15]=m.stalled;\n}\n'
    code = replace(anchor, anchor + r'''
extern "C" __declspec(dllexport) void audit_discount(const double *pa,int na,const double *pb,int nb,
    const double *entry,const double *leave,const double *dims,const double *initial,int arm,double *out){
    Path paths[2]{{pa,na,entry[0],leave[0]},{pb,nb,entry[1],leave[1]}};
    Size sizes[2]{{dims[0]/2,dims[1]/2},{dims[2]/2,dims[3]/2}};
    const double goals[2]{paths[0].end(),paths[1].end()};
    probe={};
    auto m=simulate(paths,sizes,initial,0,arm,goals,true,nullptr,false,false,true);
    const double vals[]={double(probe.joint),double(probe.negotiated),double(probe.offer),double(probe.prefix),
       double(probe.applied),double(probe.canceled),double(m.ever),double(m.near),double(m.stalled),m.finish,
       double(m.replans),double(m.fallback),double(m.refinements),m.minimum,m.finish_a,m.finish_b};
    std::copy(std::begin(vals),std::end(vals),out);
}
''')

    return code


def main():
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "probe.cpp"
    source.write_text(probe_source(), encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-static", str(source),
                    "-o", str(folder / "probe.dll")], check=True)
    lib=ctypes.CDLL(str(folder/'probe.dll'))
    audit=lib.audit_discount
    array=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    audit.argtypes=[array,ctypes.c_int,array,ctypes.c_int,array,array,array,array,ctypes.c_int,array]
    audit.restype=None
    baseline_fields=['any_contact','near_miss','stalled','joint_finish_s','decision_count','fallback_count','continuous_trials','min_clearance_m','finish_a_s','finish_b_s']
    base=pd.read_csv(replay.DEST / 'episodes.csv',usecols=['scene_id','arm',*baseline_fields],float_precision='round_trip')
    base=base[base.arm.isin(['continuous_fixed_discount','discrete_fixed_discount'])].set_index(['scene_id','arm'])[baseline_fields].fillna(np.inf)
    fields=['joint_ticks','discount_evaluated','different_offer','different_proposed_prefix','different_execution','different_proposed_prefix_same_execution']
    records=[]
    for shard in range(8):
        with (replay.SOURCE/f'index_{shard:02}.csv').open(encoding='utf-8') as f:
            scenes=sorted(csv.DictReader(f),key=lambda r:r['scene_id'])
        sample=random.Random(20261202+shard).sample(scenes,128)
        arr=replay.read_arrays(replay.SOURCE, f'windows_{shard:02}.npz')
        for row in sample:
            (a,b),entry,leave,sizes,initial,*_=replay.inputs(row,arr,False)
            for idx, arm in [(2,'continuous_fixed_discount'),(3,'discrete_fixed_discount')]:
                out=np.empty(16)
                audit(a,len(a),b,len(b),entry,leave,sizes,initial,idx,out)
                ref=base.loc[(row['scene_id'],arm),:].to_numpy()
                np.testing.assert_allclose(out[6:],ref,rtol=1e-10,atol=1e-8)
                records.append(dict(scene_id=row['scene_id'],arm=arm,**dict(zip(fields,map(int,out[:6])))))
    data=pd.DataFrame(records)
    data.to_csv(folder/'paired_ticks.csv',index=False)
    result={'design':'One-step counterfactual on unchanged fixed-0.8 reference rollouts. Compare the same planning state, candidate set and copy of same previously retained reserve. Only swap the discount. All 2048 reference runs checked against archived episodes. Motion tolerance 1e-8 m or m/s. 128 pairs sampled per shard with RNG seed 20261202 + shard.','by_reference_arm':{}}
    for arm, g in data.groupby('arm'):
        result['by_reference_arm'][arm]={'pairs':len(g),**{k:int(g[k].sum()) for k in fields},'pairs_with_different_execution':int((g.different_execution>0).sum())}
    print(json.dumps(result,indent=2))
    (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == "__main__":
    main()
