"""Summarize paired same-distance outcomes from the multicar experiment."""
import json
import numpy as np
import pandas as pd

from extract_multicar_network import OUT
from run_multicar_network import ARMS


LABEL={"human":"人类回放","free":"独立加速","joint_fast":"联合通行时间优先","fixed_discount":"固定折扣博弈",
       "ttc":"TTC 折扣博弈","idm":"IDM＋联合安全筛选"}
ORDER=["human","free","joint_fast","fixed_discount","ttc","idm"]
KINDS={"merge":"合流场地","roundabout":"环岛","intersection":"INTERACTION 交叉口",
       "signalized_intersection":"SinD 信号路口","freeway":"US-101 高速路段"}


def paired(data):
    arms=data.pivot(index=["site","recording","event"],columns="arm",values=["status","near_miss","observed_contact","finish_s"])
    rng=np.random.default_rng(20261202)
    comparisons=[]
    for other in ORDER:
        if other=="ttc":
            continue
        ok=arms.status.ttc.eq("complete") & arms.status[other].eq("complete")
        for metric in ("near_miss","observed_contact","finish_s"):
            a=arms.loc[ok,(metric,"ttc")].astype(float)
            b=arms.loc[ok,(metric,other)].astype(float)
            delta=a-b
            clusters=delta.groupby(level=[0,1]).agg(["sum","count"]).to_numpy()
            ix=rng.integers(len(clusters),size=(5000,len(clusters)))
            draws=clusters[:,0][ix].sum(axis=1)/clusters[:,1][ix].sum(axis=1)
            comparisons.append(dict(other=other,metric=metric,paired=len(delta),recordings=len(clusters),
                                    ttc_mean=a.mean(),other_mean=b.mean(),ttc_minus_other=delta.mean(),
                                    ttc_only=(a.gt(0)&b.eq(0)).sum() if metric!="finish_s" else np.nan,
                                    other_only=(b.gt(0)&a.eq(0)).sum() if metric!="finish_s" else np.nan,
                                    lower95=np.quantile(draws,.025),upper95=np.quantile(draws,.975)))
    return pd.DataFrame(comparisons)


def figure(shared):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.3,4.3),layout="constrained")
    for arm,name,color,marker in (("human","Human replay","#333333","o"),("ttc","TTC bargaining","#a84912","s"),
                                  ("idm","Shielded IDM","#236b86","^")):
        g=shared[shared.arm.eq(arm)].groupby("vehicles").near_miss.mean()
        ax.plot(g.index,100*g.values,marker=marker,label=name,color=color,lw=2,markersize=4)
    ax.set(xticks=sorted(shared.vehicles.unique()),xlabel="Vehicles in the group",
           ylabel="Near-miss events (%)",ylim=(0,None))
    ax.grid(axis="y",alpha=.22);ax.spines[["right","top"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT/"near_miss_by_group_size.png",dpi=180)
    plt.close(fig)


def main():
    data=pd.read_csv(OUT/"episodes.csv")
    sources=pd.read_csv(OUT/"sources.csv")
    samples=pd.read_csv(OUT/"samples.csv")
    track_count=len({(r.site,r.recording,track) for r in samples.itertuples() for track in r.track_ids.split()})
    bridge=pd.read_csv(OUT/"zs_bridge.csv")
    b=bridge[bridge.general_complete.eq(1)]
    ttc_all=data[data.arm.eq("ttc")]
    audit=json.loads((OUT/"audit.json").read_text(encoding="utf8"))
    estimates=paired(data)
    estimates.to_csv(OUT/"paired.csv",index=False)
    complete=data.status.eq("complete").groupby(data.event).all()
    common=data[data.event.isin(complete[complete].index)]
    n=len(samples); m=common.event.nunique()
    by_arm=common.groupby("arm")
    contrast=estimates[(estimates.other=="human")&(estimates.metric=="near_miss")].iloc[0]
    fixed=estimates[(estimates.other=="fixed_discount")&(estimates.metric=="near_miss")].iloc[0]
    by_kind=common.groupby(["kind","arm"])
    sites=common.groupby(["site","arm"]).near_miss.mean().unstack()
    def rate(series):
        return f"{series.mean():.2%}（{int(series.sum())}）"
    lines=[
        "# 3 至 16 车固定路径纵向通行实验","",
        f"从 {len(sources)} 份原始录像轨迹、{samples.site.nunique()} 个场地标识中提取 {n:,} 个多车片段，"
        f"涉及 {track_count:,} 条按场地、录像和车辆 ID 去重的车辆轨迹。"
        f"六种方法共运行 {len(data):,} 个事件－方法组合，{m:,} 个事件由全部方法走完。"
        "按事件逐车固定起点、终点、路径弧长、初速度与车身尺寸。各方法保留各自的通行时序。","",
        "## 同路段配对结果","",
        "表中近失、几何碰撞和用时均基于六种方法全部完成的同一批事件。括号为事件数。最后两列使用全部启动事件，包含停滞、初态接触与中止。","",
        "| 方法 | 0.5 m 近失率 | 几何碰撞率 | 平均最后到达（秒） | 完成／启动 | 全部启动中观测到接触 |",
        "|---|---:|---:|---:|---:|---:|"]
    for arm in ORDER:
        g=by_arm.get_group(arm); all_g=data[data.arm.eq(arm)]
        lines.append(f"| {LABEL[arm]} | {rate(g.near_miss)} | {rate(g.observed_contact)} | {g.finish_s.mean():.3f} | "
                     f"{all_g.status.eq('complete').sum()}/{n} | {all_g.observed_contact.sum()} |")
    lines+=["",f"TTC 共启动 {n:,} 次，{ttc_all.status.eq('timeout').sum()} 次到达 60 s 上限，"
            f"{ttc_all.status.eq('no_joint_action').sum()} 次未找到可执行的联合动作。"
            f"其中 {int((ttc_all.observed_contact.eq(1)&ttc_all.elapsed_s.eq(0)).sum())} 次在起始帧车身已几何接触。"
            f"联合控制器的正常预测净距余量为 0.2 m，因此允许一部分可行方案进入 0.5 m 近失区间。",
            "",f"单独配对人类与 TTC，两者共同完成 {int(contrast.paired):,} 个事件。TTC 减人类的近失率差为 "
            f"{100*contrast.ttc_minus_other:+.2f} 个百分点，按源录像整组重采样 5,000 次的 95% 区间为 "
            f"[{100*contrast.lower95:+.2f}, {100*contrast.upper95:+.2f}] 个百分点。"
            f"按场地标识等权计算，六法共同完成集内的近失率为人类 {sites.human.mean():.2%}、TTC {sites.ttc.mean():.2%}。",
            "",f"固定折扣与 TTC 共享候选动作、博弈分歧方案和安全层。在两法共同完成集内，只有 TTC 触发近失的有 "
            f"{int(fixed.ttc_only)} 个，只有固定折扣触发的有 {int(fixed.other_only)} 个。两者的近失率差为 "
            f"{fixed.ttc_minus_other*100:+.2f} 个百分点。[逐方法配对估计](paired.csv)","",
            "### 回到原来的 ZS 三车合流任务","",
            f"将新版多车 TTC 控制器用于原有 {len(bridge)} 个定向汇入事件，从原起点到地图合流断面，"
            f"新版完成 {len(b)} 个事件。在同一批事件上，人类近失率为 {b.human_previous_near.mean():.2%}"
            f"（{b.human_previous_near.sum():.0f}），旧版 TTC 为 {b.ttc_previous_near.mean():.2%}"
            f"（{b.ttc_previous_near.sum():.0f}），新版 TTC 为 {b.general_near.mean():.2%}（{b.general_near.sum():.0f}）。"
            f"几何碰撞数分别为 {b.human_previous_collision.sum():.0f}、{b.ttc_previous_collision.sum():.0f}、"
            f"{b.general_observed_collision.sum():.0f}。原任务中的排序在更换控制器后仍成立。扩展样本同时改变了取样规则、"
            "空间终点、道路环境和车组规模，这些因素的单独作用仍需分开估计。[原事件配对复测](zs_bridge.csv)","",
            "## 道路类型与车组规模","","| 道路环境 | 提取数 | 六法均完成 | 人类近失率 | TTC 近失率 | 人类／TTC 几何碰撞数 |",
            "|---|---:|---:|---:|---:|---:|"]
    for kind,label in KINDS.items():
        h=by_kind.get_group((kind,"human"));t=by_kind.get_group((kind,"ttc"))
        lines.append(f"| {label} | {samples.kind.eq(kind).sum()} | {len(h)} | {rate(h.near_miss)} | "
                     f"{rate(t.near_miss)} | {h.observed_contact.sum()}／{t.observed_contact.sum()} |")
    lines+=["","| 车辆数 | 提取数 | 配对数 | 人类近失率 | TTC 近失率 | 人类／TTC 几何碰撞数 |",
            "|---:|---:|---:|---:|---:|---:|"]
    for size,g in common.groupby("vehicles"):
        h=g[g.arm.eq("human")];t=g[g.arm.eq("ttc")]
        lines.append(f"| {size} | {samples.vehicles.eq(size).sum()} | {len(h)} | {rate(h.near_miss)} | "
                     f"{rate(t.near_miss)} | {h.observed_contact.sum()}／{t.observed_contact.sum()} |")
    lines+=["","![同路段近失率按车组规模分层](near_miss_by_group_size.png)","",
            "汇总表另含逐场地和相对行驶方向分层。同向、交角、对向取接近车对在最近采样时的航向差，与 30°、150° 两个边界比较。"
            "同一组含多种关系时记为混合。车组越大需检查的车对越多，车辆数分层同时受道路和车流组成影响。[分层汇总](summary.csv)","",
            "## 取样与计分","",
            "- 仅取源数据标为小汽车的车辆。每隔 100 帧取连续 61 帧，保留原始时间戳，约 6 秒。每车片段至少行驶 3 m，"
            "车身尺寸与状态必须有效，时间间隔为 85–115 ms，相邻帧位移不超过 4 m。SinD 使用实测时钟。NGSIM 将英尺换算为米，"
            "按前端中心和车长还原车身中心，用前后帧的位移估计朝向，在停车段延续可用朝向。",
            "- 每 10 帧检查一次同步车身中心间距，曾相距不超过 15 m 的车对连边。在图的连通分量内按可复现顺序取相连的 3–16 辆车。"
            "车组从同一时间窗内依次移出，因此同一车辆在同一窗只属于一个样本。保留所有按此规则形成的组。"
            "15 m 用于确定邻车，0.5 m 用于独立评估近失。参与车辆可能在后续互不重叠的窗口再次出现。",
            "- 每辆车的路段取自其观测片段，终点是该车最后记录的位置；不同方法对应该车的路程完全相同。"
            "各组路段属于真实道路的局部片段，覆盖范围随初态和原录像变化。六秒用于选取源路径，控制器用自己的时间走到相同终点。",
            "- 按 0.02 s 和各车到达路段终点的时刻计算同步旋转矩形净距。仅当两车中心同时在各自路段内时计分。"
            "发生接触或重叠计碰撞（容差 10⁻⁸ m），全过程无接触且至少一次净距不超过 0.5 m 计近失。事件内多对车、多帧触发均只计一次。"
            "中止或超时时保留已观测净距和接触，完整路段的近失标签留空。","",
            "## 控制器与适用范围","",
            "- 独立加速基线让各车沿自身路径加速至共同的 15 m/s 目标上限，超速初态按最大减速度减速。联合控制每 0.4 s 更新一次，"
            "以 0.1 s 积分，沿用 ZS 三车实验的 8 s 预测、加速度范围 [−4, 2] m/s²、0.2 m 安全余量、区间扫掠检查和短时恢复机制。"
            "所有仍在路段内、车身可能接近的车对都接受联合约束。长方形外接圆可证明全路径分离的车对跳过约束计算。",
            "- 多车候选使用原动作库中六种保持、加速和制动后恢复的纵向方案。按车辆 ID 逐车联合检查，保留宽度为 48 的候选，"
            "分别按通行时间及保守行驶距离形成两组方案。车数增长时，这是有限候选近似。两种折扣法在相同联合可行集上按各车对的收益分配协调，"
            "无专属匝道身份时以短期行驶距离最小的可行联合方案作为分歧方案。预计 5 s 内接触时，固定折扣取 0.8，"
            "TTC 折扣取 clip(1−exp(−0.3 TTC), 0.05, 0.99)。联合时间优先使用同一安全检查优先缩短最后到达时间。",
            "- IDM 通过几何位置选择同向前车并投影至联合可行候选。参数为期望速度 15 m/s、时距 1.2 s、最小间距 2 m、"
            "自由加速度 1.5 m/s²、舒适减速度 2 m/s²，作为跨场地固定参数基线。若下一控制周期也找不到可行组则中止，最长模拟 60 s。",
            "- 本实验衡量所选小汽车之间的几何安全，仿真只控制组内车辆。人类录像同时受到周围车流、信号灯、路权和其他参与者影响，"
            "控制器未接入信号相位、行人及组外车辆。高速场景亦沿用 15 m/s 上限。由此得到的通行时间只用于该几何仿真。"
            "ZS 旧实验专门抽取匝道被两辆主路车夹住且实际过线的合流事件；这里的样本按共同可见与邻车连通抽取，两组发生率适用于各自的抽样条件。","",
            "## 数据与复核","",
            "| 数据源 | 输入录像轨迹文件 | 小汽车观测行数 | 入组片段 |","|---|---:|---:|---:|"]
    for name,g in sources.groupby("dataset"):
        lines.append(f"| {name} | {len(g)} | {g.car_rows.sum():,} | {samples.dataset.eq(name).sum():,} |")
    lines+=["","INTERACTION 使用本地官方格式的 11 个场景目录。SinD 使用长春、重庆、天津和此次下载的西安轨迹。"
            "NGSIM 使用此次从美国交通部接口提取的 US-101 连续 120 s。"
            "[INTERACTION 官方数据说明](https://huggingface.co/datasets/INTERACTION-dataset/INTERACTION-dataset/blob/main/README.md) · "
            "[SinD 官方仓库](https://github.com/SOTIF-AVLab/SinD) · "
            "[美国交通部 NGSIM](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj)","",
            "西安文件对应 SinD 的 `Data/Xi'an/Xi'an_412_m1/Veh_smoothed_tracks.csv`，已核对 Git LFS 的 SHA-256。"
            "US-101 的数据集 ID 为 `8ect-6jqj`，筛选 `location='us-101'`、`v_class=2`、"
            "`1118847159700 ≤ global_time ≤ 1118847279600`，按时间和车辆 ID 排序。官方接口计数 140,946 行，与本地一致，共 1,200 帧。"
            "输入文件路径和 SHA-256 均在数据源清单内。[数据源清单](sources.csv)","",
            f"全部 {audit['all_episode_labels']:,} 行已核对分母、完成状态与近失标签。另抽取 {audit['audited_events']} 个事件，"
            f"覆盖各类道路、车数及失败案例，独立用分离轴和顶点到矩形的距离复算 {audit['independently_checked_geometries']} 个结果，"
            f"最大净距差为 {audit['max_gap_error_m']:.2g} m。[复核结果](audit.json)","",
            "[车组与车辆 ID](samples.csv) · [逐事件结果](episodes.csv) · [原时间轨迹样本](samples.pkl) · [各控制器纵向轨迹](traces.npz)","",
            "从 TCC-Transport 根目录运行。所需环境包括 NumPy、pandas、Shapely 2、Matplotlib 和 MinGW g++。","",
            "```powershell","python -B test/extract_multicar_network.py","python -B test/run_multicar_network.py",
            "python -B test/audit_multicar_network.py","python -B test/bridge_multicar_zs.py",
            "python -B test/report_multicar_network.py","```",""]
    figure(common)
    (OUT/"实验报告.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    main()
