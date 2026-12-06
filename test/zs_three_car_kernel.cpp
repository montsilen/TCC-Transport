// Three independent measured paths. Geometry is shared with the pair experiment.
#include "common_window_ttc_kernel.cpp"
#include <tuple>
namespace zs {
using Triple = std::array<int,3>;
using Times = std::array<double,3>;
constexpr int horizon=40, count=8;
constexpr double spacing=.2, clearance=.2;
constexpr int edges[3][2]={{0,1},{0,2},{1,2}};
struct Command {double first, duration, then;};
constexpr Command commands[count]={
    {0,8,0},{1,8,1},{2,8,2},{-1,2,2},{-2,3,2},{-4,1,2},{-4,4,2},{-4,8,-4}};
struct Motion {
    std::array<Pose,horizon+1> pose;
    std::array<double,horizon+1> station;
    double entry, crossing, cost, effort;
};
struct Contract {int a=-1,b=-1;};
struct Counters {int decisions=0, fallback=0, urgent=0, contracts=0;};
using Bank=std::array<std::array<Motion,count>,3>;
using Table=std::array<std::array<std::array<bool,count>,count>,3>;

State move(State x,double a,double seconds) {
    if(x.v>cap) a=std::min(a,-deceleration);
    const double bound=a>=0?cap:0.;
    const double change=std::abs(a)>1e-12?std::clamp((bound-x.v)/a,0.,seconds):seconds;
    const double v=x.v+a*change;
    return {x.p+x.v*change+.5*a*change*change+v*(seconds-change),v};
}
double free_time(double distance,double v) {
    if(distance<=0) return 0;
    if(v>cap) {
        const double t=(v-cap)/deceleration, d=(v+cap)*t/2;
        if(distance<=d) return 2*distance/(v+std::sqrt(v*v-2*deceleration*distance));
        return t+(distance-d)/cap;
    }
    const double t=(cap-v)/acceleration, d=(v+cap)*t/2;
    return distance<=d?2*distance/(v+std::sqrt(v*v+2*acceleration*distance)):t+(distance-d)/cap;
}
void mark(double &when,double level,State a,State b,double time,double step) {
    if(!std::isfinite(when) && a.p<level && b.p>=level)
        when=time+step*(level-a.p)/(b.p-a.p);
}
Motion predict(const Path& path,State x,int command,double time,double entered,double crossed) {
    const auto rule=commands[command];
    const double downstream=std::min(path.end(),path.exit+8.);
    Motion m{};
    m.entry=entered; m.crossing=crossed;
    double finish=x.p>=downstream?time:inf;
    for(int k=0;k<=horizon;k++) {
        m.station[k]=x.p;
        m.pose[k]=path.at(std::min(x.p,path.end()));
        if(k==horizon) break;
        const double a=k*spacing<rule.duration-1e-8?rule.first:rule.then;
        State y=move(x,a,spacing);
        const double t=time+k*spacing;
        mark(m.entry,path.entry,x,y,t,spacing);
        mark(m.crossing,path.exit,x,y,t,spacing);
        mark(finish,downstream,x,y,t,spacing);
        if(x.p<downstream) m.effort+=std::pow(y.v-x.v,2)/spacing;
        x=y;
    }
    const double after=time+horizon*spacing;
    if(!std::isfinite(m.crossing)) m.crossing=after+free_time(path.exit-x.p,x.v);
    if(!std::isfinite(m.entry)) m.entry=after+free_time(path.entry-x.p,x.v);
    if(!std::isfinite(finish)) finish=after+free_time(downstream-x.p,x.v);
    m.cost=std::max(0.,m.crossing-time)+.25*std::max(0.,finish-time)+.02*m.effort;
    return m;
}
bool pair_clear(const Motion&a,const Motion&b,const Path&pa,const Path&pb,const Size&sa,const Size&sb,
                bool recovery=false) {
    const int steps=recovery?2:horizon;
    const double margin=recovery?0.:clearance;
    for(int k=0;k<=steps;k++){
        if(a.station[k]>pa.end() || b.station[k]>pb.end()) break;
        if(gap_axis(a.pose[k],b.pose[k],sa,sb)<=margin) return false;
    }
    // Certify the committed prefix and check potential contact between prediction frames.
    // Clip at the interpolated first exit so a short final segment is still checked.
    const Path paths[]{pa,pb};
    const Size sizes[]{sa,sb};
    for(int k=0;k<steps;k++){
        Stations from{a.station[k],b.station[k]},to{a.station[k+1],b.station[k+1]};
        if(from[0]>pa.end() || from[1]>pb.end()) break;
        double until=1.;
        for(int j=0;j<2;j++) if(to[j]>paths[j].end())
            until=std::min(until,(paths[j].end()-from[j])/(to[j]-from[j]));
        for(int j=0;j<2;j++) to[j]=std::min(paths[j].end(),from[j]+until*(to[j]-from[j]));
        // Under |a|<=4, each .2 s station chord differs from the executed motion
        // by at most .02 m in station. Retain extra spatial margin in the check.
        if(!swept_clear(paths,sizes,from,to,margin+(k<2&&!recovery?.05:0))) return false;
    }
    return true;
}
double contact_ttc(const Path&pa,const Path&pb,const State&a,const State&b,const Size&sa,const Size&sb) {
    for(int k=0;k<=50;k++) {
        const double t=k*.1, x=a.p+t*a.v,y=b.p+t*b.v;
        if(x>pa.end()||y>pb.end()) break;
        if(gap_axis(pa.at(x),pb.at(y),sa,sb)<=0) return t;
    }
    return inf;
}
Times idm_targets(const Path* paths,const State* state,const Size* size,const int* ramp,const double* p) {
    Times target{};
    for(int i=0;i<3;i++) {
        const auto a=paths[i].at(std::min(state[i].p,paths[i].end()));
        double gap=inf, front=state[i].v;
        for(int j=0;j<3;j++) {
            if(i==j || state[j].p>paths[j].end()) continue;
            const auto b=paths[j].at(state[j].p);
            const double dx=b.x-a.x,dy=b.y-a.y,ri=paths[i].exit-state[i].p,rj=paths[j].exit-state[j].p;
            double ahead=-1;
            if(std::abs(-a.s*dx+a.c*dy)<=size[i].w+size[j].w+.25) ahead=a.c*dx+a.s*dy;
            else if(ramp[i]!=ramp[j] && std::abs(ri)<25 && std::abs(rj)<25) ahead=ri-rj;
            if(ahead<=.01) continue;
            const double g=std::max(.1,ahead-size[i].l-size[j].l);
            if(g<gap){gap=g;front=state[j].v;}
        }
        const double v=state[i].v;
        const double desired=p[2]+std::max(0.,v*p[1]+v*(v-front)/(2*std::sqrt(p[3]*p[4])));
        target[i]=std::clamp(p[3]*(1-std::pow(v/p[0],4)-std::pow(desired/gap,2)),-4.,2.);
    }
    return target;
}
struct Option {
    Triple action;
    double last,total,effort;
};
Triple choose(int arm,const Path* paths,const State* state,const Size* sizes,const int* ramp,
              const double* idm,double now,Times entered,Times crossed,Counters& stats) {
    ++stats.decisions;
    Bank bank;
    for(int i=0;i<3;i++) for(int c=0;c<count;c++)
        bank[i][c]=predict(paths[i],state[i],c,now,entered[i],crossed[i]);
    Table safe;
    for(int e=0;e<3;e++) {
        int i=edges[e][0],j=edges[e][1];
        for(int a=0;a<count;a++) for(int b=0;b<count;b++)
            safe[e][a][b]=pair_clear(bank[i][a],bank[j][b],paths[i],paths[j],sizes[i],sizes[j]);
    }
    std::vector<Option> options;
    options.reserve(count*count*count);
    double best_last=inf;
    for(int a=0;a<count;a++) for(int b=0;b<count;b++) {
        if(!safe[0][a][b]) continue;
        for(int c=0;c<count;c++) {
            if(!safe[1][a][c]||!safe[2][b][c]) continue;
            Triple act{a,b,c};
            bool fifo=true;
            if(arm==0) for(const auto& edge:edges) {
                int i=edge[0],j=edge[1];
                const auto &u=bank[i][act[i]],&v=bank[j][act[j]];
                // Once a car crosses, ordering is locked by its actual time.
                const bool first=u.entry < v.entry-1e-8 || (std::abs(u.entry-v.entry)<=1e-8 && i<j);
                if((first && u.crossing>v.crossing+1e-8)||(!first && v.crossing>u.crossing+1e-8)) fifo=false;
            }
            if(!fifo) continue;
            const auto &x=bank[0][a],&y=bank[1][b],&z=bank[2][c];
            double last=std::max({x.crossing,y.crossing,z.crossing});
            best_last=std::min(best_last,last);
            options.push_back({act,last,x.cost+y.cost+z.cost,x.effort+y.effort+z.effort});
        }
    }
    if(options.empty()) {
        ++stats.fallback;
        // With an empty nominal set, test the actual next control interval.
        // Prefer braking where the combined response leaves all three pairs clear.
        const int recovery_ids[]={7,4,3,0,1,2}; // distinct first accelerations
        for(int e=0;e<3;e++){
            int i=edges[e][0],j=edges[e][1];
            for(int a:recovery_ids) for(int b:recovery_ids)
                safe[e][a][b]=pair_clear(bank[i][a],bank[j][b],paths[i],paths[j],sizes[i],sizes[j],true);
        }
        Triple result{-1,-1,-1};double best=inf;
        for(int a:recovery_ids) for(int b:recovery_ids) for(int c:recovery_ids)
            if(safe[0][a][b] && safe[1][a][c] && safe[2][b][c]){
                double cost=commands[a].first+commands[b].first+commands[c].first;
                if(cost<best){best=cost;result={a,b,c};}
            }
        return result;
    }
    if(arm==0 || arm==1) {
        return std::min_element(options.begin(),options.end(),[](const auto&a,const auto&b){
            return std::tie(a.last,a.total,a.effort,a.action)<std::tie(b.last,b.total,b.effort,b.action);
        })->action;
    }
    if(arm==4) {
        auto wish=idm_targets(paths,state,sizes,ramp,idm);
        auto score=[&](const Option& op) {
            double error=0;
            for(int i=0;i<3;i++) if(state[i].p<paths[i].end()){
                const double applied=(move(state[i],commands[op.action[i]].first,.4).v-state[i].v)/.4;
                error+=std::pow(applied-wish[i],2);
            }
            return std::make_tuple(error,op.total,op.action);
        };
        return std::min_element(options.begin(),options.end(),[&](const auto&a,const auto&b){return score(a)<score(b);})->action;
    }
    // Select a common feasible disagreement: ramp yields, mainline holds speed.
    auto distance=[&](const Option&o){
        double d=0;
        for(int i=0;i<3;i++) if(state[i].p<paths[i].exit+8) {
            const auto& ref=bank[i][ramp[i]?7:0];
            for(int k:{2,5,10}) d+=std::abs(bank[i][o.action[i]].station[k]-ref.station[k]);
        }
        return std::make_tuple(d,o.total,o.action);
    };
    const auto base=std::min_element(options.begin(),options.end(),[&](const auto&a,const auto&b){return distance(a)<distance(b);})->action;
    Contract contract[3];
    for(int e=0;e<3;e++) {
        int i=edges[e][0],j=edges[e][1];
        if(state[i].p>=paths[i].exit || state[j].p>=paths[j].exit) continue;
        double ttc=contact_ttc(paths[i],paths[j],state[i],state[j],sizes[i],sizes[j]);
        double share=.5;
        if(std::isfinite(ttc)) {
            ++stats.urgent;
            double discount=arm==2?.8:std::clamp(1-std::exp(-.3*ttc),.05,.99);
            share=1/(1+discount);
            if(free_time(paths[j].exit-state[j].p,state[j].v)<free_time(paths[i].exit-state[i].p,state[i].v)) share=1-share;
        }
        const double bi=bank[i][base[i]].cost,bj=bank[j][base[j]].cost;
        double maxgain=0;
        for(int a=0;a<count;a++) for(int b=0;b<count;b++) if(safe[e][a][b]){
            double gi=bi-bank[i][a].cost,gj=bj-bank[j][b].cost;
            if(gi>=0 && gj>=0) maxgain=std::max(maxgain,gi+gj);
        }
        auto best=std::make_tuple(inf,inf,0,0);
        for(int a=0;a<count;a++) for(int b=0;b<count;b++) if(safe[e][a][b]){
            double gi=bi-bank[i][a].cost,gj=bj-bank[j][b].cost,g=gi+gj;
            if(gi<0||gj<0||g<=1e-8||g<maxgain-.8) continue;
            auto score=std::make_tuple(std::abs(gi/g-share),-g,a,b);
            if(score<best){best=score;contract[e]={a,b};}
        }
        if(contract[e].a>=0) ++stats.contracts;
    }
    auto best=std::make_tuple(100,inf,inf,inf,Triple{});
    Triple result{};
    for(const auto& op:options){
        if(op.last>best_last+1.) continue;
        int broken=0;double difference=0;
        for(int e=0;e<3;e++){
            auto con=contract[e];if(con.a<0) continue;
            int i=edges[e][0],j=edges[e][1];
            double da=std::abs(bank[i][op.action[i]].crossing-bank[i][con.a].crossing);
            double db=std::abs(bank[j][op.action[j]].crossing-bank[j][con.b].crossing);
            broken+=(std::max(da,db)>.3);difference+=da+db;
        }
        auto score=std::make_tuple(broken,difference,op.last,op.total,op.action);
        if(score<best){best=score;result=op.action;}
    }
    return result;
}
} // namespace zs

extern "C" __declspec(dllexport) int simulate_zs(const double* geometry,const int* counts,
    const double* gate,const double* initial,const double* dimensions,const int* ramp,
    const double* entries,const double* idm,int arm,double* trace,double* metrics) {
    using namespace zs;
    Path paths[3];Size sizes[3];State state[3];Times entered,crossed{inf,inf,inf};
    int offset=0;
    for(int i=0;i<3;i++) {
        paths[i]={geometry+4*offset,counts[i],gate[i]-45.,gate[i]};offset+=counts[i];
        sizes[i]={dimensions[2*i]/2,dimensions[2*i+1]/2};
        state[i]={0,initial[i]};entered[i]=entries[i];
    }
    double minimum=inf,first_contact=inf;
    auto sample=[&](const State* x,double t){
        for(const auto& pair:edges) {
            int i=pair[0],j=pair[1];
            if(x[i].p>paths[i].end()+1e-8||x[j].p>paths[j].end()+1e-8) continue;
            minimum=box_gap(paths[i].at(x[i].p),paths[j].at(x[j].p),sizes[i],sizes[j],minimum);
            if(minimum<=1e-8) first_contact=std::min(first_contact,t);
        }
    };
    Counters stats;Triple action{};int still=0,n=0;bool rejected=false;
    sample(state,0);
    for(int k=0;k<=1200;k++){
        double now=k*.1;
        for(int i=0;i<3;i++){trace[k*6+2*i]=state[i].p;trace[k*6+2*i+1]=state[i].v;}
        n=k+1;
        if(k==1200 || (k>=50 && (now>=std::max({crossed[0],crossed[1],crossed[2]})+2 || still>=20))) break;
        if(k%4==0) action=choose(arm,paths,state,sizes,ramp,idm,now,entered,crossed,stats);
        if(action[0]<0){rejected=true;break;}
        State next[3];bool stopped=true;
        for(int i=0;i<3;i++){
            next[i]=move(state[i],commands[action[i]].first,.1);
            if(next[i].p-state[i].p>1e-8 && state[i].p<paths[i].end()) stopped=false;
            mark(entered[i],paths[i].entry,state[i],next[i],now,.1);
            mark(crossed[i],paths[i].exit,state[i],next[i],now,.1);
        }
        for(int h=1;h<=5;h++){
            State partial[3];
            for(int i=0;i<3;i++) partial[i]=move(state[i],commands[action[i]].first,h*.02);
            sample(partial,now+h*.02);
        }
        // Include each recorded-path departure boundary in the geometry audit.
        for(int i=0;i<3;i++) if(state[i].p<paths[i].end()&&next[i].p>paths[i].end()){
            double lo=0,hi=.1;
            for(int h=0;h<28;h++){double mid=(lo+hi)/2;
                if(move(state[i],commands[action[i]].first,mid).p<paths[i].end()) lo=mid;else hi=mid;}
            State partial[3];for(int j=0;j<3;j++) partial[j]=move(state[j],commands[action[j]].first,lo);
            sample(partial,now+lo);
        }
        std::copy(next,next+3,state);still=stopped?still+1:0;
    }
    for(int i=0;i<3;i++){metrics[i]=crossed[i];metrics[3+i]=entered[i];}
    metrics[6]=minimum;metrics[7]=first_contact;metrics[8]=stats.decisions;metrics[9]=stats.fallback;
    metrics[10]=stats.urgent;metrics[11]=stats.contracts;
    metrics[12]=rejected;
    return n;
}
