// Variable-size fixed-path bargaining. Reuse the ZS prediction and body geometry.
#include "zs_three_car_kernel.cpp"
#include <numeric>

namespace network {
constexpr int actions = 6, width = 48;
constexpr int command[actions] = {0, 1, 2, 3, 4, 7};
using Bank = std::vector<std::array<zs::Motion,actions>>;
struct Edge {
    int i,j;
    bool safe[actions][actions]{};
    int target_i=-1,target_j=-1;
};
struct Plan {
    std::vector<int> choice;
    double last=0,total=0,travel=0,idm_error=0;
};

std::vector<Plan> shortlist(const Bank& bank, const std::vector<Edge>& edges,
                            const std::vector<bool>& active, bool braking,
                            const std::vector<std::array<double,actions>>* errors=nullptr) {
    std::vector<Plan> beam(1);
    for(int i=0;i<int(bank.size());++i) {
        std::vector<Plan> next;
        for(const auto& p:beam) for(int a=0;a<(active[i]?actions:1);++a) {
            bool ok=true;
            for(const auto& e:edges) if(e.j==i && !e.safe[p.choice[e.i]][a]) {ok=false;break;}
            if(!ok) continue;
            Plan q=p;
            q.choice.push_back(a);
            if(active[i]){
                const auto& m=bank[i][a];
                q.last=std::max(q.last,m.crossing);
                q.total+=m.cost;
                q.travel+=m.station[2]+m.station[5]+m.station[10];
                if(errors) q.idm_error+=(*errors)[i][a];
            }
            next.push_back(std::move(q));
        }
        const auto less=[braking,errors](const Plan& a,const Plan& b){
            if(errors && a.idm_error!=b.idm_error) return a.idm_error<b.idm_error;
            if(braking && a.travel!=b.travel) return a.travel<b.travel;
            return std::tie(a.last,a.total,a.choice)<std::tie(b.last,b.total,b.choice);
        };
        const auto keep=std::min(next.size(),size_t(width));
        std::partial_sort(next.begin(),next.begin()+keep,next.end(),less);
        next.resize(keep);
        beam.swap(next);
        if(beam.empty()) break;
    }
    return beam;
}

std::vector<int> choose(const std::vector<Path>& paths,const std::vector<Size>& sizes,
                        const std::vector<State>& x,const std::vector<std::pair<int,int>>& nearby,
                        int arm,double now,int& urgent,int& recover) {
    const int n=x.size();
    Bank bank(n);
    std::vector<bool> active(n);
    for(int i=0;i<n;++i) {
        active[i]=x[i].p<=paths[i].end()+1e-8;
        if(active[i]) for(int a=0;a<actions;++a)
            bank[i][a]=zs::predict(paths[i],x[i],command[a],now,now,inf);
    }
    std::vector<Edge> edges;
    for(auto [i,j]:nearby) if(active[i] && active[j]) edges.push_back(Edge{i,j});
    auto fill=[&](bool recovery){
        for(auto& e:edges) for(int a=0;a<actions;++a) for(int b=0;b<actions;++b)
            e.safe[a][b]=zs::pair_clear(bank[e.i][a],bank[e.j][b],paths[e.i],paths[e.j],
                                        sizes[e.i],sizes[e.j],recovery);
    };
    fill(false);
    if(arm==4){
        std::vector<std::array<double,actions>> errors(n);
        for(int i=0;i<n;++i) if(active[i]){
            const auto a=paths[i].at(x[i].p);
            double gap=inf,leader=x[i].v;
            for(int j=0;j<n;++j) if(j!=i && active[j]){
                const auto b=paths[j].at(x[j].p);
                double dx=b.x-a.x,dy=b.y-a.y,along=dx*a.c+dy*a.s;
                if(along<=0 || a.c*b.c+a.s*b.s<.8660254 ||
                   std::abs(-dx*a.s+dy*a.c)>sizes[i].w+sizes[j].w+.25) continue;
                double space=std::max(.1,along-sizes[i].l-sizes[j].l);
                if(space<gap){gap=space;leader=x[j].v;}
            }
            const double desired=2+std::max(0.,1.2*x[i].v+x[i].v*(x[i].v-leader)/(2*std::sqrt(3.)));
            const double target=std::clamp(1.5*(1-std::pow(x[i].v/15.,4)-std::pow(desired/gap,2)),-4.,2.);
            for(int a=0;a<actions;++a)
                errors[i][a]=std::pow((zs::move(x[i],zs::commands[command[a]].first,.4).v-x[i].v)/.4-target,2);
        }
        auto idm=shortlist(bank,edges,active,false,&errors);
        if(!idm.empty()) return idm.front().choice;
    }
    auto fast=shortlist(bank,edges,active,false);
    if((arm==3 || arm==4) && !fast.empty()) return fast.front().choice;
    auto slow=shortlist(bank,edges,active,true);
    if(fast.empty() && slow.empty()) {
        ++recover;
        fill(true);
        slow=shortlist(bank,edges,active,true);
        return slow.empty()?std::vector<int>{}:slow.front().choice;
    }
    if(fast.empty()) fast=slow;
    if(slow.empty()) slow=fast;
    if(arm==3 || arm==4)
        return std::min_element(fast.begin(),fast.end(),[](const Plan& a,const Plan& b){
            return std::tie(a.last,a.total,a.choice)<std::tie(b.last,b.total,b.choice);})->choice;
    const auto base=slow.front().choice;
    fast.insert(fast.end(),slow.begin(),slow.end());
    double best_last=inf;
    for(const auto& p:fast) best_last=std::min(best_last,p.last);
    for(auto& e:edges) {
        const int i=e.i,j=e.j;
        const double ttc=zs::contact_ttc(paths[i],paths[j],x[i],x[j],sizes[i],sizes[j]);
        double share=.5;
        if(std::isfinite(ttc)){
            ++urgent;
            const double discount=arm==1?.8:std::clamp(1-std::exp(-.3*ttc),.05,.99);
            share=1/(1+discount);
            if(zs::free_time(paths[j].end()-x[j].p,x[j].v)<zs::free_time(paths[i].end()-x[i].p,x[i].v))
                share=1-share;
        }
        double largest=0;
        const auto gains=[&](int a,int b){return std::make_pair(bank[i][base[i]].cost-bank[i][a].cost,
                                                               bank[j][base[j]].cost-bank[j][b].cost);};
        for(int a=0;a<actions;++a) for(int b=0;b<actions;++b) if(e.safe[a][b]){
            auto [u,v]=gains(a,b);
            if(u>=0 && v>=0) largest=std::max(largest,u+v);
        }
        auto best=std::make_tuple(inf,inf,0,0);
        for(int a=0;a<actions;++a) for(int b=0;b<actions;++b) if(e.safe[a][b]){
            auto [u,v]=gains(a,b);
            if(u<0 || v<0 || u+v<=1e-8 || u+v<largest-.8) continue;
            auto score=std::make_tuple(std::abs(u/(u+v)-share),-u-v,a,b);
            if(score<best){best=score;e.target_i=a;e.target_j=b;}
        }
    }
    std::vector<int> result;
    auto best=std::make_tuple(std::numeric_limits<int>::max(),inf,inf,inf,std::vector<int>{});
    for(const auto& p:fast) if(p.last<=best_last+1.) {
        int misses=0;double deviation=0;
        for(const auto& e:edges) if(e.target_i>=0){
            double u=std::abs(bank[e.i][p.choice[e.i]].crossing-bank[e.i][e.target_i].crossing);
            double v=std::abs(bank[e.j][p.choice[e.j]].crossing-bank[e.j][e.target_j].crossing);
            misses+=std::max(u,v)>.3; deviation+=u+v;
        }
        auto score=std::make_tuple(misses,deviation,p.last,p.total,p.choice);
        if(score<best){best=score;result=p.choice;}
    }
    return result;
}
}

extern "C" __declspec(dllexport) int simulate_network(int n,const double* geometry,const int* counts,
    const double* initial,const double* dims,int arm,double* trace,double* result) {
    using namespace network;
    std::vector<Path> paths;std::vector<Size> sizes;std::vector<State> x;
    std::vector<std::array<double,4>> bounds;
    int offset=0;
    for(int i=0;i<n;++i){
        const double* g=geometry+4*offset;
        paths.push_back({g,counts[i],0.,g[(counts[i]-1)*4]});
        sizes.push_back({dims[2*i]/2,dims[2*i+1]/2});
        x.push_back({0,initial[i]});
        std::array<double,4> box{inf,-inf,inf,-inf};
        for(int k=0;k<counts[i];++k){
            box[0]=std::min(box[0],g[k*4+1]);box[1]=std::max(box[1],g[k*4+1]);
            box[2]=std::min(box[2],g[k*4+2]);box[3]=std::max(box[3],g[k*4+2]);
        }
        bounds.push_back(box);offset+=counts[i];
    }
    std::vector<std::pair<int,int>> nearby;
    for(int i=0;i<n;++i) for(int j=i+1;j<n;++j){
        auto a=bounds[i],b=bounds[j];
        double radius=std::hypot(sizes[i].l,sizes[i].w)+std::hypot(sizes[j].l,sizes[j].w)+.3;
        if(a[0]<=b[1]+radius && b[0]<=a[1]+radius && a[2]<=b[3]+radius && b[2]<=a[3]+radius)
            nearby.emplace_back(i,j);
    }
    int urgent=0,recover=0,status=2,rows=0;
    std::vector<int> act(n,2);
    for(int k=0;k<=600;++k){
        bool finished=true;
        for(int i=0;i<n;++i){
            trace[(k*n+i)*2]=x[i].p;trace[(k*n+i)*2+1]=x[i].v;
            finished &= x[i].p>=paths[i].end();
        }
        rows=k+1;
        if(finished){status=0;break;}
        if(k==600) break;
        if(arm!=0 && k%4==0){
            act=choose(paths,sizes,x,nearby,arm,k*.1,urgent,recover);
            if(act.empty()){status=1;break;}
        }
        for(int i=0;i<n;++i)
            x[i]=zs::move(x[i],zs::commands[command[act[i]]].first,.1);
    }
    result[0]=status;result[1]=urgent;result[2]=recover;
    return rows;
}
