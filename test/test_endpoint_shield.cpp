// Build with g++ -std=c++17 -O2. Uses the same geometry and dynamics as the DLL.
#include "common_window_ttc_kernel.cpp"
#include <cassert>

int main() {
    const double right_angle=std::acos(-1.)/2;
    const double east[]{0,-1.1,0,0, 25,23.9,0,0};
    const double north[]{0,0,-1.1,right_angle, 25,0,23.9,right_angle};
    const Path crossing[]{{east,2,1.1,1.1},{north,2,1.1,1.1}};
    const Size small[]{{.025,.025},{.025,.025}};
    const JointState approaching{State{0,10},State{0,10}};
    const std::array<Profile,2> straight{
        profile(crossing[0],approaching[0],{0,10,1},true),
        profile(crossing[1],approaching[1],{0,10,1},true)};
    // First contact falls strictly between the old 0.2 s samples.
    assert(safe(straight[0],straight[1],crossing,small,60,true));
    JointPlan plan;
    assert(!certify_proposal(plan,straight,crossing,small));

    // One rectangle rotates through the other at an intermediate path knot.
    // Its initial and final headings are the same.
    const double turning[]{0,0,0,0, .1,.1,0,right_angle, .2,.2,0,0};
    const double parked[]{0,.1,1.3,0, 2,2.1,1.3,0};
    const Path curved[]{{turning,3,0,0},{parked,2,0,0}};
    const Size unequal[]{{2.,.1},{.1,.1}};
    assert(!swept_clear(curved,unequal,{0,0},{.2,0}));

    // Score through the exact (fractional-tick) first exit, including contact
    // at that boundary, but ignore interactions after the first car leaves.
    const double touching[]{0,-2,0,0, 1,-1,0,0};
    const double clear_exit[]{0,-2,0,0, .8,-1.2,0,0};
    const double stationary[]{0,0,0,0, 5,5,0,0};
    Path exiting[]{{touching,2,0,0},{stationary,2,0,0}};
    const Size unit[]{{.5,.5},{.5,.5}};
    const JointState before{State{0,15},State{0,0}}, after{State{1.5,15},State{0,0}};
    assert(!certified_tick(exiting,unit,before,after));
    exiting[0].data=clear_exit;
    assert(certified_tick(exiting,unit,before,after));

    // With no new admissible offer, continue the exact already-checked suffix.
    const JointState stopped{State{0,0},State{0,0}};
    JointPlan reserve{stopped};
    assert(append_escape(reserve,crossing,small,{10,0},1.));
    const auto old_size=reserve.size();
    const auto old_prefix=reserve[replan];
    double reserve_margin=1.;
    assert(!choose_execution_plan(reserve,reserve_margin,crossing,small,stopped,straight,false));
    assert(reserve.size()==old_size && same_state(reserve[replan].data(),old_prefix.data()));
    assert(departed(crossing,reserve.back()));
    reserve.insert(reserve.begin(),replan,stopped);
    assert(has_remaining_motion(reserve));
    assert(!choose_execution_plan(reserve,reserve_margin,crossing,small,stopped,straight,false));
    assert(same_state(reserve[replan].data(),stopped.data()));

    // A moving prefix on a long route needs a physically realizable stop
    // beyond the forecast horizon; the reserve must not just expire in motion.
    const double long_a[]{0,0,0,0, 1000,1000,0,0}, long_b[]{0,0,4,0, 1000,1000,4,0};
    const Path parallel[]{{long_a,2,0,0},{long_b,2,0,0}};
    const std::array<Profile,2> cruising{
        profile(parallel[0],approaching[0],{0,15,1},true),
        profile(parallel[1],approaching[1],{0,15,1},true)};
    assert(certify_proposal(plan,cruising,parallel,unit));
    assert(plan.size()>samples && plan.back()[0].v==0 && plan.back()[1].v==0);

    // A close parallel lane can still safely pass under the physical tier.
    const double close_b[]{0,0,1.5,0, 1000,1000,1.5,0};
    const Path close[]{{long_a,2,0,0},{close_b,2,0,0}};
    JointPlan narrow;
    assert(choose_execution_plan(narrow,reserve_margin,close,unit,approaching,cruising,true));
    assert(reserve_margin==0 && narrow[replan][0].p>0);

    // Starting in overlap cannot produce a certified plan. The short-window
    // fallback can clear the front car while holding the rear car stationary.
    const double front[]{0,.8,0,0, 20,20.8,0,0};
    const Path overlap[]{{front,2,0,0},{stationary,2,0,0}};
    JointPlan empty;
    assert(!choose_execution_plan(empty,reserve_margin,overlap,unit,stopped,straight,false));
    assert(empty.empty());
    const auto emergency=emergency_segment(overlap,unit,stopped);
    assert(emergency.back()[0].p>0 && emergency.back()[1].p==0);
}
