// Experimental policy variants. Included in the full-path simulation's anonymous namespace.
enum class Formula { Fixed, Legacy, Mapped, Timed, MappedTimed, Flat, Count };

double bargaining_discount(Formula mode, bool use_ttc, const Path* paths, const State* state, const Size* sizes) {
    if (mode == Formula::Legacy)
        return use_ttc ? 1. - std::exp(-.3 * ttc(paths, state, sizes)) : .8;
    if (mode == Formula::Mapped || mode == Formula::MappedTimed) {
        const double time = ttc(paths, state, sizes);
        return .2 + .6 / (1. + std::exp((2.5 - time) / .6));
    }
    return .8;
}

double buffer_entry_time(const Profile& a, const Profile& b, const Path* paths, const Size* sizes) {
    constexpr double buffer = 2.;
    const double horizon = std::min({5., a.arrival, b.arrival});
    auto inside = [&](const Pose& p, const Pose& q) {
        return box_gap(p, q, sizes[0], sizes[1], buffer + 1.e-4) <= buffer;
    };
    if (inside(paths[0].at(a.trajectory[0].p), paths[1].at(b.trajectory[0].p))) return 0.;
    for (int i = 1; i * .2 < horizon; ++i) {
        if (i > a.poses_until) { a.poses[i] = paths[0].at(a.trajectory[2*i].p); a.poses_until = i; }
        if (i > b.poses_until) { b.poses[i] = paths[1].at(b.trajectory[2*i].p); b.poses_until = i; }
        if (inside(a.poses[i], b.poses[i])) return i * .2;
    }
    if (inside(paths[0].at(forecast_position(a, horizon)), paths[1].at(forecast_position(b, horizon)))) return horizon;
    return inf;
}

double time_penalty(double entry, bool flat) {
    if (!std::isfinite(entry)) return 0.;
    return 4. * std::exp(-(flat ? 2.5 : entry) / 2.);
}

void consider_buffer(std::array<Profile,2>& proposal, const Path* paths, const Size* sizes,
                     const State* state, bool continuous, int checks, bool flat) {
    const double entry = buffer_entry_time(proposal[0], proposal[1], paths, sizes);
    // Present intrusion is shared by all candidates, absent intrusion has zero baseline cost.
    if (entry == 0. || !std::isfinite(entry)) return;
    double best = time_penalty(entry, flat);
    Banks alternatives;
    int winner = -1, selected = -1;
    for (int j = 0; j < 2; ++j) {
        build_bank(alternatives[j], paths[j], state[j], continuous, true);
        for (int k = 0; k < int(alternatives[j].size()); ++k) {
            const Profile& p = alternatives[j][k];
            // Only one profile changes. Delay of the vehicle retaining its offer is zero.
            const double delay = std::max(0., p.finish - proposal[j].finish);
            if (delay >= best - 1.e-9) continue;
            const Profile& a = j == 0 ? p : proposal[0];
            const Profile& b = j == 1 ? p : proposal[1];
            const double cost = delay + time_penalty(buffer_entry_time(a, b, paths, sizes), flat);
            if (cost >= best - 1.e-9 || !safe(a, b, paths, sizes, checks, true)) continue;
            best = cost;
            winner = j;
            selected = k;
        }
    }
    if (winner >= 0) proposal[winner] = alternatives[winner][selected];
}
