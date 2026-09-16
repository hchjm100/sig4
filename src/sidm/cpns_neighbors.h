#ifndef SIG4_CPNS_NEIGHBORS_H
#define SIG4_CPNS_NEIGHBORS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <queue>
#include <vector>

namespace sidm_cpns {

// Candidate must contain a distance `dr` and a pointer `data` to a Neighbor.
// The distance callback supplies squared nearest-image distances. Scan the
// complete tree-walk list: its order need not agree with distance from the bullet.
template <typename Candidate, typename Neighbor, typename DistanceSquared>
std::vector<Candidate> nearest_neighbors(std::vector<Neighbor> &neighbors,
                                         std::size_t required, double radius,
                                         DistanceSquared distance_squared) {
    std::vector<Candidate> result;
    if (required == 0 || !(radius > 0) || !std::isfinite(radius))
        return result;

    const auto farther = [](const Candidate &a, const Candidate &b) {
        return a.dr < b.dr;
    };
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(farther)> heap(farther);
    const double radius2 = radius * radius;

    for (auto &neighbor : neighbors) {
        const double dr2 = distance_squared(neighbor);
        // Match the tree walk's exclusion of the bullet/coincident positions.
        if (!(dr2 > 0) || !std::isfinite(dr2) || dr2 > radius2)
            continue;
        const double dr = std::sqrt(dr2);
        if (heap.size() < required) {
            heap.push(Candidate{dr, &neighbor});
        } else if (dr < heap.top().dr) {
            heap.pop();
            heap.push(Candidate{dr, &neighbor});
        }
    }

    result.reserve(heap.size());
    while (!heap.empty()) {
        result.push_back(heap.top());
        heap.pop();
    }
    std::sort(result.begin(), result.end(), farther);
    return result;
}

// Return false once a search covering the whole coordinate region has already
// failed. Never substitute a different physical kernel for missing neighbors.
inline bool grow_search_radius(double current, double maximum, double &next) {
    if (!(current > 0) || !std::isfinite(current) ||
        !(maximum > current) || !std::isfinite(maximum))
        return false;
    next = current > maximum / 2 ? maximum : 2 * current;
    return next > current;
}

} // namespace sidm_cpns

#endif
