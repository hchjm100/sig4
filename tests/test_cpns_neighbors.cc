#include "../src/sidm/cpns_neighbors.h"

#include <array>
#include <cassert>
#include <iostream>
#include <limits>
#include <random>
#include <set>

struct Neighbor {
    int id;
    std::array<double, 3> position;
};
struct Candidate {
    double dr;
    Neighbor *data;
};

double distance2(const Neighbor &n) {
    const auto &p = n.position;
    return p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
}

std::set<int> ids(const std::vector<Candidate> &selected) {
    std::set<int> result;
    for (const auto &c : selected) result.insert(c.data->id);
    return result;
}

// Independent reference: sort every eligible particle rather than using a heap.
template <typename Distance>
void compare_with_brute_force(std::vector<Neighbor> &neighbors, std::size_t k,
                              double radius, Distance dist2) {
    std::vector<std::pair<double, int>> expected;
    for (const auto &n : neighbors) {
        const double d2 = dist2(n);
        if (d2 > 0 && std::isfinite(d2) && d2 <= radius * radius)
            expected.push_back(std::make_pair(std::sqrt(d2), n.id));
    }
    std::sort(expected.begin(), expected.end());
    if (expected.size() > k) expected.resize(k);
    auto selected = sidm_cpns::nearest_neighbors<Candidate>(neighbors, k, radius, dist2);
    assert(selected.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        assert(std::abs(selected[i].dr - expected[i].first) < 1e-12);
        assert(selected[i].data->id == expected[i].second);
    }
}

void test_complete_list_and_order() {
    std::vector<Neighbor> neighbors;
    for (int i = 0; i < 90; ++i) neighbors.push_back({i, {{0.2 + 0.005 * i, 0, 0}}});
    for (int i = 0; i < 18; ++i) neighbors.push_back({90 + i, {{0.01 + 0.005 * i, 0, 0}}});
    auto selected = sidm_cpns::nearest_neighbors<Candidate>(neighbors, 38, 1, distance2);
    assert(selected.size() == 38);
    assert(std::abs(selected.back().dr - 0.295) < 1e-12);
    const auto expected_ids = ids(selected);
    for (int i = 90; i < 108; ++i) assert(expected_ids.count(i) == 1);

    std::mt19937 generator(8123);
    for (int trial = 0; trial < 200; ++trial) {
        std::shuffle(neighbors.begin(), neighbors.end(), generator);
        compare_with_brute_force(neighbors, 38, 1, distance2);
        assert(ids(sidm_cpns::nearest_neighbors<Candidate>(neighbors, 38, 1, distance2)) == expected_ids);
    }
    // Extra distant neighbors must not change the selected set or kernel radius.
    for (int i = 0; i < 181; ++i) neighbors.push_back({108 + i, {{0.7 + i * 0.001, 0, 0}}});
    assert(neighbors.size() == 289);
    assert(ids(sidm_cpns::nearest_neighbors<Candidate>(neighbors, 38, 1, distance2)) == expected_ids);
}

void test_cube_corners_and_residual_candidates() {
    std::vector<Neighbor> neighbors;
    for (int i = 0; i < 35; ++i) neighbors.push_back({i, {{0.4 + 0.01 * i, 0, 0}}});
    // Inside the search cube, outside the search sphere.
    for (int i = 0; i < 55; ++i) neighbors.push_back({35 + i, {{0.9, 0.9, 0.9 - 0.001 * i}}});
    for (int i = 0; i < 18; ++i) neighbors.push_back({90 + i, {{0.1 + 0.01 * i, 0, 0}}});
    auto selected = sidm_cpns::nearest_neighbors<Candidate>(neighbors, 38, 1, distance2);
    assert(selected.size() == 38);
    assert(std::abs(selected.back().dr - 0.59) < 1e-12);
    compare_with_brute_force(neighbors, 38, 1, distance2);
}

void test_search_expansion() {
    std::vector<Neighbor> particles;
    for (int i = 1; i <= 100; ++i) particles.push_back({i, {{0.01 * i, 0, 0}}});
    double radius = 0.02;
    int retries = 0;
    std::vector<Candidate> selected;
    for (;;) {
        // Rebuild each list, as a new tree walk does, rather than append retries.
        std::vector<Neighbor> candidates;
        for (const auto &p : particles)
            if (p.position[0] <= radius) candidates.push_back(p);
        selected = sidm_cpns::nearest_neighbors<Candidate>(candidates, 38, radius, distance2);
        if (selected.size() == 38) {
            assert(ids(selected).size() == 38);
            assert(std::abs(selected.back().dr - 0.38) < 1e-12);
            break;
        }
        double next;
        assert(sidm_cpns::grow_search_radius(radius, 2, next));
        radius = next;
        assert(++retries < 10);
    }
    assert(retries > 1);
}

void test_periodic_distances() {
    std::vector<Neighbor> neighbors;
    for (int i = 1; i <= 80; ++i) neighbors.push_back({i, {{0.005 * i, 0, 0}}});
    for (int i = 1; i <= 40; ++i) neighbors.push_back({80 + i, {{1 - 0.004 * i - 0.00001, 0, 0}}});
    auto periodic_distance2 = [](const Neighbor &n) {
        double sum = 0;
        for (double x : n.position) {
            x -= std::round(x);
            sum += x * x;
        }
        return sum;
    };
    compare_with_brute_force(neighbors, 38, 0.3, periodic_distance2);
}

void test_insufficient_and_boundary_cases() {
    std::vector<Neighbor> neighbors{{0, {{0, 0, 0}}}, {1, {{0.1, 0, 0}}}, {2, {{0.2, 0, 0}}}};
    auto selected = sidm_cpns::nearest_neighbors<Candidate>(neighbors, 38, 0.2, distance2);
    assert(selected.size() == 2); // A shortage is reported, never padded.
    assert(selected.back().dr == 0.2); // Boundary is included; self is excluded.
    assert(sidm_cpns::nearest_neighbors<Candidate>(neighbors, 0, 1, distance2).empty());
    assert(sidm_cpns::nearest_neighbors<Candidate>(neighbors, 38, 0, distance2).empty());
    neighbors.clear();
    assert(sidm_cpns::nearest_neighbors<Candidate>(neighbors, 38, 1, distance2).empty());
    double next;
    assert(sidm_cpns::grow_search_radius(0.8, 1, next) && next == 1);
    assert(!sidm_cpns::grow_search_radius(1, 1, next));
    assert(!sidm_cpns::grow_search_radius(0, 1, next));
    assert(!sidm_cpns::grow_search_radius(std::numeric_limits<double>::infinity(), 1, next));
    assert(!sidm_cpns::grow_search_radius(1, std::numeric_limits<double>::infinity(), next));
}

int main() {
    test_complete_list_and_order();
    test_cube_corners_and_residual_candidates();
    test_search_expansion();
    test_periodic_distances();
    test_insufficient_and_boundary_cases();
    std::cout << "CPNS neighbor regression tests passed\n";
}
