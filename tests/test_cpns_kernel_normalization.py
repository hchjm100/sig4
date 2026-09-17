#!/usr/bin/env python3
"""Check the production cubic kernel and its k=38 Poisson normalization.

This is a controlled estimator test, not an MPI simulation or a test of collision
vetoes. It requires only Python and a C++11 compiler, like test_cpns_search_flow.py.
"""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "src/gravtree/gwalk.cc").read_text()
start = source.index("double gwalk::get_Wij(")
opening = source.index("{", start)
depth = 1
end = opening + 1
while depth:
    depth += (source[end] == "{") - (source[end] == "}")
    end += 1
kernel = source[start:end].replace("double gwalk::get_Wij(", "double get_Wij(", 1)

program = r'''
#include <cmath>
#include <cstdio>
#include <random>
''' + kernel + r'''
int main() {
    const double pi = std::acos(-1.0);
    // Independent numerical integral: int_0^h 4*pi*r^2*W(h,r) dr = 1.
    for (double h : {0.1, 1.0, 10.0}) {
        const int bins = 20000;
        double integral = 0;
        for (int i=0; i<=bins; ++i) {
            const double r = h*i/bins;
            const int weight = (i == 0 || i == bins) ? 1 : (i % 2 ? 4 : 2);
            integral += weight*4*pi*r*r*get_Wij(h,r)*h/(3*bins);
        }
        if (std::abs(integral-1) > 1e-10 || get_Wij(h,h) != 0) return 1;
    }
    const int k = 38, trials = 500000;
    std::mt19937_64 rng(1781);
    // Homogeneous Poisson process with number density 1: V_k ~ Gamma(k,1).
    std::gamma_distribution<double> volume(k,1.0);
    std::uniform_real_distribution<double> unit(0.0,1.0);
    double sum = 0, sum2 = 0;
    for (int t=0; t<trials; ++t) {
        const double h = std::cbrt(3*volume(rng)/(4*pi));
        double rate = get_Wij(h,h);  // kth particle is on the boundary.
        for (int j=1; j<k; ++j) rate += get_Wij(h,h*std::cbrt(unit(rng)));
        sum += rate;
        sum2 += rate*rate;
    }
    const double mean = sum/trials;
    const double se = std::sqrt((sum2/trials-mean*mean)/trials);
    std::printf("CPNS k=38 kernel mean=%.9f, standard error=%.9f, expected=1\n", mean, se);
    return std::abs(mean-1) < 5*se ? 0 : 1;
}
'''

with tempfile.TemporaryDirectory() as directory:
    cpp = Path(directory) / "kernel.cc"
    executable = Path(directory) / "kernel"
    cpp.write_text(program)
    subprocess.run(shlex.split(os.environ.get("CXX", "c++")) +
                   ["-std=c++11", "-O2", "-Wall", "-Wextra", "-pedantic", str(cpp), "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True)
