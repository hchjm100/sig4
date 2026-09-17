# SIG4

SIG4 is a **Self-Interacting Dark Matter (SIDM)** module for non-cosmological simulations based on **GADGET-4**.

The name **SIG4** refers to a SIDM module implemented in GADGET-4.

## Overview

To improve the modeling of SIDM scattering, SIG4 implements a modified version of the cumulative-probability neighbor-sampling method, referred to as **Mod-CPNS**. This method is based on the CPNS scattering approach and is designed to better control the selection of scattering partners.

SIG4 also includes a customized MPI parallelization framework for handling scattering events across different MPI ranks.

In addition to the Mod-CPNS scattering method, SIG4 includes several numerical techniques to improve the stability and accuracy of SIDM simulations, including:

- neighbor-finding control for scattering partner selection;
- a multi-scattering treatment;
- support for constant self-interaction cross sections;
- support for velocity-dependent self-interaction cross sections.

The package has been tested using idealized SIDM setups and compared with previous numerical studies to validate its performance in modeling SIDM halo evolution.

## SIDM Parameters

The newly added SIG4 hyper-parameters are described in the file:

```text
SIDMParamsIntro
```

Some hyper-parameters are related to the adaptive softening method. By default, the adaptive softening method is disabled.

Before running a simulation, users are encouraged to check `SIDMParamsIntro` carefully and make sure the SIDM-related parameters are set consistently with the intended simulation setup.

## Configuration

The template configuration file is:

```text
CurrConfig.sh
```

The SIG4-related compile-time options are listed in the section labeled:

```text
SIDM related
```

Users can modify the options in this section according to the SIDM simulation setup they want to use.

After modifying `CurrConfig.sh`, the code should be recompiled.

CPNS examines the full neighbor list and retains the nearest
`MAX_DETERMINE_NGB_NUM` particles (38 by default). If the initial search does not
contain enough valid particles, SIG4 enlarges the search and repeats the tree walk
before drawing scattering random numbers. `EXPECT_NUM_NGB_SIDM` no longer caps
CPNS candidates. See `SIDMParamsIntro` for the distinction between search radius,
probability kernel radius, and the logged neighbor count.

The standalone neighbor-selection regression tests require only a C++11 compiler:

```bash
c++ -std=c++11 -O2 -Wall -Wextra -pedantic tests/test_cpns_neighbors.cc -o /tmp/test_cpns_neighbors
/tmp/test_cpns_neighbors
python3 tests/test_cpns_search_flow.py
```

These tests cover candidate ordering, spherical filtering, radius expansion,
periodic distances, and insufficient-neighbor handling. The Python test compiles
the production retry controller and selection prefix with a simulated tree
backend, including delayed remote branches and ranks with no active particles.
Full MPI simulations should additionally be checked on the target cluster with
the normal SIG4 build.

For the homogeneous scattering-rate test, use physical elapsed time in the
analytical prediction. With the example kpc and km/s units, one code-time unit
is **0.977792354298 Gyr**, not exactly one Gyr. The comparison utility requires
an explicit input time unit to avoid a 2.22% normalization error or converting
times twice. See [the benchmark guide](documentation/sidm-scattering-benchmark.md)
for the calculation, usage and standalone normalization checks.

## Compilation

After modifying the configuration file, the code can be compiled using:

```bash
make clean
make CONFIG=CurrConfig.sh EXEC=your_execution_name
```

Here, `your_execution_name` is the name of the executable to be generated.

## Running a Simulation

After modifying the simulation parameter file, for example:

```text
param1.txt
```

the simulation can be submitted using a running script, for example:

```text
run1.sh
```

On a SLURM-based system, the job can be submitted with:

```bash
sbatch run1.sh
```

Before submitting the job, make sure that `run1.sh` points to the correct executable and the correct parameter file.

## Citation

If you use SIG4 in your research, please cite the relevant paper.
