#!/usr/bin/env python3
"""Compare homogeneous, non-comoving SIDM counts with a Maxwellian prediction.

Input: two whitespace-separated columns, time and cumulative *events* (each pair
counted once). The time unit must be chosen explicitly. See
documentation/sidm-scattering-benchmark.md for assumptions and examples.
"""

import argparse
import csv
import math
from pathlib import Path
import sys

# Match the conventions in SIG4's constants.h and the Appendix A notebook.
SECONDS_PER_GYR = 3.15576e16
CM_PER_KPC = 3.085678e21
GRAMS_PER_MSUN = 1.989e33


def read_parameters(path):
    """Read only the numerical parameters needed here; accept Gadget comments."""
    wanted = {"ComovingIntegrationOn", "TimeBegin", "UnitLength_in_cm",
              "UnitVelocity_in_cm_per_s"}
    result = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        fields = line.split("%", 1)[0].split("#", 1)[0].split()
        if not fields or fields[0] not in wanted:
            continue
        if len(fields) != 2 or fields[0] in result:
            raise ValueError("invalid or duplicate parameter on line %d" % number)
        result[fields[0]] = float(fields[1])
    if wanted - result.keys():
        raise ValueError("missing parameters: " + ", ".join(sorted(wanted - result.keys())))
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("parameters must be finite")
    if result["ComovingIntegrationOn"] != 0:
        raise ValueError("this benchmark requires ComovingIntegrationOn=0")
    code_time_in_gyr(result)
    return result


def code_time_in_gyr(parameters):
    length = parameters["UnitLength_in_cm"]
    velocity = parameters["UnitVelocity_in_cm_per_s"]
    if not (math.isfinite(length) and math.isfinite(velocity) and length > 0 and velocity > 0):
        raise ValueError("length and velocity units must be finite and positive")
    return length / velocity / SECONDS_PER_GYR


def analytical_rate_per_gyr(particles, density, cross_section, sigma_1d):
    """Events/Gyr for N, rho [Msun/kpc^3], sigma/m [cm^2/g], sigma_v [km/s]."""
    values = (particles, density, cross_section, sigma_1d)
    if not all(math.isfinite(x) and x > 0 for x in values) or int(particles) != particles:
        raise ValueError("benchmark parameters must be positive; particles must be an integer")
    rho_cgs = density * GRAMS_PER_MSUN / CM_PER_KPC**3
    mean_relative_speed = 4.0 / math.sqrt(math.pi) * sigma_1d * 1.0e5
    # The factor 1/2 counts collisions, rather than both participants.
    return 0.5 * particles * rho_cgs * cross_section * mean_relative_speed * SECONDS_PER_GYR


def compare_rows(rows, parameters, time_unit, rate_per_gyr, count_start_time=None, initial_count=0.0):
    """Yield (elapsed_Gyr, measured_events, analytical_events, ratio).

    count_start_time is in the selected input time unit; by default it is the
    parameter file's TimeBegin converted to that unit. initial_count is the
    cumulative count at that origin (useful for a window from a restarted run).
    """
    if time_unit not in ("code", "gyr"):
        raise ValueError("time_unit must be 'code' or 'gyr'")
    unit_gyr = code_time_in_gyr(parameters)
    conversion = unit_gyr if time_unit == "code" else 1.0
    origin = (parameters["TimeBegin"] * unit_gyr / conversion
              if count_start_time is None else count_start_time)
    if not all(math.isfinite(x) for x in (origin, initial_count, rate_per_gyr)):
        raise ValueError("origin, initial count and rate must be finite")
    if initial_count < 0 or rate_per_gyr <= 0:
        raise ValueError("initial count must be nonnegative and rate must be positive")
    previous_time, previous_count = origin, initial_count
    for time, count in rows:
        if not (math.isfinite(time) and math.isfinite(count)):
            raise ValueError("input times and counts must be finite")
        if time < previous_time or count < previous_count:
            raise ValueError("times and cumulative counts must not decrease or precede the origin")
        elapsed = (time - origin) * conversion
        measured = count - initial_count
        if elapsed == 0 and measured != 0:
            raise ValueError("nonzero count at zero exposure; check count origin and time alignment")
        predicted = rate_per_gyr * elapsed
        yield elapsed, measured, predicted, measured / predicted if predicted else math.nan
        previous_time, previous_count = time, count


def read_counts(path):
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        fields = line.split("#", 1)[0].split("%", 1)[0].split()
        if not fields:
            continue
        if len(fields) != 2:
            raise ValueError("counts line %d must contain exactly time and cumulative events" % number)
        rows.append(tuple(map(float, fields)))
    if not rows:
        raise ValueError("counts file is empty")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    parser.add_argument("--parameters", required=True, type=Path, help="actual run parameter file")
    parser.add_argument("--time-unit", required=True, choices=("code", "gyr"), help="unit of the input time column")
    parser.add_argument("--particles", required=True, type=int)
    parser.add_argument("--density-msun-kpc3", required=True, type=float)
    parser.add_argument("--cross-section-cm2-g", required=True, type=float)
    parser.add_argument("--sigma1d-km-s", required=True, type=float)
    parser.add_argument("--count-start-time", type=float, help="count origin in input time units; default: TimeBegin")
    parser.add_argument("--initial-count", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        parameters = read_parameters(args.parameters)
        unit = code_time_in_gyr(parameters)
        rate = analytical_rate_per_gyr(args.particles, args.density_msun_kpc3,
                                       args.cross_section_cm2_g, args.sigma1d_km_s)
        # Validate the complete input before emitting any output.
        result = list(compare_rows(read_counts(args.counts), parameters, args.time_unit,
                                   rate, args.count_start_time, args.initial_count))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print("1 code-time unit = %.12g Gyr; analytical rate = %.12g events/Gyr = %.12g events/code-time"
          % (unit, rate, rate * unit), file=sys.stderr)
    writer = csv.writer(sys.stdout)
    writer.writerow(("elapsed_gyr", "measured_events", "analytical_events", "ratio"))
    writer.writerows(result)


if __name__ == "__main__":
    main()
