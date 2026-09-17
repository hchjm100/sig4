#!/usr/bin/env python3
"""Extract cumulative SIDM events at completed synchronization boundaries.

For the non-comoving homogeneous benchmark with synchronized particle steps.
Times are converted using the actual run parameter file. Counts generated after
a Sync-Point belong to the upcoming step and are recorded at the next boundary.
Optional sampling retains actual boundary times, never nominal bin labels.
"""

import argparse
import math
from pathlib import Path
import re
import sys

from analyze_sidm_scattering import code_time_in_gyr, read_parameters

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
TIME = re.compile(r"Sync-Point\s+\d+,\s+Time:\s*(" + NUMBER + r")\s*,")
SCATTER = re.compile(r"SIDM: whole step, total scattering number:\s*(\d+)")
PARTICLES = re.compile(r"READIC: Total number of particles\s*:\s*(\d+)")
ACTIVE = re.compile(r"Nsync-grv:\s*(\d+)")


def completed_counts(lines, time_unit_gyr):
    """Return [(time_Gyr, cumulative_events)], and events lacking a closing sync.

    Reject identifiable individual-timestep logs: in this benchmark every
    synchronization boundary must include all particles. No exposure is inferred
    from a trailing count without a subsequent synchronization boundary.
    """
    if not math.isfinite(time_unit_gyr) or time_unit_gyr <= 0:
        raise ValueError("time unit must be finite and positive")
    records = []
    cumulative = pending = 0
    total_particles = None
    for line in lines:
        match = PARTICLES.search(line)
        if match:
            total_particles = int(match[1])
        match = TIME.search(line)
        if match:
            active = ACTIVE.search(line)
            if total_particles is None or active is None:
                raise ValueError("full log with READIC particle total and Nsync-grv is required")
            if int(active[1]) != total_particles:
                raise ValueError("individual particle timesteps require explicit per-particle exposure accounting")
            time = float(match[1]) * time_unit_gyr
            if not math.isfinite(time) or (records and time <= records[-1][0]):
                raise ValueError("sync times must be finite and strictly increasing; process restarted segments separately")
            cumulative += pending
            pending = 0
            records.append((time, cumulative))
        match = SCATTER.search(line)
        if match:
            if not records:
                raise ValueError("scattering count precedes the first synchronization boundary")
            pending += int(match[1])
    if not records:
        raise ValueError("no synchronization boundaries found")
    return records, pending


def sample_boundaries(records, binsize=None):
    """Keep the first actual boundary crossing each requested interval and end."""
    if binsize is None:
        return records
    if not math.isfinite(binsize) or binsize <= 0:
        raise ValueError("binsize must be finite and positive")
    selected = [records[0]]
    origin, next_bin = records[0][0], 1
    for record in records[1:]:
        crossed = math.floor((record[0] - origin) / binsize)
        if crossed >= next_bin:
            selected.append(record)
            next_bin = crossed + 1
    if selected[-1] != records[-1]:
        selected.append(records[-1])
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parameters", required=True, type=Path)
    parser.add_argument("--binsize", type=float, help="optional sampling interval in physical Gyr; actual boundary times are retained")
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() in (args.input.resolve(), args.parameters.resolve()):
            raise ValueError("output must differ from the log and parameter file")
        parameters = read_parameters(args.parameters)
        unit = code_time_in_gyr(parameters)
        with args.input.open() as stream:
            records, pending = completed_counts(stream, unit)
        selected = sample_boundaries(records, args.binsize)
        with args.output.open("w") as stream:
            stream.write("# time[Gyr] cumulative_events; actual completed sync boundaries\n")
            stream.write("# code_time_unit_Gyr=%.15g; counts generated after a sync close at the next sync\n" % unit)
            for time, count in selected:
                stream.write("%.12g %d\n" % (time, count))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("Wrote %d boundaries; final time=%.12g Gyr, cumulative events=%d"
          % (len(selected), selected[-1][0], selected[-1][1]), file=sys.stderr)
    if pending:
        print("%d trailing events omitted: their closing synchronization boundary is absent from the log."
              % pending, file=sys.stderr)


if __name__ == "__main__":
    main()
