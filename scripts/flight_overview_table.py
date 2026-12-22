# %%
import re
from pathlib import Path

import numpy as np
import pandas as pd
from orcestra import get_flight_segments

import percusion
from percusion.datasets import open_dataset
from percusion.utils import get_halo_position

PROJECT_ROOT = Path(percusion.__file__).resolve().parents[2]

# Platforms counted directly from YAML kinds; METEOR is handled separately.
PLATFORM_TO_KIND = {
    "ATR": "atr_coordination",
    "BCO": "bco_overpass",
    "CVAO": "cvao_overpass",
    "EC": "ec_underpass",
    "PACE": "pace_underpass",
}
# Coordination with the INCAS King Air (KA) is not in the flight segmentation;
KING_AIR_FLIGHTS = {
    "HALO-20240822a",
    "HALO-20240827a",
    "HALO-20240831a",
    "HALO-20240903a",
}
PATTERN_METEOR_OVERPASS = re.compile(r"including .*METEOR overpass")
MIN_ON_EC_TRACK = np.timedelta64(10, "m")


# %% Helper functions


def count_meteor_coordination_events(flight_info):
    """Count METEOR overpasses plus METEOR circles that do not already contain an overpass."""
    num_coordination = 0
    num_meteor_circles = 0
    num_meteor_overpasses = 0

    for seg in flight_info["segments"]:
        if {"circle", "meteor_coordination"} <= set(seg["kinds"]):
            num_meteor_circles += 1
            if any(PATTERN_METEOR_OVERPASS.search(r) for r in seg["remarks"]):
                print(
                    f"{seg['segment_id']}: skipped to avoid double counting METEOR overpass."
                )
            else:
                num_coordination += 1

    for ev in flight_info["events"]:
        if "meteor_overpass" in ev["kinds"]:
            num_meteor_overpasses += 1
            num_coordination += 1

    return num_coordination, num_meteor_circles, num_meteor_overpasses


def count_coordination_events(flight_info, platform):
    if platform == "METEOR":
        return count_meteor_coordination_events(flight_info)[0]

    kind = PLATFORM_TO_KIND[platform]
    return sum(
        kind in item["kinds"]
        for item in flight_info["segments"] + flight_info["events"]
    )


def get_takeoff_landing_location(
    flight_info, ds, flight_id=None, window=pd.Timedelta(hours=1)
):
    """Return the take-off and landing airport (SAL or BB) for one flight.

    Uses the mean HALO longitude in the first/last hour of the flight. If BAHAMAS
    has no valid data in that window, falls back to the first/last valid data point
    of the flight.
    """
    takeoff, landing = flight_info["takeoff"], flight_info["landing"]
    flight_lon = ds.lon.sel(time=slice(takeoff, landing)).dropna("time")
    error_msg = None
    dict_of_locations = {}
    for s in ["takeoff", "landing"]:
        time_slice = (
            slice(takeoff, takeoff + window)
            if s == "takeoff"
            else slice(landing - window, landing)
        )
        lon = ds.lon.sel(time=time_slice).dropna("time")

        if lon.size == 0:
            if flight_lon.size == 0:
                print(f"{flight_id}: no valid BAHAMAS data for the whole flight.")
                dict_of_locations[s] = None
                continue

            phase, which = ("beginning", "first") if s == "takeoff" else ("end", "last")
            lon = flight_lon.isel(time=[0 if s == "takeoff" else -1])
            t_fallback = pd.Timestamp(lon.time.values[0])
            error_msg = f"Problem with BAHAMAS at the {phase} of the flight ({which} available data point at {t_fallback:%H:%M} UTC)."

        mean_lon = float(lon.mean())
        dict_of_locations[s] = "SAL" if mean_lon > -30 else "BB"

    return dict_of_locations, error_msg


def url_string(flight_id):
    return f"\\href{{https://orcestra-campaign.org/reports/{flight_id}.html}}{{{flight_id}}}"


# %% Load data

flights = get_flight_segments()["HALO"]
dropsondes = open_dataset("dropsondes")

# Transfer flights are not part of the table
flights.pop("HALO-20240809b", None)
flights.pop("HALO-20240929a", None)
flight_ids = list(flights.keys())

campaign_start = flights[flight_ids[0]]["takeoff"]
campaign_end = flights[flight_ids[-1]]["landing"]
halo_position = get_halo_position().sel(time=slice(campaign_start, campaign_end))

# %% Circles and circles with vertical motion from dropsondes

circle_dic = {}

for flight_id, flight_info in flights.items():
    num_circles = 0
    num_circles_with_vertical_motion = 0
    num_circles_without_dropsonde_data = 0

    for seg in flight_info["segments"]:
        if "circle" not in seg["kinds"]:
            continue
        num_circles += 1

        if seg["segment_id"] not in dropsondes.circle_id.values:
            print(
                f"{flight_id}: circle {seg['segment_id']} ({seg['name']}) not in dropsonde dataset. Remarks: {seg['remarks']}"
            )
            num_circles_without_dropsonde_data += 1
            continue

        wvel = dropsondes.where(
            dropsondes.circle_id == seg["segment_id"], drop=True
        ).wvel.values[0]
        if np.isnan(wvel).all():
            print(
                f"{flight_id}: circle {seg['segment_id']} has no vertical motion data."
            )
        else:
            num_circles_with_vertical_motion += 1

    circle_dic[flight_id] = {
        "num_circles": num_circles,
        "num_circles_with_vertical_motion": num_circles_with_vertical_motion,
        "num_circles_without_dropsonde_data": num_circles_without_dropsonde_data,
    }

print(pd.DataFrame.from_dict(circle_dic, orient="index").sum())

# %% Time on EarthCARE track before/after each underpass

events = [
    {**e, "flight_id": flight_id}
    for flight_id, flight in flights.items()
    for e in flight["events"]
]
segments = [
    {**s, "flight_id": flight_id}
    for flight_id, flight in flights.items()
    for s in flight["segments"]
]

ec_underpasses = [
    (e["flight_id"], e["time"]) for e in events if "ec_underpass" in e["kinds"]
]
ec_segments = [
    (s["flight_id"], s["start"], s["end"]) for s in segments if "ec_track" in s["kinds"]
]

# Only the single ec_track segment containing the underpass is used
underpass_with_segment = [
    (
        flight_id,
        t,
        next(
            ((s, e) for fid, s, e in ec_segments if fid == flight_id and s <= t <= e),
            None,
        ),
    )
    for flight_id, t in ec_underpasses
]

# (enough time before, enough time after) per flight
long_enough_on_ec_track = {
    flight_id: (t - s >= MIN_ON_EC_TRACK, e - t >= MIN_ON_EC_TRACK)
    for flight_id, t, (s, e) in underpass_with_segment
}

print(
    f"EC underpasses with >= {MIN_ON_EC_TRACK} on both sides: {sum(all(v) for v in long_enough_on_ec_track.values())}"
)
print(
    f"EC underpasses with >= {MIN_ON_EC_TRACK} on at least one side: {sum(any(v) for v in long_enough_on_ec_track.values())}"
)

# %% Coordination column

coordination_dict = {}

for flight_id, flight_info in flights.items():
    entries = []
    for platform in list(PLATFORM_TO_KIND) + ["METEOR"]:
        count = count_coordination_events(flight_info, platform)
        if count == 1 and platform == "EC":
            entries.append(f"EC$^{{{sum(long_enough_on_ec_track[flight_id])}}}$")
        elif count == 1:
            entries.append(platform)
        elif count > 1:
            entries.append(f"{platform} ({count})")

    if flight_id in KING_AIR_FLIGHTS:
        entries.append("KA")
    entries.sort(key=lambda e: 0 if e.startswith("ATR") else 1 if e == "KA" else 2)

    coordination_dict[flight_id] = ", ".join(entries)

# %% Build table

flight_data = []
duration_list = []

for flight_id, flight_info in flights.items():
    date_obj = pd.to_datetime(flight_info["date"])
    takeoff_time = flight_info["takeoff"]
    landing_time = flight_info["landing"]

    flight_duration = landing_time.replace(
        second=0, microsecond=0
    ) - takeoff_time.replace(second=0, microsecond=0)
    duration_min = int(flight_duration.total_seconds() // 60)
    duration_list.append(duration_min)

    locations, error_msg = get_takeoff_landing_location(
        flight_info, halo_position, flight_id
    )
    if error_msg:
        print(f"Warning for flight {flight_id}: {error_msg}")

    flight_data.append(
        {
            # No flight report exists for HALO-20240822a
            "Flight ID": (
                flight_id if flight_id == "HALO-20240822a" else url_string(flight_id)
            ),
            "Date": f"{date_obj.month:02d}-{date_obj.day:02d}",
            "Take-off": f"{takeoff_time:%H:%M} ({locations['takeoff']})",
            "Landing": f"{landing_time:%H:%M} ({locations['landing']})",
            "Duration": f"{duration_min // 60}:{duration_min % 60:02d}",
            "Coordination": coordination_dict[flight_id],
            "Circles": f"{circle_dic[flight_id]['num_circles']} ({circle_dic[flight_id]['num_circles_with_vertical_motion']})",
        }
    )

median_duration = np.median(duration_list)
print(
    f"Median flight duration: {median_duration // 60:.0f}:{int(median_duration % 60):02d}"
)

df = pd.DataFrame(flight_data)

caption = (
    "Overview of HALO flights during the campaign. "
    "Dates are given as month-day (MM-DD) in 2024. "
    "Takeoff and landing times are in UTC (HH:MM), with the airport in brackets "
    "(SAL: Sal, Cabo Verde; BB: Barbados), and durations are in hours and minutes (h:min). "
    "The \\textit{Coordination} column lists the platforms coordinated with during each flight. "
    "Numbers in brackets indicate repeated coordination events with the same platform. "
    "Collocated flights with the INCAS King Air are indicated by KA. "
    "For METEOR, each overpass and each circle around the ship counts as one coordination event, but "
    "an overpass happening on or very close to a circle track does not count as a separate event. "
    "For EarthCARE (EC), the superscript indicates how long HALO flew (at constant altitude) along the EarthCARE track "
    "around the overpass: 2 if it did so for at least ten minutes both before and after the "
    "overpass, 1 if only on one side, and 0 otherwise. "
    "The \\textit{Circles} column shows how many circles were flown during the flight. "
    "The number of circles for which vertical motion was calculated is given in brackets."
)

# %% Write LaTeX table

latex_table = df.to_latex(index=False, caption=caption, label="tab:flights")
for rule in [r"\toprule", r"\midrule", r"\bottomrule"]:
    latex_table = latex_table.replace(rule, "")
print(latex_table)

with open(PROJECT_ROOT / "tables" / "flight_overview_table.tex", "w") as f:
    f.write(latex_table)

# %%
