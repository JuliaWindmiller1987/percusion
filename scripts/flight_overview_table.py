# %%
from orcestra import get_flight_segments
import importlib
import percusion.utils

importlib.reload(percusion.utils)
from percusion.utils import list_of_kinds, get_halo_position
import pandas as pd
import numpy as np
import xarray as xr
import copy
import re

# %%
import percusion
from percusion.datasets import open_dataset
from pathlib import Path

PROJECT_ROOT = Path(percusion.__file__).resolve().parents[2]

# %%
abbreviations = {
    "bco_overpass": "BCO",
    "cvao_overpass": "CVAO",
    "ec_underpass": "EC",
    "meteor_overpass": "METEOR",
    "meteor_coordination": "METEOR",
    "pace_underpass": "PACE",
    "atr_coordination": "ATR",
    "circle": " ",
}


def return_as_list(x):
    kinds_list = []
    for item in x:
        kinds_list += (
            item["kinds"] if isinstance(item["kinds"], (list)) else [item["kinds"]]
        )
    return kinds_list


def abbreviate_kinds(kinds):
    return [abbreviations[k] if k in abbreviations else k for k in kinds]


def count_events(x, num_long_enough_on_track=0):
    list_counted = []
    for item in set(x):
        count = x.count(item)
        if count > 1:
            item_counted = f"{item} ({count})" if item != " " else f"{count}"
        else:
            if item == "EC":
                item_counted = f"{item}$^{{{num_long_enough_on_track}}}$"
            else:
                item_counted = item

        list_counted.append(item_counted)
    return sorted(list_counted)


def specified_events(flight_info, specified_kinds):
    list_of_spec_kinds = []
    for e in flight_info["events"]:
        if e in specified_kinds:
            list_of_spec_kinds.append(e)

    for s in flight_info["segments"]:
        if s in specified_kinds:
            list_of_spec_kinds.append(s)
    return list_of_spec_kinds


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


def count_all_occurrences(flights, specified_kinds):
    all_occurrences = []
    for flight_id, flight_info in flights.items():
        all_occurrences.extend(specified_events(flight_info, specified_kinds))

    return count_events(abbreviate_kinds(all_occurrences))


import re

pattern_overpass = re.compile(r"including .*METEOR overpass")

dic_coordination_platform_to_kind = {
    "ATR": "atr_coordination",
    "BCO": "bco_overpass",
    "CVAO": "cvao_overpass",
    "EC": "ec_underpass",
    "PACE": "pace_underpass",
}


def count_coordination_events(flight_info, coordination_platform):

    if coordination_platform == "METEOR":
        return count_meteor_coordination_events(flight_info)[0]

    else:
        coordination_kind = dic_coordination_platform_to_kind[coordination_platform]

        num_coordination = 0
        for seg in flight_info["segments"]:
            if coordination_kind in seg["kinds"]:
                num_coordination += 1
        for ev in flight_info["events"]:
            if coordination_kind in ev["kinds"]:
                num_coordination += 1
        return num_coordination


def count_meteor_coordination_events(flight_info):

    num_coordination = 0
    num_meteor_circles = 0
    num_meteor_overpasses = 0

    for seg in flight_info["segments"]:
        if {"circle", "meteor_coordination"} <= set(seg["kinds"]):
            num_meteor_circles += 1
            if any(pattern_overpass.search(remark) for remark in seg["remarks"]):
                print("Skip to avoid double counting METEOR overpass.")
            else:
                num_coordination += 1

    for ev in flight_info["events"]:
        if {"meteor_overpass"} <= set(ev["kinds"]):
            num_meteor_overpasses += 1
            num_coordination += 1

    return num_coordination, num_meteor_circles, num_meteor_overpasses


# %%

flights = get_flight_segments()["HALO"]
halo_position = get_halo_position()
dropsondes = open_dataset("dropsondes")

# %%

flights.pop("HALO-20240809b", None)
flights.pop("HALO-20240929a", None)
flight_ids = list(flights.keys())

flights_ds_circles = copy.deepcopy(flights)

circle_dic = {}

for flight_id, flight_info in flights_ds_circles.items():

    num_circles = 0
    num_circles_with_vertical_motion = 0
    num_circles_without_dropsonde_data = 0

    for i_seg, seg in enumerate(flight_info["segments"]):
        if "circle" in seg["kinds"]:
            num_circles += 1
            if seg["segment_id"] in dropsondes.circle_id.values:

                num_nan_wvel = np.sum(
                    np.isnan(
                        dropsondes.where(
                            dropsondes.circle_id == seg["segment_id"], drop=True
                        ).wvel.values[0]
                    )
                )

                if num_nan_wvel / dropsondes.altitude.size == 1.0:
                    print(
                        f"Flight {flight_id} has circle segment {seg['segment_id']} with no vertical motion data in dropsonde dataset."
                    )

                else:
                    flights_ds_circles[flight_id]["segments"][i_seg]["kinds"] = seg[
                        "kinds"
                    ] + ["omega_c"]
                    num_circles_with_vertical_motion += 1

            else:
                print(
                    f"Flight {flight_id} has circle segment {seg['segment_id']} not in dropsonde dataset."
                )
                print(f"Segment name: {seg['name']}, Remarks: {seg['remarks']}")
                num_circles_without_dropsonde_data += 1

            circle_dic[flight_id] = {
                "num_circles": num_circles,
                "num_circles_with_vertical_motion": num_circles_with_vertical_motion,
                "num_circles_without_dropsonde_data": num_circles_without_dropsonde_data,
            }

# %%

df = pd.DataFrame.from_dict(circle_dic, orient="index")
df.sum()
# flights = flights_ds_circles
# %%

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

coordination_kinds = ["atr_coordination"] + [
    k for k in list_of_kinds(events) if k not in "meteor_overpass"
]


# %%

campaign_start = flights[flight_ids[0]]["takeoff"]
campaign_end = flights[flight_ids[-1]]["landing"]
halo_position = halo_position.sel(time=slice(campaign_start, campaign_end))

# %% EarthCARE underpasses with flight segments

ec_underpasses = [
    (e["flight_id"], e["time"]) for e in events if "ec_underpass" in e["kinds"]
]
ec_segments = [
    (s["flight_id"], s["start"], s["end"]) for s in segments if "ec_track" in s["kinds"]
]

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

on_earthcare_plan_min = np.timedelta64(10, "m")
dic_flight_long_enough_on_track = {
    flight_id: (t - s >= on_earthcare_plan_min, e - t >= on_earthcare_plan_min)
    for flight_id, t, (s, e) in underpass_with_segment
}

num_long_enough_on_both_sides = sum(
    all(dic_flight_long_enough_on_track[flight_id])
    for flight_id, t, (s, e) in underpass_with_segment
)

num_long_enough_on_one_side = sum(
    any(dic_flight_long_enough_on_track[flight_id])
    for flight_id, t, (s, e) in underpass_with_segment
)

print(
    f"Number of EarthCARE underpasses with flight segments at least {on_earthcare_plan_min} on both sides: {num_long_enough_on_both_sides}"
)
print(
    f"Number of EarthCARE underpasses with flight segments at least {on_earthcare_plan_min} on one side: {num_long_enough_on_one_side}"
)

# %%

coordination_dict = {}

for flight_id, flight_info in flights.items():
    coordination_dict[flight_id] = {}
    coordination_array = []

    for coordination_platform in list(dic_coordination_platform_to_kind.keys()) + [
        "METEOR"
    ]:

        count = count_coordination_events(flight_info, coordination_platform)

        if count == 1:
            if coordination_platform == "EC":
                on_ec_count = sum(dic_flight_long_enough_on_track[flight_id])
                coordination_array.append(
                    f"{coordination_platform}$^{{{on_ec_count}}}$, "
                )
            else:
                coordination_array.append(f"{coordination_platform}, ")
        elif count > 1:
            coordination_array.append(f"{coordination_platform} ({count}), ")

    coordination_dict[flight_id] = "".join(coordination_array).rstrip(", ")


# %%
# Extract flight dates from metadata
flight_data = []


def url_string(flight_id):
    return f"\\href{{https://orcestra-campaign.org/reports/{flight_id}.html}}{{{flight_id}}}"


duration_list = []

for flight_id, flight_info in flights.items():

    print(flight_id)

    date_obj = pd.to_datetime(flight_info.get("date"))

    month = date_obj.month
    day = date_obj.day

    takeoff_time = flight_info.get("takeoff")
    landing_time = flight_info.get("landing")
    flight_duration = landing_time.replace(
        second=0, microsecond=0
    ) - takeoff_time.replace(second=0, microsecond=0)
    duration_min = int(flight_duration.total_seconds() // 60)

    duration_list.append(duration_min)

    start_and_end_locations, error_msg = get_takeoff_landing_location(
        flight_info, halo_position
    )

    if error_msg not in [None, ""]:
        print(f"Warning for flight {flight_id}: {error_msg}")

    n_circles = circle_dic[flight_id]["num_circles"]
    n_ds_circles = circle_dic[flight_id]["num_circles_with_vertical_motion"]

    if flight_id in dic_flight_long_enough_on_track.keys():
        num_long_enough_on_track = sum(dic_flight_long_enough_on_track[flight_id])
    else:
        num_long_enough_on_track = 0

    flight_data.append(
        {
            "Flight ID": (
                url_string(flight_id)
                if flight_id not in ["HALO-20240822a"]
                else flight_id
            ),
            "Date": f"{month:02d}-{day:02d}",
            "Take-off": f"{takeoff_time.strftime("%H:%M")} ({start_and_end_locations['takeoff']})",
            "Landing": f"{landing_time.strftime("%H:%M")} ({start_and_end_locations['landing']})",
            "Duration": f"{duration_min // 60}:{duration_min % 60:02d}",
            "Coordination": coordination_dict[flight_id],
            "Circles": f"{n_circles} ({n_ds_circles})",
        }
    )


print(
    f"Median flight duration: {np.median(duration_list) // 60:.0f}:{int(np.median(duration_list) % 60):02d}"
)

# Create DataFrame
df = pd.DataFrame(flight_data)


caption = (
    "Overview of HALO flights during the campaign. "
    "Dates are given as month-day (MM-DD) in 2024. "
    "Takeoff and landing times are in UTC (HH:MM), with the airport in brackets "
    "(SAL: Sal, Cabo Verde; BB: Barbados), and durations are in hours and minutes (h:min). "
    "The \\textit{Coordination} column lists the platforms coordinated with during each flight. "
    "Numbers in brackets indicate repeated coordination events with the same platform. "
    "For METEOR, each overpass and each circle around the ship counts as one coordination event, but "
    "an overpass happening on or very close to a circle track does not count as a separate event. "
    "For EarthCARE (EC), the superscript indicates how long HALO flew (at constant altitude) along the EarthCARE track "
    "around the overpass: 2 if it did so for at least ten minutes both before and after the "
    "overpass, 1 if only on one side, and 0 otherwise. "
    "The \\textit{Circles} column shows how many circles were flown during the flight. "
    "The number of circles for which vertical motion was calculated is given in brackets."
    "#TODO: Add coordination with CELLO / the King Air"
)

# Convert to LaTeX table
latex_table = df.to_latex(index=False, caption=caption, label="tab:flights")
latex_table = latex_table.replace(r"\toprule", "")
latex_table = latex_table.replace(r"\bottomrule", "")
latex_table = latex_table.replace(r"\midrule", "")
print(latex_table)

with open(PROJECT_ROOT / "tables" / "flight_overview_table.tex", "w") as f:
    f.write(latex_table)
# %%
