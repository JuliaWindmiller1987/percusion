import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import xarray as xr
import warnings
from percusion.datasets import open_dataset

iwv_bins = np.arange(
    41, 64, 1
)  # corresponds to 5th to 95th percentile of HAMP IWV in the campaign

lon_min = -62
lon_max = -10
lat_min = -2
lat_max = 22

bco_coord = (13.164, -59.432)  # Barbados Cloud Observatory
cvao_coord = (16.848, -24.871)  # CVAO

campaign_start, campaign_end = "2024-08-11 11:59:00", "2024-09-28 20:02:00"

halo_plot_dic = {
    "color": "#ff8500",
    "alpha": 0.9,
    "linewidth": 1.5,
    "label": "HALO track",
    "zorder": 2,
}

segment_kind_dic = {
    "circle": {
        "color": "#F2935C47",
        "alpha": 0.2,
        "label": r"Circle with $\omega$",
        "compound": {
            "kind": "atr_coordination",
            "color": "#AA7339",
            "alpha": 0.5,
            "label": r"ATR circle with $\omega$",
        },
    },
}
event_kinds_dic = {
    "ec_underpass": {
        "marker": "x",
        "s": 100,
        "color": "#9900FF",
        "label": "EC underpass",
    },
    "meteor_overpass": {
        "marker": "x",
        "s": 100,
        "color": "#ff0054",
        "label": "METEOR overpass",
    },
}


def get_sonde_serial_ids(ds, circle_id):
    idx = int(ds.sondes_per_circle.cumsum(dim="circle_id").sel(circle_id=circle_id))
    nb_sondes_in_circle = ds.sondes_per_circle.sel(circle_id=circle_id).values
    return ds.vaisala_serial_id.isel(sonde=slice(idx - nb_sondes_in_circle, idx)).values


from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter


def base_map(
    lon_min=lon_min,
    lon_max=lon_max,
    lat_min=lat_min,
    lat_max=lat_max,
    size=8,
    aspect=16 / 9,
    coastline_kwargs=None,
    fontsize=None,
    ax=None,
):
    map_extent = [lon_min, lon_max, lat_min, lat_max]

    if ax is None:
        fig, ax = plt.subplots(
            figsize=(size * aspect, size),
            subplot_kw={"projection": ccrs.PlateCarree()},
        )
    else:
        fig = ax.figure

        if not isinstance(ax.projection, ccrs.PlateCarree):
            warnings.warn(
                f"Expected a PlateCarree projection, got {ax.projection!r}",
                UserWarning,
            )

    ax.set_extent(map_extent, crs=ccrs.PlateCarree())

    default_coast = {"color": "white", "alpha": 1.0}
    default_coast.update(coastline_kwargs or {})
    ax.coastlines(**default_coast)

    # real ticks instead of gridliner labels, so that axis labels are shown
    ax.set_xticks(range(-60, -10, 10), crs=ccrs.PlateCarree())
    ax.set_yticks(range(0, 25, 5), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    if fontsize is not None:
        ax.tick_params(labelsize=fontsize)
    ax.set_xlabel("longitude", fontsize=fontsize)
    ax.set_ylabel("latitude", fontsize=fontsize)

    return fig, ax


def list_of_kinds(list_of_dicts):

    lists_of_kinds = [
        dict["kinds"] if isinstance(dict["kinds"], (list)) else [dict["kinds"]]
        for dict in list_of_dicts
    ]
    kinds = [i for list_of_kinds in lists_of_kinds for i in list_of_kinds]

    return list(set(kinds))


def get_halo_position(freq="1s"):
    """Return the HALO position at a given time frequency."""

    dic_rename = {
        "IRS_LON": "lon",
        "IRS_LAT": "lat",
        "TIME": "time",
        "HP": "pressure_altitude_m",
    }

    ds_bahamas = open_dataset("bahamas")
    ds_bahamas = ds_bahamas[list(dic_rename)]
    ds_bahamas = ds_bahamas.rename(dic_rename)

    return ds_bahamas.resample(time=freq).mean().load()


def kinds2color(kinds):
    if "circle" and "atr_coordination" in kinds:
        return "#e9c46a"
    elif "circle" in kinds:
        return "#2ec4b6"
    elif "ec_track" in kinds:
        return "#f4a261"
    return "#e76f51"
