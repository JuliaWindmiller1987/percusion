# %%

from orcestra import get_flight_segments
import xarray as xr
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.ticker import MultipleLocator

import easygems.healpix as egh
import seaborn as sns
import cartopy.crs as ccrs

import importlib
import percusion
import percusion.utils
from pathlib import Path

importlib.reload(percusion.utils)
from percusion.utils import base_map, kinds2color, get_halo_position
from percusion.datasets import open_dataset

PROJECT_ROOT = Path(percusion.__file__).resolve().parents[2]

# %%

flights = get_flight_segments()["HALO"]
flight_id = "HALO-20240903a"
flight = flights[flight_id]

flight_start, flight_end = flight["takeoff"], flight["landing"]
flight_date = flight["date"]

segment_for_plot = [s for s in flight["segments"] if s["name"] == "circle_mid"][0]
segment_start = np.datetime64(segment_for_plot["start"])
segment_end = np.datetime64(segment_for_plot["end"])

# %%
# BAHAMAS dataset
tracks = get_halo_position().sel(time=slice(flight_start, flight_end))

# %%
# BACARDI dataset
ds_bacardi = (
    open_dataset("bacardi").sel(time=slice(segment_start, segment_end)).compute()
)

F_net_solar = ds_bacardi.F_down_solar - ds_bacardi.F_up_solar
F_net_tir = ds_bacardi.F_down_terrestrial - ds_bacardi.F_up_terrestrial

# %%
# HAMP dataset
ds_hamp_radar_flight = open_dataset("hamp_radar").sel(
    time=slice(flight_start, flight_end)
)

# %%
# WALES dataset

ds_wales_wv = open_dataset("wales_wv").sel(time=slice(flight_start, flight_end))
ds_wales_wv = ds_wales_wv.where(ds_wales_wv.wv_flags == 0)

k_B = 1.380649e-23  # J/K

T = ds_wales_wv["airtemperature"]  # K
n_v = ds_wales_wv["wv"]  # molecules/m^3

e = n_v * k_B * T  # Pa

es = 611.2 * np.exp(
    17.67 * (T - 273.15) / (T - 29.65)
)  # Bolton formula for saturation vapor pressure over liquid water, in Pa

ds_wales_wv["RH"] = 100 * e / es

# %%
# LAM dataset
lam_time = f"{flight_date} 15:20"

ds_lam_sel = open_dataset("lam")["rsut"].sel(time=lam_time, method="nearest")
ds_lam_sel = ds_lam_sel.compute()
print(ds_lam_sel.time.values, lam_time)

# %%
# Dropsonde data
sondes_ds = open_dataset("dropsondes").swap_dims({"circle": "circle_id"})
sondes_ds = sondes_ds.assign_coords(altitude=sondes_ds.altitude / 1e3)
circles_flight_day = sondes_ds.sel(circle_time=flight_date)

# %%

fig = plt.figure(figsize=(12, 12))

gs = fig.add_gridspec(
    3, 2, height_ratios=[1.5, 1, 0.6], width_ratios=[4, 1], hspace=0.32, wspace=0.4
)

ax_lam = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
ax_ds = fig.add_subplot(gs[0, 1])
ax_hamp = fig.add_subplot(gs[1, :])
ax_bacardi = fig.add_subplot(gs[2, :], sharex=ax_hamp)

base_map(coastline_kwargs={"color": "w"}, ax=ax_lam)

right_edge = 0.90
pos_b = ax_hamp.get_position()
map_width = right_edge - 0.075 - pos_b.x0

# height that fills this width without distorting the map
lon0, lon1, lat0, lat1 = ax_lam.get_extent()
fig_w, fig_h = fig.get_size_inches()
map_height = map_width * (fig_w / fig_h) * (lat1 - lat0) / (lon1 - lon0)

ax_lam.set_position([pos_b.x0, pos_b.y1 + 0.06, map_width, map_height])

im = egh.healpix_show(ds_lam_sel, ax=ax_lam, alpha=1.0, cmap="Greys_r")

ax_lam.apply_aspect()
pos = ax_lam.get_position()


cbar_width = 0.01
cax_lam = fig.add_axes([pos.x1 + 0.015, pos.y0, cbar_width, pos.height])

cb_lam = fig.colorbar(
    im,
    cax=cax_lam,
    orientation="vertical",
    label=r"outgoing shortwave radiation / W m$^{-2}$",
)

for s in flight["segments"]:
    t = slice(s["start"], s["end"])

    if "circle" in s["name"]:
        zorder = 10
    else:
        zorder = 5

    linestyle = "-"

    if s["name"] in ["circle_south", "circle_north"]:
        linestyle = (0, (1, 0.8))

    ax_lam.plot(
        tracks.lon.sel(time=t),
        tracks.lat.sel(time=t),
        c=kinds2color(s["kinds"]),
        linestyle=linestyle,
        linewidth=3.0,
        zorder=zorder,
    )  # , label=s["name"])

for k in ["circle", "straight_leg", "ec_track", "atr_coordination"]:
    ax_lam.plot([], [], color=kinds2color(k), label=k)


ax_lam.spines[["right", "top"]].set_visible(False)
ax_lam.set_title(flight_id)
ax_lam.legend(
    loc="upper left",
    ncol=1,
    frameon=True,
    edgecolor="k",
    labelcolor="white",
    fontsize=9,
    facecolor="k",
    framealpha=0.5,
)

cmap_wales = plt.get_cmap("Blues").copy()
cmap_wales.set_under((1, 1, 1, 0))  # transparent

ds_wales_sel_segment = ds_wales_wv.sel(time=slice(segment_start, segment_end))
ds_wales_sel_segment = ds_wales_sel_segment.assign_coords(
    altitude=ds_wales_sel_segment.altitude / 1e3
)
im_wales = ds_wales_sel_segment["RH"].plot(
    alpha=0.9,
    x="time",
    levels=np.arange(0, 81, 3),
    ax=ax_hamp,
    cmap=cmap_wales,
    add_colorbar=False,
    rasterized=True,
)

ds_hamp_sel_segment = ds_hamp_radar_flight.sel(time=slice(segment_start, segment_end))

cmap = plt.get_cmap("pink_r").copy()
cmap.set_under((1, 1, 1, 0))  # transparent

reflectivity_segment = ds_hamp_sel_segment["radar_reflectivity"]
reflectivity_segment = reflectivity_segment.assign_coords(
    altitude=reflectivity_segment.altitude / 1e3
)

im_hamp = reflectivity_segment.plot(
    y="altitude",
    ax=ax_hamp,
    cmap=cmap,
    norm=colors.LogNorm(vmin=1e-5, vmax=1e5),
    add_colorbar=False,
    rasterized=True,
)

ax_hamp.set_ylabel("height / km")

p = ax_bacardi.get_position()
ax_bacardi.set_position([p.x0, p.y0 - 0.02, p.width, p.height])

for ax in (ax_hamp, ax_bacardi):
    p = ax.get_position()
    ax.set_position([p.x0, p.y0, p.width * 0.74, p.height])
pos = ax_hamp.get_position()

ax_ds.set_position([pos.x1 + 0.07, pos.y0, ax_ds.get_position().width, pos.height])

cbar_height = 0.012
cbar_gap = 0.04
cbar_len = (pos.width - cbar_gap) / 2
cbar_y = pos.y0 - 0.01 - cbar_height

cax_wv = fig.add_axes([pos.x0, cbar_y, cbar_len, cbar_height])
cax_wales = fig.add_axes([pos.x0 + cbar_len + cbar_gap, cbar_y, cbar_len, cbar_height])

cb = fig.colorbar(
    im_hamp,
    cax=cax_wv,
    orientation="horizontal",
    label=r"$Z_e$ / mm$^6$ m$^{-3}$",
)

cb_wales = fig.colorbar(
    im_wales,
    cax=cax_wales,
    orientation="horizontal",
    label=r"RH / %",
)

ax_hamp.set_ylim(ymin=0, ymax=13.5)

circles_flight_day.sel(circle_id=segment_for_plot["segment_id"]).wvel.plot(
    y="altitude", ax=ax_ds, label="Vertical velocity", color=kinds2color("circle")
)

ax_ds.axvline(0, color="k", linestyle=":", linewidth=1, zorder=0)

ax_ds.set_xlabel("vertical velocity / m s$^{-1}$")
ax_ds.set_ylabel("height / km")
ax_ds.set_title("")
ax_ds.set_ylim(ymin=0, ymax=13.5)
ax_ds.set_xlim(xmin=-0.075, xmax=0.075)

cwv_circle_in_segment = circles_flight_day.sel(
    circle_id=segment_for_plot["segment_id"]
).iwv_mean.values

print(f"Mean IWV in circle segment: {cwv_circle_in_segment:.2f} kg/m^2")


F_net_solar.plot.line(x="time", color="#4477AA", label="solar", ax=ax_bacardi)
F_net_tir.plot.line(x="time", color="#EE6677", label="TIR", ax=ax_bacardi)

ax_bacardi.fill_between(
    ds_bacardi.time.values,
    0,
    1,
    where=(ds_bacardi.cloud_flag == 1).values,
    transform=ax_bacardi.get_xaxis_transform(),
    color="k",
    alpha=0.1,
    linewidth=0,
    label="cloud above HALO",
)


ax_bacardi.set_ylabel(r"$F_\mathrm{net}$ / W m$^{-2}$")

ax_bacardi.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
ax_bacardi.set_xlim(segment_start, segment_end)

ax_bacardi.set_ylim(-300, 1150)
ax_bacardi.yaxis.set_major_locator(MultipleLocator(250))

ax_hamp.tick_params(labelbottom=False)
ax_hamp.set_xlabel("")
ax_hamp.xaxis.get_offset_text().set_visible(False)
ax_bacardi.set_xlabel("time / UTC")
ax_hamp.set_title("")  # removes xarray's automatic titles
ax_bacardi.set_title("")

sns.despine()

for ax, label, x in zip(
    [ax_lam, ax_hamp, ax_ds, ax_bacardi],
    ["a)", "b)", "c)", "d)"],
    [-0.03, -0.05, -0.3, -0.05],
):
    ax.set_title(label, loc="left", x=x, fontweight="bold")

plt.savefig(
    f"{PROJECT_ROOT}/figures/figures_itcz_deep_convection.pdf",
    bbox_inches="tight",
    dpi=300,
)

# %%
