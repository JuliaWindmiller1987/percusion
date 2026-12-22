# %%

from orcestra import get_flight_segments
import xarray as xr
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.colors as colors

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MultipleLocator

import easygems.healpix as egh
import seaborn as sns
import cartopy.crs as ccrs
import cmocean

import importlib
import percusion
import percusion.utils
from pathlib import Path

importlib.reload(percusion.utils)
from percusion.utils import base_map, get_halo_position
from percusion.datasets import open_dataset

PROJECT_ROOT = Path(percusion.__file__).resolve().parents[2]


# %%
flights = get_flight_segments()["HALO"]
flight_id = "HALO-20240822a"
flight = flights[flight_id]

flight_start, flight_end = flight["takeoff"], flight["landing"]
flight_date = flight["date"]

segment_for_plot = [s for s in flight["segments"] if s["name"] == "atr_circle"][0]
segment_start = np.datetime64(segment_for_plot["start"])
segment_end = np.datetime64(segment_for_plot["end"])

# %%
# BAHAMAS dataset
tracks = get_halo_position().sel(time=flight_date)

# %%
# Dropsonde data
sondes_ds = open_dataset("dropsondes").swap_dims({"circle": "circle_id"})
sondes_ds = sondes_ds.assign_coords(altitude=sondes_ds.altitude / 1e3)

circles_flight_day = sondes_ds.sel(circle_time=flight_date)
wvel_circle_sel = circles_flight_day.sel(circle_id=segment_for_plot["segment_id"]).wvel

# %%

# WALES dataset
ds_wales_no_wv = open_dataset("wales").sel(time=slice(flight_start, flight_end))
ds_wales_no_wv = ds_wales_no_wv.where(ds_wales_no_wv.bsrgl_flags == 0)

# %%
# HAMP dataset
ds_hamp_flight = open_dataset("hamp_radar").sel(time=slice(flight_start, flight_end))

ds_hamp_passiv_flight = open_dataset("hamp_radiometer").sel(
    time=slice(flight_start, flight_end)
)
ds_hamp_passiv_segment = ds_hamp_passiv_flight.sel(
    time=slice(segment_start, segment_end)
)

# %%
# VELOX dataset
bt = open_dataset("velox")["BT_2D"].sel(time=slice(segment_start, segment_end))
bt = bt.isel(y=(bt.sizes["y"] // 2))  # select the middle row
velox_bt_2d = bt.compute()

# %%
# LAM dataset
time = f"{flight_date} 16:00"
lam_ds = open_dataset("lam")["prw"].sel(time=time)
ds_lam_sel = lam_ds.compute()

# %%
# Vertical velocity in the lower to mid-tropsphere in the circle segment

wvel_circle_sel_lmt = wvel_circle_sel.sel(altitude=slice(1.5, 8))
wvel_circle_sel_lmt_max_alt = wvel_circle_sel_lmt.isel(
    altitude=wvel_circle_sel_lmt.argmax()
).altitude.values
wvel_circle_sel_lmt_min_alt = wvel_circle_sel_lmt.isel(
    altitude=wvel_circle_sel_lmt.argmin()
).altitude.values
wvel_circle_sel_lmt_0 = wvel_circle_sel_lmt.isel(
    altitude=np.abs(wvel_circle_sel_lmt).argmin()
).altitude.values
print(
    f"Max vertical velocity in the lower to mid-troposphere: {wvel_circle_sel_lmt.max().values:.3f} m/s at {wvel_circle_sel_lmt_max_alt:.2f} km"
)
print(
    f"Min vertical velocity in the lower to mid-troposphere: {wvel_circle_sel_lmt.min().values:.3f} m/s at {wvel_circle_sel_lmt_min_alt:.2f} km"
)
print(f"Zero crossing altitude: {wvel_circle_sel_lmt_0:.3f} km")

# %%

iwv_crit = 48.0  # kg/m^2

iwv = ds_hamp_passiv_segment.IWV.dropna(dim="time")
change = (iwv > iwv_crit).astype(int).diff(dim="time")
enter_times = iwv.time.where(change == 1, drop=True)
exit_times = iwv.time.where(change == -1, drop=True)

print(f"Times entering ITCZ: {enter_times[-1].values}")
print(f"Times exiting ITCZ: {exit_times[0].values}")

ds_hamp_passiv_segment.IWV.plot()
plt.axhline(iwv_crit, color="k", linestyle="--", label="ITCZ threshold")

plt.axvline(enter_times[-1].values, color="k", linestyle="--", label="entering ITCZ")
plt.axvline(exit_times[0].values, color="k", linestyle="-.", label="exiting ITCZ")

at_edge = ds_hamp_passiv_segment.IWV.sel(time=slice(exit_times[0], enter_times[-1]))
print(f"Mean IWV at the edge of the ITCZ: {at_edge.mean().values}")
# %%


ds_low_iwv = sondes_ds.where(sondes_ds.iwv < iwv_crit, drop=True)
low_iwv_sondes_id = ds_low_iwv.vaisala_serial_id

iwv_mask = sondes_ds.vaisala_serial_id.isin(low_iwv_sondes_id.values)
low_iwv_sondes = sondes_ds.where(iwv_mask, drop=True)

try:
    sondes_flight_day = sondes_ds.sel(launch_time=flight_date)
    print(
        f"Number of sondes launched on {flight_date}: {len(sondes_flight_day.launch_time)}"
    )
except KeyError:
    print("No sondes launched on this day.")

try:
    dol_sondes_flight_day = low_iwv_sondes.sel(launch_time=flight_date)
    print(
        f"Number of low IWV sondes launched on {flight_date}: {len(dol_sondes_flight_day.launch_time)}"
    )
except KeyError:
    print("No low IWV sondes on this day.")


# %%
fig = plt.figure(figsize=(12, 10.8))
gs = fig.add_gridspec(
    3, 2, height_ratios=[1.5, 1, 0.3], width_ratios=[4, 1], hspace=0.32, wspace=0.4
)
ax_lam = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
ax_ds = fig.add_subplot(gs[0, 1])
ax_hamp = fig.add_subplot(gs[1, :])
ax_velox = fig.add_subplot(gs[2, :], sharex=ax_hamp)

cbar_width = 0.01

# a) LAM CWV with HAMP CWV along track
base_map(coastline_kwargs={"color": "k"}, ax=ax_lam)

right_edge = 0.90
pos_b = ax_hamp.get_position()
map_width = right_edge - 0.075 - pos_b.x0  # 0.075 leaves room for the colorbar

# height that fills this width without distorting the map
lon0, lon1, lat0, lat1 = ax_lam.get_extent()
fig_w, fig_h = fig.get_size_inches()
map_height = map_width * (fig_w / fig_h) * (lat1 - lat0) / (lon1 - lon0)

ax_lam.set_position([pos_b.x0, pos_b.y1 + 0.06, map_width, map_height])

cmap_cwv = plt.cm.Blues.copy()
norm_cwv = TwoSlopeNorm(vmin=30, vcenter=48, vmax=70)
im_lam = egh.healpix_show(ds_lam_sel, cmap=cmap_cwv, norm=norm_cwv, ax=ax_lam)
egh.healpix_contour(
    ds_lam_sel, ax=ax_lam, levels=[48], colors="k", linewidths=0.5, zorder=10
)

ax_lam.plot(
    ds_hamp_passiv_flight.lon, ds_hamp_passiv_flight.lat, c="k", linewidth=8, zorder=30
)
ax_lam.scatter(
    ds_hamp_passiv_flight.lon,
    ds_hamp_passiv_flight.lat,
    c=ds_hamp_passiv_flight.IWV,
    cmap=cmap_cwv,
    norm=norm_cwv,
    s=10,
    zorder=31,
    rasterized=True,
)
in_segment = (tracks.time >= segment_start) & (tracks.time <= segment_end)
ax_lam.plot(
    tracks.lon.where(in_segment), tracks.lat.where(in_segment), color="C1", zorder=32
)
ax_lam.set_title(flight_id)

ax_lam.apply_aspect()
pos = ax_lam.get_position()
cax_lam = fig.add_axes([pos.x1 + 0.015, pos.y0, cbar_width, pos.height])
fig.colorbar(im_lam, cax=cax_lam, orientation="vertical", label="CWV / mm")

# b) WALES backscatter ratio and HAMP radar reflectivity
cmap_wales = LinearSegmentedColormap.from_list(
    "WALES_BSR",
    """#cce5ff
    #99ccff #7399ff #4d66ff #264cd9 #0033b3 #005993 #008073 #008c39 #009900 #20a620 #40b340
    #81cd43 #c2e847 #e0f323 #ffff00 #ffef00 #ffe000 #ffc426 #ffa84d #ff8833 #ff691a #f2470d
    #e62600 #d21300 #bf0000 #ac0000 #990000 #4c0000""".split(),
)
cmap_wales.set_under((1, 1, 1, 0))
cmap_hamp = plt.get_cmap("pink_r").copy()
cmap_hamp.set_under((1, 1, 1, 0))

wales = ds_wales_no_wv["bsrgl"].sel(time=slice(segment_start, segment_end))
wales = wales.assign_coords(altitude=wales.altitude / 1e3)
im_wales = wales.plot(
    x="time",
    ax=ax_hamp,
    cmap=cmap_wales,
    norm=colors.LogNorm(vmin=1, vmax=100),
    alpha=0.9,
    add_colorbar=False,
    rasterized=True,
)

refl = ds_hamp_flight.radar_reflectivity.sel(time=slice(segment_start, segment_end))
refl = refl.assign_coords(altitude=refl.altitude / 1e3)
im_hamp = refl.plot(
    y="altitude",
    ax=ax_hamp,
    cmap=cmap_hamp,
    norm=colors.LogNorm(vmin=1e-5, vmax=1e5),
    add_colorbar=False,
    rasterized=True,
)

for ax in (ax_hamp, ax_velox):
    ax.axvline(exit_times[0].values, color="k", linewidth=1, zorder=30)
    ax.axvline(
        enter_times[-1].values, color="k", linestyle="--", linewidth=1, zorder=30
    )
ax_hamp.set_ylim(0, 11)
ax_hamp.set_ylabel("height / km")

# d) VELOX brightness temperature
im_velox = velox_bt_2d.plot.imshow(
    x="time",
    ax=ax_velox,
    cmap=cmocean.cm.thermal,
    vmin=8,
    vmax=22,
    add_colorbar=False,
    rasterized=True,
)

bar_km = 6
bar_px = velox_bt_2d.sizes["x"]

trans = ax_velox.get_yaxis_transform()  # x: axes fraction, y: pixels

ax_velox.annotate(
    "",
    xy=(-0.012, 0),
    xytext=(-0.012, bar_px),
    xycoords=trans,
    textcoords=trans,
    annotation_clip=False,
    arrowprops=dict(
        arrowstyle="|-|, widthA=0.3, widthB=0.3", lw=1, shrinkA=0, shrinkB=0
    ),
)
ax_velox.text(
    -0.022,
    bar_px / 2,
    f"{bar_km} km",
    transform=trans,
    rotation=90,
    ha="right",
    va="center",
)

ax_velox.set_yticks([])
ax_velox.set_ylabel("")
ax_velox.spines["left"].set_visible(False)

# layout: b) and d) narrower, c) next to b), colour bars below b)
p = ax_velox.get_position()
ax_velox.set_position([p.x0, p.y0 - 0.02, p.width, p.height])

for ax in (ax_hamp, ax_velox):
    p = ax.get_position()
    ax.set_position([p.x0, p.y0, p.width * 0.74, p.height])
pos = ax_hamp.get_position()

ax_ds.set_position([pos.x1 + 0.07, pos.y0, ax_ds.get_position().width, pos.height])

cbar_height = 0.012
cbar_gap = 0.04
cbar_len = (pos.width - cbar_gap) / 2
cbar_y = pos.y0 - 0.01 - cbar_height

cax_hamp = fig.add_axes([pos.x0, cbar_y, cbar_len, cbar_height])
cax_wales = fig.add_axes([pos.x0 + cbar_len + cbar_gap, cbar_y, cbar_len, cbar_height])

fig.colorbar(
    im_hamp, cax=cax_hamp, orientation="horizontal", label=r"$Z_e$ / mm$^6$ m$^{-3}$"
)
fig.colorbar(
    im_wales, cax=cax_wales, orientation="horizontal", label="total backscatter ratio"
)

# c) circle-mean vertical velocity
wvel_circle_sel.plot(y="altitude", ax=ax_ds, color="C1")
ax_ds.axvline(0, color="k", linestyle=":", linewidth=1, zorder=0)
ax_ds.set(
    xlabel="vertical velocity / m s$^{-1}$",
    ylabel="height / km",
    xlim=(-0.075, 0.075),
    ylim=(0, 11),
)

# shared time axis for b) and d)
ax_velox.set_xlim(segment_start, segment_end)
ax_hamp.tick_params(labelbottom=False)
ax_hamp.set_xlabel("")
ax_hamp.xaxis.get_offset_text().set_visible(False)
ax_velox.set_xlabel("time / UTC")

# VELOX colour bar to the right of d), below c)
pos_v = ax_velox.get_position()
pos_ds = ax_ds.get_position()
cax_velox = fig.add_axes(
    [
        pos_ds.x0 - 1,
        pos_v.y0 + (pos_v.height - cbar_height) / 2,
        pos_ds.width,
        cbar_height,
    ]
)
cb_velox = fig.colorbar(
    im_velox, cax=cax_velox, orientation="horizontal", label=r"$T_\mathrm{B}$ / °C"
)
cb_velox.ax.xaxis.set_label_position("top")
cb_velox.set_ticks([10, 15, 20])


sns.despine()

for ax in (ax_ds, ax_hamp, ax_velox):
    ax.set_title("")
for ax, label, x in zip(
    [ax_lam, ax_hamp, ax_ds, ax_velox],
    ["a)", "b)", "c)", "d)"],
    [-0.03, -0.05, -0.3, -0.05],
):
    ax.set_title(label, loc="left", x=x, fontweight="bold")

plt.savefig(
    f"{PROJECT_ROOT}/figures/figures_itcz_outside.pdf", dpi=300, bbox_inches="tight"
)

# %%

print(
    f"Mean IWV in circle segment: {ds_hamp_passiv_segment.IWV.mean().values:.2f} kg/m^2"
)
print(
    f"Min IWV in circle segment: {ds_hamp_passiv_segment.IWV.min().values:.2f} kg/m^2"
)
print(
    f"Max IWV in circle segment: {ds_hamp_passiv_segment.IWV.max().values:.2f} kg/m^2"
)

(ds_hamp_passiv_segment.IWV.dropna(dim="time") < 50.00).sum() / len(
    ds_hamp_passiv_segment.IWV.dropna(dim="time")
)

# %%

plt.scatter(
    ds_hamp_passiv_segment.lat,
    ds_hamp_passiv_segment.IWV,
    c=ds_hamp_passiv_segment.time.values,
    cmap="viridis",
)
plt.colorbar()
# %%

plt.scatter(
    ds_hamp_passiv_segment.lat,
    ds_hamp_passiv_segment.IWV,
    c=ds_hamp_passiv_segment.lon.values,
    cmap="viridis",
)
plt.colorbar()
# %%

ds_hamp_passiv_segment.IWV.plot()
# %%

from cartopy.geodesic import Geodesic

geod = Geodesic()


def window_distance(ds, t0, t1):
    p0 = ds.sel(time=t0, method="nearest")
    p1 = ds.sel(time=t1, method="nearest")
    # inverse() returns [[distance_m, azimuth_start, azimuth_end]]
    dist_m = geod.inverse(
        (float(p0.lon), float(p0.lat)), (float(p1.lon), float(p1.lat))
    )[0, 0]
    return dist_m


# %%

t0 = ds_hamp_passiv_segment.time.isel(time=0).values
t1 = ds_hamp_passiv_segment.time.isel(time=0).values + np.timedelta64(3, "m")

delta_t_min = 3
tslices = [
    (
        ds_hamp_passiv_segment.time.isel(time=0).values,
        ds_hamp_passiv_segment.time.isel(time=0).values
        + np.timedelta64(delta_t_min, "m"),
    ),
    (
        ds_hamp_passiv_segment.time.isel(time=-1).values
        - np.timedelta64(delta_t_min, "m"),
        ds_hamp_passiv_segment.time.isel(time=-1).values,
    ),
]

for t0, t1 in tslices:
    print(f"Time window: {t0} to {t1}")
    ds_hamp_passiv_segment.IWV.sel(time=slice(t0, t1)).plot()
    window_dist_km = window_distance(ds_hamp_passiv_segment, t0, t1) / 1000
    window_dist_deg = window_dist_km / 110
    window_cwv_delta = (
        ds_hamp_passiv_segment.IWV.max() - ds_hamp_passiv_segment.IWV.min()
    )

    print(f"Distance covered in first 3 minutes: {window_dist_km:.2f} km")
    print(f"Change in CWV in first 3 minutes: {window_cwv_delta:.2f} mm")
    print(
        f"Gradient of IWV in first 3 minutes: {(window_cwv_delta / window_dist_deg):.2f} mm/°"
    )


# %%

velox_bt_2d.plot.imshow(x="time", cmap=cmocean.cm.thermal, vmin=8, vmax=22)
# %%
