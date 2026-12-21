# %%
from pathlib import Path

import cartopy.crs as ccrs
import easygems.healpix as egh
import matplotlib.colors as colors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xarray as xr
from mpl_toolkits.axes_grid1 import make_axes_locatable
from orcestra import get_flight_segments

import percusion
from percusion.datasets import open_dataset
from percusion.utils import base_map, get_halo_position

PROJECT_ROOT = Path(percusion.__file__).resolve().parents[2]


def add_cbar_axes(fig, pos, offset):
    """Narrow colorbar axes to the right of the axes position `pos` (figure coordinates)."""
    return fig.add_axes([pos.x1 + offset, pos.y0, 0.01, pos.height])


def add_colorbar(ax, im=None, label="", extend="neither"):
    """Colorbar to the right of ax. Without im it only keeps the space free, so panels line up."""
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    if im is None:
        cax.axis("off")
    else:
        ax.figure.colorbar(im, cax=cax, label=label, extend=extend)


def add_edge_lengths(ax, img):
    """Write the length of each image edge (km at sea level) just inside that edge."""
    ny, nx = img.sizes["y"], img.sizes["x"]
    pad = 0.04
    positions = (
        {  # edge: (x, y, ha, va, rotation); row 0 (y_min) is the top of the image
            "y_min": (nx / 2, pad * ny, "center", "top", 0),
            "y_max": (nx / 2, (1 - pad) * ny, "center", "bottom", 0),
            "x_min": (pad * nx, ny / 2, "left", "center", 90),
            "x_max": ((1 - pad) * nx, ny / 2, "right", "center", 90),
        }
    )
    outline = [pe.withStroke(linewidth=2.5, foreground="black")]
    for edge, (x, y, ha, va, rotation) in positions.items():
        length = img.image_edge_length_wgs84.sel(edge=edge).item()
        ax.text(
            x,
            y,
            f"{length:.1f} km",
            ha=ha,
            va=va,
            rotation=rotation,
            color="white",
            fontsize="small",
            fontweight="bold",
            path_effects=outline,
        )


# %%
# Flight and circle
flight_id = "HALO-20240907a"
flight = get_flight_segments()["HALO"][flight_id]
flight_date = flight["date"]

segment = next(s for s in flight["segments"] if s["name"] == "circle_mid")
segment_start = np.datetime64(segment["start"])
segment_end = np.datetime64(segment["end"])

# %%
# BAHAMAS
tracks = get_halo_position().sel(time=flight_date)

# %%
# Dropsondes
wsp_crit = 3.0  # m/s
sfc_layer = slice(0, 0.1)  # km

sondes_ds = open_dataset("dropsondes").swap_dims({"circle": "circle_id"})
sondes_ds = sondes_ds.assign_coords(altitude=sondes_ds.altitude / 1e3)

wsp_sfc = sondes_ds.wspd.sel(altitude=sfc_layer).mean("altitude")
sondes_flight_day = sondes_ds.sel(launch_time=flight_date)
dol_sondes_flight_day = sondes_ds.where(wsp_sfc < wsp_crit, drop=True).sel(
    launch_time=flight_date
)
print(
    f"Sondes launched on {flight_date}: {len(sondes_flight_day.launch_time)}, "
    f"doldrums sondes: {len(dol_sondes_flight_day.launch_time)}"
)

circle = sondes_ds.sel(circle_id=segment["segment_id"])
wspd_sfc_circle = circle.wspd_mean.sel(altitude=sfc_layer)
print(f"Mean IWV in circle: {circle.iwv_mean.values:.2f} kg/m^2")
print(
    f"Wind speed in the lowest 100 m of the circle: mean {wspd_sfc_circle.mean().values:.2f}, "
    f"min {wspd_sfc_circle.min().values:.2f}, max {wspd_sfc_circle.max().values:.2f} m/s"
)

# %%
# WALES relative humidity
ds_wales_wv = open_dataset("wales_wv").sel(time=slice(segment_start, segment_end))
ds_wales_wv = ds_wales_wv.where(ds_wales_wv.wv_flags == 0)
ds_wales_wv = ds_wales_wv.assign_coords(altitude=ds_wales_wv.altitude / 1e3)

# Vapour pressure from the number density (molecules/m^3); saturation over liquid water (Bolton)
k_B = 1.380649e-23  # J/K
T = ds_wales_wv["airtemperature"]
e = ds_wales_wv["wv"] * k_B * T
es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
ds_wales_wv["RH"] = 100 * e / es

# %%
# HAMP radar reflectivity
reflectivity = open_dataset("hamp_radar").radar_reflectivity.sel(
    time=slice(segment_start, segment_end)
)
reflectivity = reflectivity.assign_coords(altitude=reflectivity.altitude / 1e3)

# %%
# LAM surface wind speed
lam = open_dataset("lam")[["uas", "vas"]].sel(time=f"{flight_date} 16:00")
sfcwind_lam = np.hypot(lam.uas, lam.vas).compute()

# %%
# specMACS images
sunglint_images = xr.open_dataset(
    f"{PROJECT_ROOT}/data/specmacs_calibrated_sunglint_images.nc"
)
specmacs_case = xr.open_dataset(
    f"{PROJECT_ROOT}/data/retrieval_results_HALO-20240907a_0290_circle_mid_polb_2024-09-07T16-16-03.nc"
)

# One colour per image time, for the image borders in d) and e) and the time marks in c)
specmacs_times = np.append(sunglint_images.time.values, specmacs_case.time.values)
specmacs_colors = dict(zip(specmacs_times, ["tab:orange", "tab:purple", "tab:blue"]))
border_width = 2.5

# %%
fig = plt.figure(figsize=(12, 12.8))
gs = fig.add_gridspec(
    3, 2, height_ratios=[1.5, 1, 1.65], width_ratios=[4, 1], hspace=0.15, wspace=0.4
)
ax_lam = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
ax_ds = fig.add_subplot(gs[0, 1])
ax_wales = fig.add_subplot(gs[1, :])

# a) LAM surface wind, flight track and dropsondes
base_map(coastline_kwargs={"color": "k"}, ax=ax_lam)
im = egh.healpix_show(
    sfcwind_lam,
    cmap="BrBG",
    norm=colors.TwoSlopeNorm(vmin=0, vcenter=3, vmax=12),
    ax=ax_lam,
)
ax_lam.apply_aspect()
pos = ax_lam.get_position()
pos_ds = ax_ds.get_position()
ax_ds.set_position([pos_ds.x0, pos.y0, pos_ds.width, pos.height])
fig.colorbar(
    im, cax=add_cbar_axes(fig, pos, 0.015), label=r"$u_{\text{sfc}}$ / m s$^{-1}$"
)

in_segment = (tracks.time >= segment_start) & (tracks.time <= segment_end)
ax_lam.plot(
    tracks.lon.where(~in_segment), tracks.lat.where(~in_segment), color="k", alpha=0.5
)
ax_lam.plot(tracks.lon.where(in_segment), tracks.lat.where(in_segment), color="k")

sonde_kw = dict(s=25, edgecolor="k", linewidths=1.0)
ax_lam.scatter(
    sondes_flight_day.launch_lon,
    sondes_flight_day.launch_lat,
    facecolors="none",
    alpha=0.5,
    label=r"$\overline{u}_{0\text{--}100\,\mathrm{m}} \geq 3$ m s$^{-1}$",
    **sonde_kw,
)
ax_lam.scatter(
    dol_sondes_flight_day.launch_lon,
    dol_sondes_flight_day.launch_lat,
    facecolors="k",
    alpha=0.75,
    zorder=10,
    label=r"$\overline{u}_{0\text{--}100\,\mathrm{m}} < 3$ m s$^{-1}$",
    **sonde_kw,
)
ax_lam.legend(loc="upper left", fontsize=9)
ax_lam.set(xlabel="longitude / °", ylabel="latitude / °", title=flight_id)

# b) Vertical velocity in the circle
circle.wvel.plot(y="altitude", ax=ax_ds, color="k")
ax_ds.axvline(0, color="k", linestyle=":", linewidth=1, zorder=0)
ax_ds.set(
    xlabel="vertical velocity / m s$^{-1}$",
    ylabel="height / km",
    title=" ",
    xlim=(-0.075, 0.075),
    ylim=(0, 13),
)

# c) WALES relative humidity, HAMP reflectivity, times of the specMACS images and doldrums sondes
cmap_wales = plt.get_cmap("Blues").copy()
cmap_wales.set_under((1, 1, 1, 0))
im_wales = ds_wales_wv["RH"].plot(
    x="time",
    levels=np.arange(0, 81, 3),
    cmap=cmap_wales,
    alpha=0.9,
    ax=ax_wales,
    add_colorbar=False,
    rasterized=True,
)
cmap_hamp = plt.get_cmap("pink_r").copy()
cmap_hamp.set_under((1, 1, 1, 0))
im_hamp = reflectivity.plot(
    y="altitude",
    cmap=cmap_hamp,
    norm=colors.LogNorm(vmin=1e-5, vmax=1e5),
    ax=ax_wales,
    add_colorbar=False,
    rasterized=True,
)
ax_wales.set(ylabel="height / km", ylim=(0.5, 13))

pos = ax_wales.get_position()
ax_wales.set_position([pos.x0, pos.y0, pos.width * 0.82, pos.height])
pos = ax_wales.get_position()
fig.colorbar(
    im_hamp, cax=add_cbar_axes(fig, pos, 0.015), label=r"$Z_e$ / mm$^6$ m$^{-3}$"
)
fig.colorbar(im_wales, cax=add_cbar_axes(fig, pos, 0.095), label=r"RH / %")

for t, color in specmacs_colors.items():
    ax_wales.axvline(
        t, ymin=-0.1, ymax=0, color=color, linewidth=border_width, clip_on=False
    )

launch_times = dol_sondes_flight_day.launch_time.values
launch_times = launch_times[
    (launch_times >= segment_start) & (launch_times <= segment_end)
]
ax_wales.scatter(
    launch_times,
    np.zeros(launch_times.size),
    transform=ax_wales.get_xaxis_transform(),
    color="k",
    marker="v",
    s=50,
    clip_on=False,
)

sns.despine()

# d), e) specMACS images; added after sns.despine(), which would remove part of their borders
axs_sm = fig.add_subfigure(gs[2, :]).subplot_mosaic(
    [["glint0", "rgb", "cth"], ["glint1", "reff", "veff"]],
    gridspec_kw={"hspace": 0.12, "wspace": 0.0, "top": 0.92},
)

for i, t in enumerate(sunglint_images.time.values):
    ax, img = axs_sm[f"glint{i}"], sunglint_images.sel(time=t)
    ax.imshow(img.preview_rgb.values)
    plt.setp(ax.spines.values(), edgecolor=specmacs_colors[t], linewidth=border_width)
    add_edge_lengths(ax, img)
    add_colorbar(ax)  # empty, so all six images have the same size

for name in ["rgb", "cth", "reff", "veff"]:
    ax = axs_sm[name]
    ax.imshow(specmacs_case.preview_rgb.values)
    ax.autoscale(False)  # keep the image limits when the retrieval points are added
    plt.setp(
        ax.spines.values(),
        edgecolor=specmacs_colors[specmacs_case.time.values],
        linewidth=border_width,
    )

add_colorbar(axs_sm["rgb"])
im = axs_sm["cth"].imshow(
    specmacs_case.interpolated_stereo_height / 1e3, cmap="plasma", vmin=0
)
add_colorbar(axs_sm["cth"], im, "cloud top height / km")

rows, cols = specmacs_case.pixel_positions.values.T
for name, label, vmin, vmax in [
    ("reff", r"$r_\mathrm{eff}$ / µm", 1, 40),
    ("veff", r"$v_\mathrm{eff}$", 0, 0.32),
]:
    im = axs_sm[name].scatter(
        cols,
        rows,
        c=specmacs_case[name],
        vmin=vmin,
        vmax=vmax,
        s=2,
        linewidth=0,
        cmap="plasma",
        rasterized=True,
    )
    add_colorbar(axs_sm[name], im, label, extend="max")

for ax in axs_sm.values():
    ax.set(xlabel="along-track pixel", ylabel="across-track pixel")
    ax.label_outer()

for ax, label, x in zip(
    [ax_lam, ax_ds, ax_wales, axs_sm["glint0"], axs_sm["rgb"]],
    ["a)", "b)", "c)", "d)", "e)"],
    [-0.06, -0.3, -0.05, -0.3, -0.05],
):
    ax.set_title(label, loc="left", x=x, fontweight="bold")

plt.savefig(
    f"{PROJECT_ROOT}/figures/figures_itcz_doldrums.pdf", bbox_inches="tight", dpi=300
)

# %%
