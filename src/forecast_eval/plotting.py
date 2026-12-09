"""Original SMYLE Fig02 ACC plotting style, adapted to four columns."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point

def blue2red_acc_cmap(levs,cutoff):
    """ combine three color maps to create a diverging color map with white in the middle,
    grey scale for positive below cutoff, and red scale for positive above cutoff.
    levs = ACC levels
    cutoff = positive value to highlight (e.g., 0.5)
    """
    n = levs.size
    nneg = (np.where(levs<0,True,False)).sum()
    npos = (np.where(levs>0,True,False)).sum()
    nlow2 = (np.where(levs<-cutoff,True,False)).sum()
    nhigh2 = (np.where(levs>cutoff,True,False)).sum()
    nlow1 = nneg-nlow2
    nhigh1 = npos-nhigh2
    nwhite = n-(nneg+npos)+1

    colors1 = plt.cm.Blues_r(np.linspace(0,1, int(nneg-2)))
    colors3 = plt.cm.binary(np.linspace(0,0.5, int(nhigh1)))
    colors4 = plt.cm.YlOrRd(np.linspace(0,1, int(nhigh2)))
    colorsw = np.ones((nwhite,4))
    colors = np.vstack((colors1, colorsw, colors3, colors4))
    mymap = mcolors.LinearSegmentedColormap.from_list('my_colormap', colors)

    return mymap


def plot_acc(skills, output_dir, significance_level=0.1):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ci, cmin, cmax = 0.1, -1, 1
    clevs = np.arange(cmin, cmax + ci, ci)
    cmap = blue2red_acc_cmap(clevs, cutoff=0.5)
    norm = BoundaryNorm(clevs, ncolors=cmap.N, clip=True)
    siglvl = significance_level
    months = [2, 5, 8, 11]
    colstr = ['SMYLE-FEB', 'SMYLE-MAY', 'SMYLE-AUG', 'SMYLE-NOV']
    ltime = ['1', '4', '7', '10', '13', '16', '19']
    nrows, ncols = 7, 4
    fig = plt.figure(figsize=(18, 15))
    proj = ccrs.PlateCarree()

    for i in range(nrows):
        for j, month in enumerate(months):
            ds = skills[month]
            # The original linear-detrend figure masks p >= 0.1 before plotting.
            # Keep raw correlations in skills and apply the mask only to the plot.
            dat = ds['corr'].isel(lead=i).where(ds.pval.isel(lead=i) < siglvl)
            dat = dat.transpose('lat', 'lon')
            ax = fig.add_subplot(nrows, ncols, i*ncols+j+1, projection=proj)
            ax.set_aspect('auto')
            ax.set_title(colstr[j] if i == 0 else '', fontsize=15)
            ax.set_facecolor('white')
            ax.add_feature(cfeature.COASTLINE)
            values, lon = add_cyclic_point(dat.values, coord=dat.lon.values)
            # BoundaryNorm already defines the limits; modern Matplotlib rejects
            # passing vmin/vmax together with an explicit Normalize instance.
            cntr = ax.pcolormesh(
                lon, dat.lat, values, shading='nearest', cmap=cmap,
                norm=norm, rasterized=True, transform=ccrs.PlateCarree())
            season = str(ds.season.isel(lead=i).item())
            ax.text(70, -79, ltime[i] + ': ' + season, fontsize=12,
                    fontweight='bold', backgroundcolor='white')

    fig.suptitle('Precipitation skill, linear-detrend', fontsize=20)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.08)
    cbar_ax = fig.add_axes([0.3, 0.04, 0.5, 0.02])
    fig.colorbar(cntr, cax=cbar_ax, label='ACC', orientation='horizontal')
    fig.savefig(output_dir / 'Fig02_PRE_ACC_lineardetrend_GPCP.png', dpi=200)
    fig.savefig(output_dir / 'Fig02_PRE_ACC_lineardetrend_GPCP.pdf')
    plt.show()
    print('Output directory:', output_dir)

    return fig


def plot_nrmse(skills, output_dir, vmax=2.0, interval=0.1):
    """Plot nRMSE maps without applying the ACC significance mask."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    levels = np.arange(0, vmax + interval / 2, interval)
    cmap = plt.get_cmap("YlOrRd")
    norm = BoundaryNorm(levels, ncolors=cmap.N, clip=False)

    months = [2, 5, 8, 11]
    titles = ["SMYLE-FEB", "SMYLE-MAY", "SMYLE-AUG", "SMYLE-NOV"]
    nrows = len(skills[months[0]].lead)

    fig = plt.figure(figsize=(18, 15))

    for i in range(nrows):
        for j, month in enumerate(months):
            ds = skills[month]
            dat = ds["nrmse"].isel(lead=i).transpose("lat", "lon")

            ax = fig.add_subplot(
                nrows, 4, i * 4 + j + 1,
                projection=ccrs.PlateCarree(),
            )
            ax.set_aspect("auto")
            ax.set_title(titles[j] if i == 0 else "", fontsize=15)
            ax.set_facecolor("white")
            ax.add_feature(cfeature.COASTLINE)

            values, lon = add_cyclic_point(
                dat.values, coord=dat.lon.values
            )

            image = ax.pcolormesh(
                lon, dat.lat, values,
                shading="nearest",
                cmap=cmap,
                norm=norm,
                rasterized=True,
                transform=ccrs.PlateCarree(),
            )

            lead = int(ds.lead.isel(lead=i).item())
            season = str(ds.season.isel(lead=i).item())

            ax.text(
                70, -79, f"{lead}: {season}",
                fontsize=12,
                fontweight="bold",
                backgroundcolor="white",
            )

    fig.suptitle(
        "Precipitation nRMSE, linear-detrend",
        fontsize=20,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.08)

    cbar_ax = fig.add_axes([0.3, 0.04, 0.5, 0.02])
    fig.colorbar(
        image,
        cax=cbar_ax,
        label="nRMSE (lower is better)",
        orientation="horizontal",
        extend="max",
    )

    fig.savefig(
        output_dir / "SMYLE_GPCP_nRMSE_linear.png",
        dpi=200,
    )
    fig.savefig(output_dir / "SMYLE_GPCP_nRMSE_linear.pdf")

    plt.show()
    print("Output directory:", output_dir)

    return fig