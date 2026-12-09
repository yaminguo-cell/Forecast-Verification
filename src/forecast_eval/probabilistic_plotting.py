"""CRPS/CRPSS map plotting; no ACC significance mask."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point


def plot_probability_scores(skills, output_dir, metric='crpss', levels=None):
    if metric not in ('mean_crps', 'crpss'):
        raise ValueError('Choose mean_crps or crpss.')
    if levels is None:
        levels = np.arange(-1,1.01,0.1) if metric=='crpss' else np.arange(0,5.01,0.25)
    cmap=plt.get_cmap('RdBu_r' if metric=='crpss' else 'YlOrRd')
    norm=BoundaryNorm(levels, cmap.N)
    months=[2,5,8,11]
    titles=['SMYLE-FEB','SMYLE-MAY','SMYLE-AUG','SMYLE-NOV']
    fig=plt.figure(figsize=(18,15))
    for i in range(7):
        for j,month in enumerate(months):
            ds=skills[month]
            dat=ds[metric].isel(lead=i).transpose('lat','lon')
            ax=fig.add_subplot(7,4,i*4+j+1,projection=ccrs.PlateCarree())
            ax.set_aspect('auto')
            ax.set_title(titles[j] if i==0 else '',fontsize=15)
            ax.add_feature(cfeature.COASTLINE)
            values,lon=add_cyclic_point(dat.values,coord=dat.lon.values)
            image=ax.pcolormesh(lon,dat.lat,values,shading='nearest',cmap=cmap,norm=norm,
                                rasterized=True,transform=ccrs.PlateCarree())
            ax.text(70,-79,f'{int(ds.lead[i])}: {ds.season[i].item()}',
                    fontsize=12,fontweight='bold',backgroundcolor='white')
    label='CRPSS' if metric=='crpss' else 'CRPS (mm/day)'
    fig.suptitle(f'Precipitation {label}, raw forecasts',fontsize=20)
    fig.tight_layout(); fig.subplots_adjust(bottom=0.08)
    cax=fig.add_axes([0.3,0.04,0.5,0.02])
    fig.colorbar(image,cax=cax,label=label,orientation='horizontal',
                 extend='both' if metric=='crpss' else 'max')
    output_dir=Path(output_dir);output_dir.mkdir(exist_ok=True,parents=True)
    for suffix in ['png','pdf']:
        fig.savefig(output_dir/f'SMYLE_GPCP_{metric}_raw.{suffix}',dpi=200)
    plt.show()
    return fig
