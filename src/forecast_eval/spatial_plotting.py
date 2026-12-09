"""Lead-time summaries for spatial sharpness, separate from forecast skill maps."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


_METRICS = {
    'grad_mag': ('Mean gradient magnitude', 'Sobel gradient magnitude (mm/day; pixel coordinates)'),
    'ssim': ('Structural similarity (SSIM)', 'SSIM'),
    'grad_rmse': ('Gradient-magnitude RMSE', 'Gradient RMSE (mm/day; pixel coordinates)'),
    'gbe': ('Gaussian blur equivalent (Grad-Mag)', 'Equivalent Gaussian sigma (pixels)'),
}


def _one_dimensional(data):
    """Return a lead-ordered numerical array."""
    return np.asarray(data.transpose('lead').values, dtype=float)


def _season_labels(dataset):
    leads = np.asarray(dataset.lead.values)
    return [f'{int(lead)}\n{str(dataset.season.sel(lead=lead).item())}'
            for lead in leads]


def _conditional_gbe(dataset, suffix):
    """Keep successful crossings only; all other statuses remain missing."""
    value = dataset[f'gbe_{suffix}']
    status = dataset[f'gbe_status_{suffix}']
    return value.where((status == 0) & np.isfinite(value))


def plot_sharpness_curves(skills, output_dir):
    """Plot member summaries, ensemble-mean fields and observed sharpness.

    The ensemble band is the 10th--90th percentile of each member's temporal
    mean, not a confidence interval. GBE values are conditional on a valid
    curve crossing; success fractions are shown in an additional figure.
    The individual members and ensemble-mean fields need not have identical
    missing-year support. In particular, a GBE conditional mean should be
    interpreted together with its crossing coverage.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    months = [2, 5, 8, 11]
    month_names = ['SMYLE-FEB', 'SMYLE-MAY', 'SMYLE-AUG', 'SMYLE-NOV']
    missing = [month for month in months if month not in skills]
    if missing:
        raise ValueError(f'Missing initialization months: {missing}')

    figures = {}
    for metric, (title, ylabel) in _METRICS.items():
        fig, axes = plt.subplots(1, 4, figsize=(19, 4.8), sharey=True)
        for ax, month, month_name in zip(axes, months, month_names):
            dataset = skills[month]
            leads = np.asarray(dataset.lead.values, dtype=float)
            if metric == 'gbe':
                member_values = _conditional_gbe(dataset, 'member')
                mean_values = _conditional_gbe(dataset, 'mean')
            else:
                member_values = dataset[f'{metric}_member']
                mean_values = dataset[f'{metric}_mean']

            # Reduce years first, preserving one temporal mean for each member.
            temporal_member_means = member_values.mean('year', skipna=True)
            center = temporal_member_means.mean('M', skipna=True)
            bounds = temporal_member_means.quantile([0.1, 0.9], dim='M', skipna=True)
            low = _one_dimensional(bounds.sel(quantile=0.1))
            high = _one_dimensional(bounds.sel(quantile=0.9))
            ax.fill_between(leads, low, high, color='tab:blue', alpha=0.18,
                            label='Member P10–P90 (not CI)')
            ax.plot(leads, _one_dimensional(center), 'o-', color='tab:blue',
                    linewidth=1.7, label='Mean of member metrics')
            ax.plot(leads, _one_dimensional(mean_values.mean('year', skipna=True)),
                    's--', color='tab:orange', linewidth=1.7,
                    label='Metric of ensemble-mean field')
            if metric == 'grad_mag':
                observed = dataset.grad_mag_observation.mean('year', skipna=True)
                ax.plot(leads, _one_dimensional(observed), '^-', color='black',
                        linewidth=1.4, label='GPCP')
            if metric == 'ssim':
                ax.axhline(1, color='0.6', linestyle=':', linewidth=0.8)
            elif metric == 'grad_rmse':
                ax.axhline(0, color='0.6', linestyle=':', linewidth=0.8)
            ax.set_title(month_name)
            ax.set_xticks(leads)
            ax.set_xticklabels(_season_labels(dataset), fontsize=8)
            ax.set_xlabel('Lead (months) / target season')
            ax.grid(alpha=0.25)
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=9)
        qualifier = ' — valid-crossing samples only' if metric == 'gbe' else ''
        fig.suptitle(title + qualifier, fontsize=15)
        fig.tight_layout(rect=(0, 0.15, 1, 0.92))
        for extension in ('png', 'pdf'):
            fig.savefig(output_dir / f'SMYLE_GPCP_spatial_{metric}.{extension}',
                        dpi=180, bbox_inches='tight')
        plt.show()
        figures[metric] = fig

    # Conditional GBE averages can hide missing, sharper-than-reference cases.
    # Plot the successful-crossing frequency alongside those averages.
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), sharey=True)
    for ax, month, month_name in zip(axes, months, month_names):
        dataset = skills[month]
        leads = np.asarray(dataset.lead.values, dtype=float)
        member_status = dataset.gbe_status_member
        mean_status = dataset.gbe_status_mean
        # Outer concatenation may add missing years; omit those absent cases.
        member_present = member_status.notnull() & (member_status >= 0)
        mean_present = mean_status.notnull() & (mean_status >= 0)
        member_success = ((member_status == 0) &
                          np.isfinite(dataset.gbe_member)).where(member_present)
        mean_success = ((mean_status == 0) &
                        np.isfinite(dataset.gbe_mean)).where(mean_present)
        member_coverage = member_success.mean(('year', 'M'), skipna=True)
        mean_coverage = mean_success.mean('year', skipna=True)
        ax.plot(leads, _one_dimensional(member_coverage), 'o-', color='tab:blue',
                label='Member fields')
        ax.plot(leads, _one_dimensional(mean_coverage), 's--', color='tab:orange',
                label='Ensemble-mean field')
        ax.set_title(month_name)
        ax.set_xticks(leads)
        ax.set_xticklabels(_season_labels(dataset), fontsize=8)
        ax.set_xlabel('Lead (months) / target season')
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        print(f'{month_name}: GBE valid member crossing fractions:',
              np.round(_one_dimensional(member_coverage), 3))
    axes[0].set_ylabel('Fraction with valid GBE crossing')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2)
    fig.suptitle('GBE crossing coverage — interpret conditional means with this figure',
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.12, 1, 0.92))
    for extension in ('png', 'pdf'):
        fig.savefig(output_dir / f'SMYLE_GPCP_spatial_gbe_coverage.{extension}',
                    dpi=180, bbox_inches='tight')
    plt.show()
    figures['gbe_coverage'] = fig
    return figures
