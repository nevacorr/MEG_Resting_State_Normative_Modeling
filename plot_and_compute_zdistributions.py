###
#This program plots post-covid z-scores from the normative model, and makes a separate curve for each not gender
###


import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.stats.multitest as smt
import numpy as np
import seaborn as sns
import scipy.stats as stats
import math
import os
from helper_functions_MEG import write_list_to_file

def one_plot(ax, ptitle, ptitleB, Z_region, binedges, zlim, yeslegend, nokde):
    if nokde==1:
        ax.hist(Z_region, bins=binedges, alpha=0.4, color='b')
        ax.set_ylabel('Number of Subjects', fontsize=14)
    elif nokde==0:
        Z_df = pd.Series(Z_region).to_frame()
        sns.kdeplot(Z_region, ax=ax, color = 'b', bw_adjust=1)
        ax.set_ylabel('probability density', fontsize=12)
    ax.axvline(x=0, color='dimgray', linestyle='--')
    ax.set_xlim(-zlim, zlim)
    ax.set_xlabel('Z-score', fontsize=14)
    ax.text(0.5, 1.08, ptitleB, fontsize=14, fontweight='bold', ha = 'center', va='bottom', transform=ax.transAxes)
    ax.text(0.5, 1.01, ptitle, fontsize=14, ha='center', va='bottom', transform=ax.transAxes)
    #ax.set_title(ptitle, fontsize=16)
    ax.tick_params(axis='both', which='major', labelsize=12)
    if yeslegend:
        ax.legend(fontsize=14)
    # plt.tight_layout()

def plot_separate_figures_sorted(df, Z, binedges, zlim, struct_var, f, nokde, working_dir):

    if nokde == 1:
        figstr = 'Z_scores_post_covid_nokde'
    elif nokde == 0:
        figstr = 'Z_scores_post_covid_withkde'

    title_string_list = []
    bold_string_list = []

    region_names = {
        'bankssts': 'banks of STS',
        'frontalpole': 'frontal pole',
        'superiortemporal': 'superior temporal',
        'lateraloccipital': 'lateral occipital',
    }

    for region, p_value in zip(df['roi_ids'], df['p']):
        region_string = region.split("-")
        hemi = ''
        region_for_title = region

        if len(region_string) > 1:
            if region_string[1] == 'rh':
                hemi = 'Right hemisphere '
            elif region_string[1] == 'lh':
                hemi = 'Left hemisphere '
            region_for_title = region_string[0]

        region_for_title = region_names.get(region_for_title, region_for_title)

        bold_string_list.append(
            f'{struct_var}, {hemi.strip()}\n{region_for_title}\n'
            if hemi else f'{struct_var}, {region_for_title}\n'
        )
        mean_value = np.mean(Z[region])
        title_string_list.append(
            f'mean = {mean_value:.2f} | adjusted p = {p_value:.3g}'
        )

    fignum = f
    axes = None
    fig = None

    for i, region in enumerate(df['roi_ids']):
        position = i % 6
        if position == 0:
            fig, axes = plt.subplots(nrows=2, ncols=3)
            axes = axes.ravel()
            fig.set_size_inches(13.5, 10)
            fig.subplots_adjust(hspace=0.5, wspace=0.3, left=0.05, right=0.95)

        # Show the legend on the third plot of each page, and on the final
        # plot when a page contains fewer than three ROIs.
        page_end = (position == 5) or (i == len(df['roi_ids']) - 1)
        yeslegend = int(position == 2 or (page_end and position < 2))

        one_plot(axes[position], title_string_list[i], bold_string_list[i], Z[region], binedges, zlim, yeslegend, nokde)

        if position == 5 or i == len(df['roi_ids']) - 1:
            plt.savefig(
                '{}/plots/{}_{}_{}'.format(working_dir, f'{struct_var}', figstr, f'fig{fignum}'))
            fignum += 1

        plt.show(block=False)
    return fignum

def plot_zs_no_kde(Z, roi_ids, reject, pvals_corrected,
                   binedges, nokde, working_dir, struct_var):

    """Plot significant and nonsignificant ROIs on separate figures."""
    zmax = math.ceil(binedges[-1])
    zmin = math.floor(binedges[0])
    zlim = abs(max(abs(zmin), abs(zmax)))

    roi_table = pd.DataFrame({
        'roi_ids': list(roi_ids),
        'p': list(pvals_corrected),
        'reject': list(reject),
    })
    significant = roi_table.loc[roi_table['reject']].sort_values('p')
    nonsignificant = roi_table.loc[~roi_table['reject']].sort_values('p')

    # Plot each category in its own call so a page never mixes categories.
    fignum = plot_separate_figures_sorted(
        significant, Z, binedges, zlim, struct_var, 0, nokde, working_dir
    )
    fignum = plot_separate_figures_sorted(
        nonsignificant, Z, binedges, zlim, struct_var, fignum, nokde, working_dir
    )

    plt.show()
    return fignum

def plot_and_compute_zcores(Z_timepoint2, working_dir, bands):

    band='gamma'

    reliable_regions = {'caudalanteriorcingulate-lh', 'entorhinal-lh', 'entorhinal-rh', 'frontalpole-rh',
                        'inferiortemporal-rh', 'insula-rh', 'lateralorbitofrontal-lh', 'lateralorbitofrontal-rh',
                        'medialorbitofrontal-lh', 'medialorbitofrontal-rh', 'middletemporal-lh', 'middletemporal-rh',
                        'parsopercularis-rh', 'parsorbitalis-lh', 'parsorbitalis-rh', 'parstriangularis-rh',
                        'rostralanteriorcingulate-lh', 'rostralanteriorcingulate-rh', 'rostralmiddlefrontal-lh',
                        'rostralmiddlefrontal-rh', 'superiortemporal-rh', 'temporalpole-lh', 'temporalpole-rh',
                        'transversetemporal-rh'}

    #get list of all brain regions
    sinfo = ['subject_id_test']
    roi_ids_orig = [col for col in Z_timepoint2[band].columns if col not in sinfo and col in reliable_regions]

    Z_orig = {}
    Z_renamed = {}
    for bandy in bands:
        Z_orig[bandy] = Z_timepoint2[bandy].copy()
        Z_renamed[bandy]  =Z_timepoint2[bandy].rename(columns={c: c + '_' + bandy for c in Z_timepoint2[bandy].columns if c not in sinfo},)

    # Extract 'subject_id_test'
    subject_ids = Z_renamed[band][['subject_id_test']]

    # Drop 'subject_id_test' from each before concatenation
    band_dfs = [
        Z_renamed[bandy].drop(columns='subject_id_test')
        for bandy in bands
    ]

    # Concatenate subject_id once + all bands
    Z = pd.concat([subject_ids] + band_dfs, axis=1)

    reliable_regions_band = {region + f'_{bandy}' for region in reliable_regions for bandy in bands}

    #get list of all brain regions
    roi_ids = [col for col in Z.columns if col not in sinfo and col in reliable_regions_band]

    p_values= []
    for region in roi_ids:
        z = Z[region].values
        t_statistic, p_value = stats.ttest_1samp(z, popmean=0, nan_policy='raise')
        p_values.append(p_value)

    # Perform multiple comparison correction
    reject, pvals_corrected, a1, a2 = smt.multipletests(p_values, alpha=0.05, method='fdr_bh')

    #write regions where reject_f is True to file
    regions_reject = [roi_id for roi_id, reject_value in zip(roi_ids, reject) if reject_value]

    filepath = os.path.join(working_dir, 'output_data')
    if len(regions_reject) > 1 :
        write_list_to_file(regions_reject, os.path.join(filepath, 'regions_reject_null_rsMEG.csv'))

    maxz = Z[roi_ids].max(axis=0).max()
    minz = Z[roi_ids].min(axis=0).max()

    # binmin = minz
    # binmax =maxz

    binmin = -3.5
    binmax = 3.5

    binedges = np.linspace(binmin-0.5, binmax+0.5, 24)

    nokde=1

    rlen = len(roi_ids_orig)

    for i, bandy in enumerate(bands):

        reject_band = reject[rlen * i : rlen * (i+1)].copy()
        pvals_corrected_band = pvals_corrected[rlen * i : rlen * (i+1)].copy()

        plot_zs_no_kde(Z_orig[bandy], roi_ids_orig, reject_band, pvals_corrected_band,
                         binedges, nokde, working_dir, bandy)

    mystop=1