"""Data-driven Figure 6/7 redraws and an explicitly separate Figure 8 alternative.

Figure 6/7 use the matched manuscript geometry (same ROI columns and hemisphere
span). Labels are SVG text; input arrays remain separately editable numerical
data. Figure 8 is the all-session, 0–2 s reanalysis, not a claim to reproduce the
historical raster's scientific provenance.
"""
from pathlib import Path
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Ellipse, Polygon

INK = '#26343C'
GRAY = '#64727B'
ROI_COLORS = ['#B97C90', '#D3AF52', '#7292BC', '#83A674']
ROIS = ['Frontal', 'Central', 'Parietal', 'Occipital']
HEMISPHERES = ['Ipsilesional', 'Contralesional']


def write_figure(fig, out, stem, dpi):
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'{stem}.{extension}', dpi=dpi, facecolor='white')
    plt.close(fig)


def render_tf(data, inference, figure_number, out, dpi):
    maps, freqs, times = data['ersp'], data['freqs'], data['times']
    width, height = 1800, 1843
    fig = plt.figure(figsize=(18, 18.43))
    background = fig.add_axes([0, 0, 1, 1])
    background.set_xlim(0, width)
    background.set_ylim(height, 0)
    background.axis('off')

    def label(text, x, y, size, bold=False, align='left', color=INK):
        background.text(x, y, text, fontsize=size * .72,
                        fontweight='bold' if bold else 'normal', ha=align,
                        va='center', color=color)

    is_difference = figure_number == 7
    ncol = 2 if is_difference else 3
    cell_width = 294 if is_difference else 190
    step = 312 if is_difference else 208
    for ti, task in enumerate(['Grasp', 'Release']):
        origin = ti * 825
        label(f'({"ab"[ti]})  {task}', 34, origin + 44, 40.7272727, True)
        label('Scalp ROI', 33, origin + 109, 24, color=GRAY)
        for hi, hemisphere in enumerate(HEMISPHERES):
            base = 310 + hi * 776
            label(hemisphere, base + 303, origin + 48, 35, True, 'center')
            background.plot([base, base + 606], [origin + 78] * 2,
                            color='#D7DFE2', linewidth=.9)
            for ci in range(ncol):
                phase_label = ['Mid − Early', 'Late − Early'][ci] if is_difference else ['Early', 'Mid', 'Late'][ci]
                label(phase_label, base + ci * step + cell_width / 2,
                      origin + 111, 28, True, 'center')
            for ri, roi in enumerate(ROIS):
                yy = origin + 138 + ri * 162
                if hi == 0:
                    label(roi, 33, yy + 75, 28, True)
                hx, hy = base - 110, yy + 35
                background.add_patch(Ellipse((hx + 36, hy + 42), 72, 84,
                                     facecolor='#F5F7F8', edgecolor='#9DAAAF', linewidth=1.08))
                background.add_patch(Polygon([[hx + 31, hy + 4], [hx + 41, hy + 4],
                                              [hx + 36, hy - 6]], facecolor='#9DAAAF'))
                background.plot([hx + 35.5] * 2, [hy + 4, hy + 80],
                                color='#CFD8DD', linewidth=.72)
                background.add_patch(Ellipse((hx + (49 if hi else 23), hy + [17, 36, 54, 69][ri]),
                                             20, 18, facecolor=ROI_COLORS[ri], edgecolor='none'))
                for ci in range(ncol):
                    xx = base + ci * step
                    ax = fig.add_axes([xx / width, 1 - (yy + 150) / height,
                                       cell_width / width, 150 / height])
                    mat = ((maps[:, ci + 1, ti, hi, ri] - maps[:, 0, ti, hi, ri]).mean(0)
                           if is_difference else maps[:, ci, ti, hi, ri].mean(0))
                    ax.pcolormesh(times, freqs, mat, cmap='jet', vmin=-2, vmax=2,
                                  shading='auto', rasterized=True)
                    if is_difference:
                        mi = ti * 16 + hi * 8 + ri * 2 + ci
                        mask = inference['across_32_maps'][mi]
                        if mask.any():
                            ax.contour(times, freqs, mask.astype(float), levels=[.5],
                                       colors='black', linewidths=.85)
                    ax.set_xlim(0, 2)
                    ax.set_ylim(4, 45)
                    ax.set_xticks([0, .5, 1, 1.5, 2])
                    ax.set_xticklabels(['0', '0.5', '1', '1.5', '2'] if ri == 3 else [])
                    if ri == 3:
                        ax.get_xticklabels()[0].set_ha('left')
                        ax.get_xticklabels()[-1].set_ha('right')
                    ax.set_yticks([10, 20, 30, 40])
                    ax.set_yticklabels(['10', '20', '30', '40'] if ci == 0 else [])
                    ax.tick_params(axis='both', length=3, pad=4, labelsize=15.84,
                                   color=GRAY, labelcolor=GRAY)
                    for spine in ax.spines.values():
                        spine.set_color('#85939B')
                        spine.set_linewidth(.5)
            label('Hz', base - 11, origin + 119, 22, align='right', color=GRAY)
    label('Time after cue (s)', 900, 825 + 851, 28, align='center')
    label('Phase difference (dB)' if is_difference else 'Task − rest (dB)',
          900, 825 + 904, 29, align='center')
    cax = fig.add_axes([715 / width, 1 - (825 + 956) / height, 370 / width, 18 / height])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(-2, 2), cmap='jet'),
                           cax=cax, orientation='horizontal', ticks=[-2, -1, 0, 1, 2])
    colorbar.ax.tick_params(labelsize=16.56, length=0, pad=8, labelcolor=GRAY)
    colorbar.outline.set_visible(False)
    write_figure(fig, out, f'Figure{figure_number}_participant_phase', dpi)


def render_topography(data, out, dpi):
    runtime = out / '.mne_runtime'
    runtime.mkdir(exist_ok=True)
    os.environ.setdefault('_MNE_FAKE_HOME_DIR', str(runtime.resolve()))
    os.environ.setdefault('MNE_LOGGING_LEVEL', 'WARNING')
    import mne
    info = mne.create_info(data['ch_names'].tolist(), 128, ch_types='eeg')
    info.set_montage(mne.channels.make_standard_montage('GSN-HydroCel-128'))
    top = data['topography'].mean(0)
    fig, axes = plt.subplots(4, 6, figsize=(17, 10))
    fig.subplots_adjust(left=.075, right=.925, bottom=.07, top=.88, wspace=.07, hspace=.07)
    for ti, task in enumerate(['Grasp', 'Release']):
        fig.text(.10 + ti * .445, .955, f'({"ab"[ti]})  {task}', fontsize=20, weight='bold', color=INK)
        for bi, band in enumerate(['Lα', 'Hα', 'Lβ', 'Hβ']):
            for pi, phase in enumerate(['Early', 'Mid', 'Late']):
                ax = axes[bi, ti * 3 + pi]
                im, _ = mne.viz.plot_topomap(top[pi, ti, bi], info, axes=ax, show=False,
                                             cmap='RdBu_r', vlim=(-2, 2), contours=0,
                                             sensors=False, res=128)
                if bi == 0:
                    ax.set_title(phase, fontsize=16)
                if ti == 0 and pi == 0:
                    ax.text(-.12, .5, band, transform=ax.transAxes,
                            ha='right', va='center', fontsize=18)
    cax = fig.add_axes([.947, .30, .014, .40])
    cb = fig.colorbar(im, cax=cax, ticks=[-2, -1, 0, 1, 2])
    cb.set_label('Task − rest (dB)', fontsize=12)
    # Explicitly alternative filename: do not silently replace a historical map.
    write_figure(fig, out, 'Figure8_ALTERNATIVE_all_sessions_0_2s', dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--figure8-alternative', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Arial', 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'savefig.facecolor': 'white'})
    with np.load(args.analysis_dir / 'participant_phase_means.npz', allow_pickle=False) as data:
        with np.load(args.analysis_dir / 'figure7_inference.npz', allow_pickle=False) as inference:
            for number in (6, 7):
                render_tf(data, inference, number, args.output, args.dpi)
        if args.figure8_alternative:
            render_topography(data, args.output, args.dpi)
    (args.output / 'render_metadata.json').write_text(json.dumps({
        'figure6_7': 'Participant-balanced all-session 0–2s, jet, −2 to 2dB, matched ROI/hemisphere columns',
        'figure7_contours': 'Only across-32-map exact max-cluster significant regions are drawn',
        'figure8': 'Optional all-session alternative, not identical historical Figure8 asserted',
        'layout_status': 'Portable Matplotlib reconstruction of manuscript geometry, not pixel-identical PPT export',
        'svg_labels_editable': True, 'scientific_arrays_preserved_separately': True
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
