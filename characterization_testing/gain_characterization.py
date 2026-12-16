"""Measure the read noise and gain of each FLOYDS camera from the raw lamp flats (w00).

The read noise is the scatter in the overscan.

The variance which is used to estimate the poisson noise
is measured by taking pairs of flats and measuring the variation.


Run with cwd = characterization_testing/:
    python gain_characterization.py --workers 8
    python gain_characterization.py --workers 8 --skip-download

Writes gain_characterization.csv (one row per pair), gain_characterization_frames.csv (the overscan of every flat),
and gain_characterization.pdf (one page per camera).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

os.environ['OPENTSDB_PYTHON_METRICS_TEST_MODE'] = 'True'
os.environ.setdefault('DB_ADDRESS', 'sqlite:///test_data/test.db')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.table import Table, vstack
from numpy.polynomial.legendre import legvander2d
from scipy.ndimage import gaussian_filter

from process_arcs import RAW_DIR
from process_lamp_flats import make_context
from reduction_utils import reduce_to_stage, frame_metadata
from report_utils import raw_frame_paths

RED_ORDER = 1
N_COLUMNS = 2048
# The first few overscan columns hold charge trailed out of the last science columns
OVERSCAN_COLUMNS = slice(2052, 2079)
GAIN_WAVELENGTHS = (4800.0, 5400.0)
DIAGNOSTIC_WAVELENGTHS = (4700.0, 6700.0)
PATCH_SHAPE = (8, 16)
SURFACE_DEGREE = 3
ORDER_EDGE_MARGIN = 12
OUTLIER_CLIP = 6.0
MAX_SHIFT = 0.2
MAX_EXPTIME_DIFFERENCE = 0.1
N_BOOTSTRAP = 2000

BLUE = '#257de0'
INK, MUTED, GRID = '#191919', '#8a8a8a', '#e3e3e3'

_context = None


def _init_worker():
    global _context
    _context = make_context()


def measure_overscan(overscan: np.ndarray) -> dict:
    """Bias level and read noise of the overscan, in ADU.

    read_noise is the scatter of all of the pixels, which is what the pipeline has to contend with because it
    subtracts a single level. row_read_noise takes out the level of each row first, so it leaves out the drift of the
    bias during the readout.
    """
    clipped = sigma_clip(overscan, sigma=5.0)
    n_columns = overscan.shape[1]
    within_row = clipped - clipped.mean(axis=1)[:, np.newaxis]
    return {'bias': float(clipped.mean()), 'read_noise': float(clipped.std(ddof=1)),
            'row_read_noise': float(np.sqrt((within_row ** 2).mean() * n_columns / (n_columns - 1)))}


def patch_corners(center: np.ndarray, order_height: float, wavelengths: np.ndarray) -> Table:
    """Lower left corners of a grid of patches that follows the trace of the red order."""
    n_y, n_x = PATCH_SHAPE
    half_height = order_height / 2 - ORDER_EDGE_MARGIN
    rows = []
    for x in range(0, N_COLUMNS - n_x + 1, n_x):
        middle = x + n_x // 2
        wavelength = wavelengths[int(round(center[middle])), middle]
        if not DIAGNOSTIC_WAVELENGTHS[0] <= wavelength <= DIAGNOSTIC_WAVELENGTHS[1]:
            continue
        for y in np.arange(center[middle] - half_height, center[middle] + half_height - n_y, n_y):
            rows.append((int(round(y)), x, wavelength))
    return Table(rows=rows, names=('y', 'x', 'wavelength'))


def load_flat(path: str) -> tuple:
    """The overscan subtracted flat in ADU, its overscan statistics, and where its patches go."""
    try:
        image, _, error = reduce_to_stage(path, _context, 'banzai_floyds.wavelengths.WavelengthSolutionLoader',
                                          obstypes=('LAMPFLAT',))
        if image is None:
            return path, None, error
        with fits.open(path) as hdus:
            raw = hdus['SCI'].data.astype(float)
            header = hdus['SCI'].header
        flat = {**frame_metadata(path, image), **measure_overscan(raw[:, OVERSCAN_COLUMNS]),
                'camera': header['INSTRUME'], 'header_gain': header['GAIN'], 'header_read_noise': header['RDNOISE']}
        flat['data'] = raw[:, :N_COLUMNS] - flat['bias']
        flat['linear'] = raw[:, :N_COLUMNS] < header['MAXLIN']
        center = image.orders.center(np.arange(N_COLUMNS))[RED_ORDER - 1]
        flat['patches'] = patch_corners(center, image.orders.order_heights[RED_ORDER - 1], image.wavelengths.data)
        return path, flat, None
    except Exception as e:
        return path, None, repr(e)


def cut_patches(data: np.ndarray, corners: Table) -> np.ndarray:
    """Stack the patches into an array of (patch, pixel)."""
    y, x = np.mgrid[:PATCH_SHAPE[0], :PATCH_SHAPE[1]]
    return data[corners['y'][:, np.newaxis] + y.ravel(), corners['x'][:, np.newaxis] + x.ravel()]


def surface_basis() -> np.ndarray:
    """2d Legendre terms up to a total degree of SURFACE_DEGREE, as (pixel, term)."""
    y, x = np.meshgrid(*[np.linspace(-1.0, 1.0, n) for n in PATCH_SHAPE], indexing='ij')
    terms = legvander2d(y.ravel(), x.ravel(), [SURFACE_DEGREE, SURFACE_DEGREE])
    y_degree, x_degree = np.divmod(np.arange(terms.shape[1]), SURFACE_DEGREE + 1)
    return terms[:, y_degree + x_degree <= SURFACE_DEGREE]


def remove_surface(patches: np.ndarray, reference: np.ndarray, others: list) -> list:
    """Residuals of the unweighted fit of reference * P(x, y) to each patch, and to each array in others."""
    orthonormal, _ = np.linalg.qr(reference[:, :, np.newaxis] * surface_basis())
    return [values - np.einsum('pij,pj->pi', orthonormal, np.einsum('pij,pi->pj', orthonormal, values))
            for values in (patches, *others)]


def patch_variances(residuals: np.ndarray) -> tuple:
    """Variance of each patch about its surface, and which patches are free of cosmic rays and bad pixels."""
    n_terms = surface_basis().shape[1]
    variance = (residuals ** 2).sum(axis=1) / (residuals.shape[1] - n_terms)
    return variance, np.abs(residuals).max(axis=1) < OUTLIER_CLIP * np.sqrt(variance)


def measure_pair(first: dict, second: dict) -> tuple:
    """Photon transfer points of one flat about another, and the offset between the two in pixels.

    shot_variance is divided by (1 + r) so that it is signal / g.

    The offset comes from the first order expansion A(x) = B(x + d) ~ B + d . grad B. The gradient is taken from a
    smoothed flat so that its own photon noise does not bias the offset to zero.
    """
    corners = first['patches']
    a, b = cut_patches(first['data'], corners), cut_patches(second['data'], corners)
    gradients = [cut_patches(gradient, corners) for gradient in np.gradient(gaussian_filter(second['data'], 1.0))]
    residuals, *gradients = remove_surface(a, b, gradients)
    variance, good = patch_variances(residuals)
    linear = np.logical_and(first['linear'], second['linear'])
    good = np.logical_and(good, cut_patches(linear, corners).all(axis=1))

    signal, ratio = a.mean(axis=1), a.mean(axis=1) / b.mean(axis=1)
    in_gain = np.logical_and(good, in_gain_region(corners['wavelength']))
    noise = np.sqrt(signal[in_gain])[:, np.newaxis]
    design = np.transpose([(ratio[in_gain, np.newaxis] * g[in_gain] / noise).ravel() for g in gradients])
    shift = np.linalg.lstsq(design, (residuals[in_gain] / noise).ravel(), rcond=None)[0]

    read_variance = first['read_noise'] ** 2 + (ratio * second['read_noise']) ** 2
    points = Table({'wavelength': corners['wavelength'], 'signal': signal,
                    'shot_variance': (variance - read_variance) / (1 + ratio)})
    return points[good], shift


def in_gain_region(wavelengths: np.ndarray) -> np.ndarray:
    return np.logical_and(wavelengths >= GAIN_WAVELENGTHS[0], wavelengths <= GAIN_WAVELENGTHS[1])


def gain_of(points: Table) -> float:
    return float(points['signal'].sum() / points['shot_variance'].sum())


def matched_pairs(flats: list) -> list:
    """Flats from the same camera, night, and slit with the same exposure time."""
    return [(first, second) for first, second in combinations(flats, 2)
            if all(first[key] == second[key] for key in ('camera', 'dayobs', 'slit'))
            and abs(first['exptime'] / second['exptime'] - 1) < MAX_EXPTIME_DIFFERENCE]


def bootstrap_error(pairs: Table, rng: np.random.Generator) -> float:
    """Standard deviation of the median gain over resamplings of the nights."""
    nights = [np.array(pairs['gain'][pairs['dayobs'] == night]) for night in np.unique(pairs['dayobs'])]
    medians = [np.median(np.concatenate([nights[i] for i in rng.integers(len(nights), size=len(nights))]))
               for _ in range(N_BOOTSTRAP)]
    return float(np.std(medians))


def binned_gain(points: Table, column: str, edges: np.ndarray, min_patches: int = 30) -> tuple:
    """Mean of column and the gain in bins of it."""
    centers, gains = [], []
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = points[np.logical_and(points[column] >= low, points[column] < high)]
        if len(in_bin) >= min_patches:
            centers.append(in_bin[column].mean())
            gains.append(gain_of(in_bin))
    return np.array(centers), np.array(gains)


def summarize_camera(flats: list, pairs: Table, rng: np.random.Generator) -> dict:
    """Read noise and gain of a camera from all of its flats and the pairs of them that line up."""
    used = pairs[pairs['used']]
    gain = float(np.median(used['gain']))
    read_noise = float(np.median([flat['read_noise'] for flat in flats]))
    return {'camera': flats[0]['camera'], 'n_flats': len(flats), 'n_pairs': len(used),
            'n_nights': len(np.unique(used['dayobs'])), 'gain': gain, 'gain_error': bootstrap_error(used, rng),
            'pair_scatter': float(np.std(used['gain'])), 'header_gain': flats[0]['header_gain'],
            'read_noise_adu': read_noise, 'read_noise': read_noise * gain,
            'row_read_noise': float(np.median([flat['row_read_noise'] for flat in flats])) * gain,
            'header_read_noise': flats[0]['header_read_noise']}


def style_axis(ax, xlabel: str, ylabel: str, title: str):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, loc='left', fontsize=10, color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(MUTED)


def plot_camera(summary: dict, pairs: Table, points: Table):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), layout='constrained')
    fig.suptitle(f'{summary["camera"]}: gain = {summary["gain"]:0.3f} ± {summary["gain_error"]:0.3f} e-/ADU '
                 f'(header {summary["header_gain"]:0.2f}), read noise = {summary["read_noise"]:0.2f} e- '
                 f'(header {summary["header_read_noise"]:0.2f})\n{summary["n_pairs"]} pairs on '
                 f'{summary["n_nights"]} nights from {summary["n_flats"]} flats', fontsize=11, color=INK)

    def reference_lines(ax):
        ax.axhline(summary['gain'], color=INK, lw=1.2, label='Measured')
        ax.axhline(summary['header_gain'], color=INK, lw=1.2, ls='--', label='Header')

    ax = axes[0, 0]
    blue = points[in_gain_region(points['wavelength'])]
    signal_edges = np.linspace(0.0, np.percentile(blue['signal'], 99.5), 13)
    signal, gain = binned_gain(blue, 'signal', signal_edges)
    ax.plot(signal, signal / gain, 'o', ms=6, color=BLUE, label='Pairs of flats')
    signal = np.array([0.0, signal_edges[-1]])
    ax.plot(signal, signal / summary['gain'], color=INK, lw=1.2, label='Measured gain')
    ax.plot(signal, signal / summary['header_gain'], color=INK, lw=1.2, ls='--', label='Header gain')
    style_axis(ax, 'Signal (ADU)', 'Variance - read noise² (ADU²)', 'Photon transfer curve')
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    ax.plot(*binned_gain(points, 'wavelength', np.arange(*DIAGNOSTIC_WAVELENGTHS, 100.0)), 'o-', ms=5, lw=1.5,
            color=BLUE, label='Pairs of flats')
    reference_lines(ax)
    ax.axvspan(*GAIN_WAVELENGTHS, color=GRID, alpha=0.5, lw=0, label='Used')
    style_axis(ax, 'Wavelength (Å)', 'Implied gain (e-/ADU)', 'Fringing pulls the gain down to the red')
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    for selection, color, label in ((~pairs['used'], MUTED, 'Not used'), (pairs['used'], BLUE, 'Used')):
        ax.plot(pairs['shift'][selection], pairs['gain'][selection], 'o', ms=5, alpha=0.7, mew=0, color=color,
                label=label)
    reference_lines(ax)
    ax.set_xscale('log')
    style_axis(ax, 'Offset between the two flats (pixels)', 'Gain (e-/ADU)', 'Flexure within a pair')
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    used = pairs[pairs['used']]
    nights = np.unique(used['dayobs'])
    ax.plot(np.searchsorted(nights, used['dayobs']), used['gain'], 'o', ms=5, alpha=0.7, mew=0, color=BLUE,
            label='Pair')
    reference_lines(ax)
    ax.set_xticks(range(len(nights)), nights, rotation=60, ha='right', fontsize=7)
    style_axis(ax, '', 'Gain (e-/ADU)', 'Stability from night to night')
    ax.legend(fontsize=8, frameon=False)
    return fig


def load_flats(paths: list, workers: int) -> list:
    flats = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for path, flat, error in pool.map(load_flat, paths):
            if error is not None:
                print(f'Skipping {os.path.basename(path)}: {error}', file=sys.stderr)
                continue
            flats.append(flat)
    return flats


def measure_pairs(flats: list) -> tuple:
    """One row per matched pair, and the photon transfer points of the pairs that line up."""
    rows, all_points = [], []
    for first, second in matched_pairs(flats):
        points, shift = measure_pair(first, second)
        blue = points[in_gain_region(points['wavelength'])]
        if len(blue) == 0:
            continue
        used = bool(np.hypot(*shift) < MAX_SHIFT)
        rows.append({'first': first['filename'], 'second': second['filename'], 'camera': first['camera'],
                     'dayobs': first['dayobs'], 'slit': first['slit'], 'exptime': first['exptime'],
                     'signal': float(np.median(blue['signal'])), 'n_patches': len(blue), 'shift_y': shift[0],
                     'shift_x': shift[1], 'shift': float(np.hypot(*shift)), 'gain': gain_of(blue), 'used': used})
        if used:
            all_points.append(points)
    if not all_points:
        raise SystemExit(f'No pairs of {flats[0]["camera"]} flats are within {MAX_SHIFT} pixels of each other.')
    return Table(rows=rows), vstack(all_points)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4, help='Number of parallel workers (default 4)')
    parser.add_argument('--glob', default=os.path.join(RAW_DIR, '*w00*.fits*'), help='Raw lamp flats to measure')
    parser.add_argument('--skip-download', action='store_true', help='Only use the raw flats already on disk')
    parser.add_argument('--output', default='gain_characterization.pdf')
    parser.add_argument('--csv', default='gain_characterization.csv')
    parser.add_argument('--frames-csv', default='gain_characterization_frames.csv')
    args = parser.parse_args()

    flats = load_flats(raw_frame_paths(args.glob, args.skip_download, suffix='w00'), args.workers)
    frame_columns = ('filename', 'camera', 'dayobs', 'slit', 'exptime', 'bias', 'read_noise', 'row_read_noise')
    Table(rows=[{column: flat[column] for column in frame_columns} for flat in flats]).write(
        args.frames_csv, overwrite=True)

    rng = np.random.default_rng(81231)
    pair_tables = []
    with PdfPages(args.output) as pdf:
        for camera in sorted({flat['camera'] for flat in flats}):
            camera_flats = [flat for flat in flats if flat['camera'] == camera]
            pairs, points = measure_pairs(camera_flats)
            summary = summarize_camera(camera_flats, pairs, rng)
            pair_tables.append(pairs)
            fig = plot_camera(summary, pairs, points)
            pdf.savefig(fig)
            plt.close(fig)
            print(f'{camera}: {summary["n_flats"]} flats, {summary["n_pairs"]} of {len(pairs)} pairs used on '
                  f'{summary["n_nights"]} nights\n'
                  f'  gain        {summary["gain"]:0.3f} ± {summary["gain_error"]:0.3f} e-/ADU '
                  f'(header {summary["header_gain"]:0.2f}, scatter between pairs {summary["pair_scatter"]:0.3f})\n'
                  f'  read noise  {summary["read_noise"]:0.2f} e- = {summary["read_noise_adu"]:0.3f} ADU '
                  f'(header {summary["header_read_noise"]:0.2f} e-, within rows {summary["row_read_noise"]:0.2f} e-)\n'
                  f'  photon variance is underestimated by a factor of '
                  f'{summary["header_gain"] / summary["gain"]:0.3f} with the header gain')
    vstack(pair_tables).write(args.csv, overwrite=True)
    print(f'Wrote {args.output}, {args.csv}, and {args.frames_csv}')
