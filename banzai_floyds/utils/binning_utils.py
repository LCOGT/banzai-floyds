from astropy.table import Table, vstack
import numpy as np
from scipy.special import ndtr


def wavelength_bins(wavelength: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The center and width of the bin each wavelength falls in, both zero for a wavelength outside the bins."""
    bin_number = np.digitize(wavelength, edges)
    # Append the first and last bin centers as zero to flag that the
    # edge pixels aren't in a bin
    centers = np.hstack([0, (edges[1:] + edges[:-1]) / 2.0, 0])
    widths = np.hstack([0, edges[1:] - edges[:-1], 0])
    return centers[bin_number], widths[bin_number]


def gaussian_smoother_with_errors(
    wavelength: np.ndarray, binwidth: np.ndarray, lower_edges: np.ndarray,
    upper_edges: np.ndarray, kernel_sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the linear operator to smooth data with a Gaussian kernel, propagating

    Returns
    -------
    W : np.ndarray
        Shape (number of bins, number of samples).
    c : np.ndarray
        The coverage of each bin.
    """
    upper_offset = upper_edges[:, np.newaxis] - wavelength[np.newaxis, :]
    lower_offset = lower_edges[:, np.newaxis] - wavelength[np.newaxis, :]
    if kernel_sigma > 0.0:
        enclosed = ndtr(upper_offset / kernel_sigma) - ndtr(lower_offset / kernel_sigma)
    else:
        half_width = binwidth[np.newaxis, :] / 2.0
        overlap = np.minimum(upper_offset, half_width) - np.maximum(lower_offset, -half_width)
        enclosed = np.clip(overlap, 0.0, None) / binwidth[np.newaxis, :]
    weights = enclosed * binwidth[np.newaxis, :] / (upper_edges - lower_edges)[:, np.newaxis]
    coverage = weights.sum(axis=1)
    operator = np.zeros_like(weights)
    covered = coverage > 0.0
    operator[covered] = weights[covered] / coverage[covered, np.newaxis]
    return operator, coverage


def bin_data(data, uncertainty, wavelengths, orders, mask=None):
    if mask is None:
        mask = np.zeros_like(data, dtype=int)
    binned_data = None
    x2d, y2d = np.meshgrid(np.arange(data.shape[1]), np.arange(data.shape[0]))
    for order_id, order_bins in zip(orders.order_ids, wavelengths.bin_edges):
        in_order = orders.data == order_id

        y_order = y2d[in_order] - orders.center(x2d[in_order])[order_id - 1]
        data_table = Table({'data': data[in_order], 'uncertainty': uncertainty[in_order],
                            'mask': mask[in_order], 'wavelength': wavelengths.data[in_order],
                            'x': x2d[in_order], 'y': y2d[in_order], 'y_order': y_order})
        bin_centers, bin_widths = wavelength_bins(data_table['wavelength'], order_bins)
        data_table['order_wavelength_bin'] = bin_centers
        data_table['order_wavelength_bin_width'] = bin_widths
        data_table['order'] = order_id
        if binned_data is None:
            binned_data = data_table
        else:
            binned_data = vstack([binned_data, data_table])
    return binned_data.group_by(('order', 'order_wavelength_bin'))


def rebin_data_combined(binned_data, wavelengths):
    bin_centers, bin_widths = wavelength_bins(binned_data['wavelength'], wavelengths.combined_bin_edges)
    binned_data['wavelength_bin'] = bin_centers
    binned_data['wavelength_bin_width'] = bin_widths
    return binned_data.group_by('wavelength_bin')
