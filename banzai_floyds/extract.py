from banzai.stages import Stage
import numpy as np
from astropy.table import Table
from banzai.logs import get_logger
from banzai_floyds.utils.binning_utils import rebin_data_combined, gaussian_smoother_with_errors
from banzai_floyds.utils.flux_utils import sensitivity_correction
from banzai_floyds.utils.fitting_utils import poisson_model_uncertainty
from banzai_floyds.utils.fitting_utils import robust_least_squares


logger = get_logger()


def set_extraction_region(image, default_window):
    if not image.extraction_windows:
        window = [-default_window, default_window]
        image.extraction_windows = [window, window]
    image.binned_data['extraction_window'] = False
    for order_id in [2, 1]:
        in_order = image.binned_data['order'] == order_id
        data = image.binned_data[in_order]
        extraction_region = image.extraction_windows[order_id - 1]
        # An order with no profile has a profile_sigma of zero and nothing to extract
        this_extract_window = data['profile_sigma'] > 0.0
        this_extract_window = np.logical_and(data['y_profile'] >= extraction_region[0] * data['profile_sigma'],
                                             this_extract_window)
        this_extract_window = np.logical_and(
            data['y_profile'] <= extraction_region[1] * data['profile_sigma'], this_extract_window
        )
        image.binned_data['extraction_window'][in_order] = this_extract_window
    for order in [1, 2]:
        this_extract_window = image.extraction_windows[order - 1]
        image.meta[f'XTRTW{order}0'] = (
            this_extract_window[0], f'Extraction window minimum in profile sigma for order {order}'
        )
        image.meta[f'XTRTW{order}1'] = (
            this_extract_window[1], f'Extraction window maximum in profile sigma for order {order}'
        )


def _group_sum(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.add.reduceat(values, indices[:-1])


def _linear_extraction(coefficients: np.ndarray, signal: np.ndarray, background: np.ndarray,
                       uncertainty: np.ndarray, weights: np.ndarray,
                       indices: np.ndarray) -> dict[str, np.ndarray]:
    """f = Σ a (d - b) / Σ a P and σ_f = sqrt(Σ a² σ²) / Σ a P for each group, NaN where Σ a P = 0."""
    normalization = _group_sum(coefficients * weights, indices)
    good = normalization > 0
    totals = {'flux': _group_sum(coefficients * signal, indices),
              'error': np.sqrt(_group_sum((coefficients * uncertainty) ** 2, indices)),
              'background': _group_sum(coefficients * background, indices)}
    results = {}
    for quantity, total in totals.items():
        results[quantity] = np.full(len(normalization), np.nan)
        results[quantity][good] = total[good] / normalization[good]
    return results


def _extract_bins(binned_data: Table, bin_key: str, data_keyword: str, background_key: str, uncertainty_key: str,
                  weights_key: str, optimal: bool = True) -> tuple[np.ndarray, dict]:
    indices = binned_data.groups.indices
    in_window = np.asarray(binned_data['extraction_window'], dtype=bool)
    weights = np.asarray(binned_data[weights_key], dtype=float)
    # Cut any bins that don't include the profile center. If the weights are small (i.e. we only caught the edge
    # of the profile), this blows up numerically. The threshold here is a little arbitrary. It needs to be small
    # enough to not have numerical artifacts but large enough to not reject broad profiles.
    window_peak = np.maximum.reduceat(np.where(in_window, weights, 0.0), indices[:-1])
    hits_profile = window_peak >= 5e-3

    use = np.logical_and(in_window, binned_data['mask'] == 0)
    background = np.where(use, binned_data[background_key], 0.0)
    signal = np.where(use, binned_data[data_keyword], 0.0) - background
    uncertainty = np.where(use, binned_data[uncertainty_key], 0.0)
    profile = np.where(use, weights, 0.0)
    coefficients = {'unweighted': use.astype(float)}
    if optimal:
        coefficients['optimal'] = np.zeros(len(use))
        coefficients['optimal'][use] = profile[use] / uncertainty[use] ** 2
    extractions = {weighting: _linear_extraction(a, signal, background, uncertainty, profile, indices)
                   for weighting, a in coefficients.items()}
    return hits_profile, extractions


def extract(binned_data: Table, bin_key: str = 'order_wavelength_bin', data_keyword: str = 'data',
            background_key: str = 'background', background_out_key: str = 'background',
            uncertainty_key: str = 'uncertainty',
            flux_keyword: str = 'fluxraw', flux_error_key: str = 'fluxrawerr', weights_key: str = 'weights',
            include_order: bool = True) -> Table:
    """
    Optimal and unweighted extractions of each wavelength bin.

    f = Σ a (d - b) / Σ a P,  σ_f² = Σ a² V / (Σ a P)²

    summed over the unmasked pixels in the extraction window, with V the variance of the model rather than of
    the data. The optimal extraction (Horne 1986) uses a = P / V, so σ_f² = 1 / Σ P² / V. The unweighted
    extraction has a = 1; dividing by Σ P normalizes the flux making the weighted and unweighted extractions
    comparable.

    Parameters
    ----------
    binned_data : Table
        Pixels grouped by wavelength bin with 'order', 'mask', and 'extraction_window' columns
    uncertainty_key : str
        Column of the uncertainties from the model (`horne_uncertainty`), V = σ², which set the optimal weights
        and the errors
    flux_keyword, flux_error_key, background_out_key : str
        Output column names, each written with an '_optimal' and an '_unweighted' suffix

    Returns
    -------
    Table
        One row per wavelength bin that caught the profile. Bins with no unmasked pixels to extract are NaN with
        mask = 1.
    """
    # Each pixel is the integral of the flux over the full area of the pixel.
    # We want the average at the center of the pixel (where the wavelength is well-defined).
    # Apparently if you integrate over a pixel, the integral and the average are the same,
    #   so we can treat the pixel value as being the average at the center of the pixel to first order.
    hits_profile, extractions = _extract_bins(binned_data, bin_key, data_keyword, background_key, uncertainty_key,
                                              weights_key)
    first_rows = binned_data.groups.indices[:-1]
    wavelength_bins = np.asarray(binned_data[bin_key])[first_rows]
    orders = np.asarray(binned_data['order'])[first_rows]
    # Skip pixels that don't fall into a bin we are going to extract
    in_bin = wavelength_bins != 0
    skipped = np.logical_and(in_bin, np.logical_not(hits_profile))
    for order in np.unique(orders[skipped]):
        # These bins are silently missing from the extracted spectrum, which usually means the
        # profile is not where the flux is
        logger.warning(f'Skipped {np.sum(orders[skipped] == order)} wavelength bins in order {order} '
                       'that missed the profile')

    keep = np.logical_and(in_bin, hits_profile)
    results = Table({'wavelength': wavelength_bins[keep],
                     'binwidth': np.asarray(binned_data[bin_key + '_width'])[first_rows][keep]})
    if include_order:
        results['order'] = orders[keep]
    for weighting in ['optimal', 'unweighted']:
        for quantity, key in [('flux', flux_keyword), ('error', flux_error_key), ('background', background_out_key)]:
            results[f'{key}_{weighting}'] = extractions[weighting][quantity][keep]
    results['mask'] = np.isnan(results[f'{flux_keyword}_optimal']).astype(int)
    return results


def horne_uncertainty(binned_data: Table, read_noise: float,
                      fringe_correction: np.ndarray | float = 1.0) -> np.ndarray:
    """
    The uncertainty of each pixel from the model f P + b rather than from its own counts (Horne 1986).

    Weights from each pixel's own counts favor pixels that fluctuated low, which biases faint fluxes low. f is the
    unweighted extraction, which does not depend on the weights.
    """
    hits_profile, extractions = _extract_bins(binned_data, 'order_wavelength_bin', 'data', 'background',
                                              'uncertainty', 'weights', optimal=False)
    flux = extractions['unweighted']['flux']
    bin_flux = np.zeros(len(flux))
    good = np.logical_and(hits_profile, np.isfinite(flux))
    bin_flux[good] = flux[good]
    pixel_flux = np.repeat(bin_flux, np.diff(binned_data.groups.indices))
    return poisson_model_uncertainty(pixel_flux * binned_data['weights'] + binned_data['background'], read_noise,
                                     fringe_correction)


class Extractor(Stage):
    DEFAULT_EXTRACT_WINDOW = 3.0

    def do_stage(self, image):
        # Nothing was found in the slit. Hand the frame back untouched rather than raising on the
        # missing profile columns, which banzai would turn into the frame being dropped from the
        # reduction with no product written at all.
        if image.profile_fits is None:
            logger.warning('No object was detected, so there is nothing to extract.', image=image)
            return image
        set_extraction_region(image, self.DEFAULT_EXTRACT_WINDOW)
        fringe_correction = image.fringe_correction[image.binned_data['y'], image.binned_data['x']]
        image.binned_data['uncertainty'] = horne_uncertainty(image.binned_data, image.primary_hdu.read_noise,
                                                             fringe_correction)
        to_extract = image.binned_data
        if image.object_orders is not None:
            to_extract = to_extract[np.isin(to_extract['order'], image.object_orders)]
            to_extract = to_extract.group_by(('order', 'order_wavelength_bin'))
        image.extracted = extract(to_extract)
        return image


def order_scale(extracted: Table, overlap: tuple[float, float], lsf_sigmas: tuple[float, float],
                reference_order: int = 1, scaled_order: int = 2, flux_key: str = 'flux_optimal',
                error_key: str = 'fluxerror_optimal', min_bins: int = 10,
                min_coverage: float = 0.99) -> tuple[float, float] | None:
    """
    Find the scale factor to match the flux in each order in the overlapping wavelength region.

    Parameters
    ----------
    extracted : Table
        The per order extraction, with 'wavelength', 'binwidth', 'order' and 'mask' columns.
    overlap : tuple[float, float]
        The wavelength range both orders cover.
    lsf_sigmas : tuple[float, float]
        Gaussian sigma of the line spread function (Angstroms) of the reference and the scaled order.
    reference_order : int
        The order to scale onto.
    scaled_order : int
        The order to be scaled.
    flux_key : str
        The column name for the flux.
    error_key : str
        The column name for the flux uncertainty.
    min_bins : int
        Minimum number of reference bins in the overlap required to compute the scale.
    min_coverage : float
        Minimum fraction of a reference bin's smoothing kernel the scaled order's good samples have to fill.

    Returns
    -------
    (s, σ_s), or None if fewer than `min_bins` reference bins in the overlap have both orders.

    Notes
    -----
    The blue order resolves lines the red order does not, so it is first smoothed to the red order's resolution,
    with a Gaussian of σ_k² = σ_ref² - σ_scaled², and averaged over each reference bin's own edges
    (`gaussian_smoother_with_errors`).
    """
    reference_sigma, scaled_sigma = lsf_sigmas
    kernel_sigma = np.sqrt(max(reference_sigma ** 2.0 - scaled_sigma ** 2.0, 0.0))
    good = np.logical_and(extracted['mask'] == 0, np.isfinite(extracted[flux_key]))
    good = np.logical_and(good, extracted[error_key] > 0.0)
    in_overlap = np.logical_and(extracted['wavelength'] > overlap[0], extracted['wavelength'] < overlap[1])
    in_kernel = np.logical_and(extracted['wavelength'] > overlap[0] - 5.0 * kernel_sigma,
                               extracted['wavelength'] < overlap[1] + 5.0 * kernel_sigma)
    reference = extracted[np.logical_and(np.logical_and(good, in_overlap), extracted['order'] == reference_order)]
    scaled = extracted[np.logical_and(np.logical_and(good, in_kernel), extracted['order'] == scaled_order)]
    if len(reference) < min_bins or len(scaled) == 0:
        return None
    operator, coverage = gaussian_smoother_with_errors(
        np.asarray(scaled['wavelength'], dtype=float),
        np.asarray(scaled['binwidth'], dtype=float),
        np.asarray(reference['wavelength'] - reference['binwidth'] / 2.0),
        np.asarray(reference['wavelength'] + reference['binwidth'] / 2.0),
        kernel_sigma
    )
    covered = coverage >= min_coverage
    if covered.sum() < min_bins:
        return None
    operator = operator[covered]
    scaled_error = np.asarray(scaled[error_key], dtype=float)
    flux = operator @ np.asarray(scaled[flux_key], dtype=float)
    flux_covariance = (operator * scaled_error ** 2.0) @ operator.T
    flux_error = np.sqrt(np.diag(flux_covariance))
    reference_flux = np.asarray(reference[flux_key][covered], dtype=float)
    reference_error = np.asarray(reference[error_key][covered], dtype=float)

    def residuals(parameters):
        scale = parameters[0]
        return (reference_flux - scale * flux) / np.sqrt(reference_error ** 2.0 + scale ** 2.0 * flux_error ** 2.0)

    reference_weights = reference_error ** -2.0
    initial_guess = np.sum(reference_flux * flux * reference_weights) / np.sum(flux ** 2.0 * reference_weights)
    fit, used = robust_least_squares(residuals, [max(initial_guess, 1e-3)], bounds=([0.0], [np.inf]))
    scale = float(fit.x[0])
    flux, reference_flux, reference_error = flux[used], reference_flux[used], reference_error[used]
    covariance = np.diag(reference_error ** 2.0) + scale ** 2.0 * flux_covariance[np.ix_(used, used)]
    gradient = flux / (reference_error ** 2.0 + scale ** 2.0 * flux_error[used] ** 2.0)
    residual = reference_flux - scale * flux
    chi2 = residual @ np.linalg.solve(covariance, residual)
    variance = gradient @ covariance @ gradient / (gradient @ flux) ** 2.0 * chi2 / max(used.sum() - 1, 1)
    return scale, float(np.sqrt(variance))


class CombinedExtractor(Stage):
    """
    Combine the orders into one spectrum, after scaling the blue order onto the red where they overlap.

    The orders' sensitivities are not expected to agree closely, so whatever scale matches the calibrated fluxes in
    the overlap is applied to the blue order's counts.
    """
    def do_stage(self, image):
        # Nothing was extracted because no object was detected. The 2d frame is still written out.
        if image.extracted is None:
            return image
        # rebin the data without order using the new wavelength bins
        image.binned_data = rebin_data_combined(image.binned_data, image.wavelengths)
        telluric_model = np.interp(image.binned_data['wavelength'], image.telluric['wavelength'],
                                   image.telluric['telluric'], left=1.0, right=1.0)
        calibration = sensitivity_correction(image.binned_data['wavelength'], image.binned_data['order'],
                                             image.sensitivity, image.elevation, image.airmass, image.exptime)
        calibration /= telluric_model
        for raw_key, flux_key in [('data', 'flux'), ('uncertainty', 'fluxerror'), ('background', 'flux_background')]:
            image.binned_data[flux_key] = image.binned_data[raw_key] * calibration

        extracted_orders = np.unique(image.extracted['order'])
        scale = 1.0
        if len(extracted_orders) == 2:
            overlap = (max(domain[0] for domain in image.wavelengths.wavelength_domains),
                       min(domain[1] for domain in image.wavelengths.wavelength_domains))
            lsf_sigmas = (image.wavelengths.lsf_sigma_angstroms(1), image.wavelengths.lsf_sigma_angstroms(2))
            measured = order_scale(image.extracted, overlap, lsf_sigmas)
            if measured is not None:
                scale, scale_error = measured
                image.meta['L1ORDSCE'] = (round(scale_error, 4), 'Uncertainty of the order scale')
        image.meta['L1ORDSCL'] = (round(scale, 4), 'Scale applied to the blue order to match the red')
        order_2 = image.binned_data['order'] == 2
        for key in ['flux', 'fluxerror', 'flux_background']:
            image.binned_data[key][order_2] *= scale
        to_combine = image.binned_data[np.isin(image.binned_data['order'], extracted_orders)]
        image.spectrum = extract(to_combine.group_by('wavelength_bin'), bin_key='wavelength_bin', data_keyword='flux',
                                 background_key='flux_background', uncertainty_key='fluxerror',
                                 flux_keyword='flux', flux_error_key='fluxerror', include_order=False)
        return image
