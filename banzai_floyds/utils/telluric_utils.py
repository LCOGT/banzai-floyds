import numpy as np
import functools
import importlib.resources
from collections.abc import Sequence
from astropy.io import ascii, fits
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from banzai_floyds.utils.fitting_utils import robust_linear_fit, robust_least_squares, parameter_variances
import os


TELLURIC_TEMPLATE = ascii.read(os.path.join(importlib.resources.files('banzai_floyds'), 'data', 'telluric.dat'))

# These regions were pulled from examining TelFit (Gulikson+14,
# https://iopscience.iop.org/article/10.1088/0004-6256/148/3/53)
# plots and comparing to MoelcFit (Smette+15, 10.1051/0004-6361/201423932)
# Also see Matheson et al. 2000, AJ 120, 1499
# I had to be pretty judicious on my choice of telluric regions so that there were anchor points for all the
# polynomial fits.
# In principle, we could also use telfit to fit the telluric absorption but that will be slower. See
# Gullikson et al. 2014, AJ 148, 53
TELLURIC_REGIONS = [{'wavelength_min': 5000.0, 'wavelength_max': 5155.0, 'molecule': 'O2'},
                    {'wavelength_min': 5370.0, 'wavelength_max': 5545.0, 'molecule': 'O2'},
                    {'wavelength_min': 5655.0, 'wavelength_max': 5815.0, 'molecule': 'O2'},
                    {'wavelength_min': 5850.0, 'wavelength_max': 6050.0, 'molecule': 'H2O'},
                    {'wavelength_min': 6220.0, 'wavelength_max': 6400.0, 'molecule': 'O2'},
                    {'wavelength_min': 6400.0, 'wavelength_max': 6700.0, 'molecule': 'H2O'},
                    {'wavelength_min': 6800.0, 'wavelength_max': 7100.0, 'molecule': 'O2'},
                    {'wavelength_min': 7100.0, 'wavelength_max': 7500.0, 'molecule': 'H2O'},
                    {'wavelength_min': 7580.0, 'wavelength_max': 7770.0, 'molecule': 'O2'},
                    {'wavelength_min': 7800.0, 'wavelength_max': 8690.0, 'molecule': 'H2O'},
                    {'wavelength_min': 8730.0, 'wavelength_max': 9960.0, 'molecule': 'H2O'},
                    {'wavelength_min': 10500.0, 'wavelength_max': 12500.0, 'molecule': 'H2O'}]

# Parameters of the telluric model, named by the keyword each is saved under in the TELLURIC extension
PARAMETERS = ('O2COLUMN', 'PWV', 'TELSHIFT', 'TELSIGMA')
TELLURIC_KEYWORDS = {'O2COLUMN': 'Zenith dry air column based on altitude model',
                     'PWV': '[mm] best fit Zenith precipitable water vapor',
                     'TELSHIFT': '[Angstrom] Offset of the telluric lines',
                     'TELSIGMA': '[Angstrom] Gaussian sigma of the telluric lines',
                     'AIRMASS': 'Airmass the telluric columns are along'}
PARAMETER_BOUNDS = {'O2COLUMN': (0.5, 1.5), 'PWV': (0.05, 60.0), 'TELSHIFT': (-np.inf, np.inf),
                    'TELSIGMA': (1.0, 30.0)}
# Extension of each absorber in the telluric grid, and the parameter that is its zenith column
ABSORBERS = {'O2': 'O2COLUMN', 'H2O': 'PWV'}
TELLURIC_GRID_FILE = os.path.join(importlib.resources.files('banzai_floyds'), 'data', 'telluric_grid.fits.gz')


def estimate_telluric(wavelength, lsf_sigma: float, telluric_model=None):
    """Telluric transmission at `wavelength`, from `telluric_model` or else the default model at the
    instrument resolution, `lsf_sigma` (Angstroms)."""
    if telluric_model is None:
        # Load the default telluric absorption model from Matheson 2000
        telluric_model = TELLURIC_TEMPLATE.copy()
        # Convolve with the resolution of FLOYDS
        sampling = np.median(np.diff(telluric_model['wavelength']))
        telluric_model['telluric'] = gaussian_filter1d(telluric_model['telluric'], lsf_sigma / sampling,
                                                       mode='constant', cval=1.0)
    return np.interp(wavelength, telluric_model['wavelength'], telluric_model['telluric'], right=1.0, left=1.0)


class TelluricGrid:
    """
    Transmission of one site through slant columns of dry air and of water, from line-by-line models
    (LBLRTM, Clough et al. 2005, JQSRT 91, 233, through TelFit, Gullikson et al. 2014, AJ 148, 53) convolved to a
    resolution finer than FLOYDS. Made by scripts/make_telluric_grid.py.
    """
    def __init__(self, hdus: fits.HDUList, site: str):
        self._splines = {}
        self._ln_column_ranges = {}
        for absorber in ABSORBERS:
            hdu = hdus[f'{site.upper()}_{absorber}']
            ln_columns = hdu.header['CRVAL2'] + hdu.header['CDELT2'] * np.arange(hdu.data.shape[0])
            self._splines[absorber] = CubicSpline(ln_columns, np.log(hdu.data.astype(float)), axis=0)
            self._ln_column_ranges[absorber] = (ln_columns[0], ln_columns[-1])
        self._sampling = hdu.header['CDELT1']
        self._wavelength = hdu.header['CRVAL1'] + self._sampling * np.arange(hdu.data.shape[1])
        self._resolution = hdu.header['RESOLUT']

    @property
    def wavelength(self) -> np.ndarray:
        return self._wavelength

    @property
    def sampling(self) -> float:
        return self._sampling

    @property
    def resolution(self) -> float:
        return self._resolution

    def transmission(self, slant_columns: dict[str, float]) -> np.ndarray:
        """Transmission at `wavelength` through the slant column of each of the ABSORBERS."""
        log_transmission = sum(self._splines[absorber](np.clip(np.log(column), *self._ln_column_ranges[absorber]))
                               for absorber, column in slant_columns.items())
        return np.exp(log_transmission)


@functools.cache
def telluric_grid(site: str) -> TelluricGrid:
    with fits.open(TELLURIC_GRID_FILE) as hdus:
        return TelluricGrid(hdus, site)


def telluric_transmission(wavelength: np.ndarray, parameters: dict, site: str) -> np.ndarray:
    """
    Telluric transmission of a point source.

        T(lambda) = [G(sigma) * T_site(X a, X w)](lambda - delta)

    with T_site the transmission through slant columns of dry air and water (`TelluricGrid`), X the AIRMASS,
    a the zenith dry air column relative to the site model (O2COLUMN), w the zenith precipitable water vapor
    (PWV), G a Gaussian that brings the grid to a sigma of TELSIGMA, and delta (TELSHIFT) the offset of the
    lines compared to the arc wavelength solution.

    The columns scale the line-by-line optical depths before the convolution, so the saturated bands (the A band and
    the 9400 A water band) and the weak ones each grow with the column as they physically do.
    """
    grid = telluric_grid(site)
    transmission = grid.transmission({absorber: parameters[name] * parameters['AIRMASS']
                                      for absorber, name in ABSORBERS.items()})
    sigma = np.sqrt(max(parameters['TELSIGMA'] ** 2.0 - grid.resolution ** 2.0, 0.0))
    # gaussian_filter1d returns NaN for a zero width
    if sigma > 0.0:
        transmission = gaussian_filter1d(transmission, sigma / grid.sampling, mode='nearest')
    return np.interp(wavelength - parameters['TELSHIFT'], grid.wavelength, transmission, left=1.0, right=1.0)


def fit_telluric(wavelength: np.ndarray, log_flux: np.ndarray, log_flux_error: np.ndarray,
                 continuum: np.ndarray, initial_guess: dict, params: Sequence[str], site: str, priors: dict = None,
                 shift_range: float = None, clip_sigma: float = 4.0) -> tuple[dict, dict]:
    """
    Fit the telluric model under a spectrum, ln f = C(lambda) + ln T(lambda).

    Parameters
    ----------
    wavelength : array
        Wavelengths of the pixels to fit.
    log_flux, log_flux_error : array
        Log of the spectrum and its uncertainty, sigma_f / f.
    continuum : array, shape (n_points, n_terms)
        Basis functions of the continuum C at `wavelength`, e.g. a B-spline design matrix. For a
        standard over its reference flux the continuum is the instrument response.
    initial_guess : dict
        Starting values of all of the parameters, and the AIRMASS.
    params : sequence of str
        The parameters to fit. The others are held at their starting values.
    site : str
        Site whose telluric grid the model is drawn from.
    priors : dict
        (mean, sigma) of a Gaussian prior on any of the free parameters.
    shift_range : float
        If given and TELSHIFT is free, the shift is kept within +- this and started from the best of
        a scan across that range, as the lines can sit further from the starting value than they
        are wide.
    clip_sigma : float
        Outlier rejection, see `robust_least_squares`.

    Returns
    -------
    (parameters, uncertainties) : the best fit values of all of the parameters, and the 1-sigma
    uncertainties of the free ones.
    """
    initial_guess = dict(initial_guess)
    params = list(params)
    priors = {name: prior for name, prior in (priors or {}).items() if name in params}
    bounds = dict(PARAMETER_BOUNDS)
    n_continuum = continuum.shape[1]

    if shift_range is not None and 'TELSHIFT' in params:
        bounds['TELSHIFT'] = (-shift_range, shift_range)
        shift_mean, shift_sigma = priors.get('TELSHIFT', (0.0, np.inf))
        shifts = np.arange(-shift_range, shift_range + 1.0, 1.0)
        chi2 = np.zeros(len(shifts))
        for i, shift in enumerate(shifts):
            log_transmission = np.log(telluric_transmission(wavelength, {**initial_guess, 'TELSHIFT': shift}, site))
            coefficients, used = robust_linear_fit(continuum, log_flux - log_transmission, log_flux_error,
                                                   clip_sigma=clip_sigma)
            residuals = (log_flux - log_transmission - continuum @ coefficients) / log_flux_error
            chi2[i] = (np.sum(residuals[used] ** 2.0) + ((shift - shift_mean) / shift_sigma) ** 2.0) / used.sum()
        initial_guess['TELSHIFT'] = float(shifts[np.argmin(chi2)])

    def model_log_transmission(values):
        return np.log(telluric_transmission(wavelength, {**initial_guess, **dict(zip(params, values))}, site))

    def model_residuals(values):
        return (log_flux - continuum @ values[:n_continuum]
                - model_log_transmission(values[n_continuum:])) / log_flux_error

    start = np.array([np.clip(initial_guess[name], *bounds[name]) for name in params])
    continuum_start, _ = robust_linear_fit(continuum, log_flux - model_log_transmission(start), log_flux_error,
                                           clip_sigma=clip_sigma)
    lower = np.concatenate([np.full(n_continuum, -np.inf), [bounds[name][0] for name in params]])
    upper = np.concatenate([np.full(n_continuum, np.inf), [bounds[name][1] for name in params]])
    fit, used = robust_least_squares(model_residuals, np.concatenate([continuum_start, start]), (lower, upper),
                                     huber_scale=6.0, clip_sigma=clip_sigma,
                                     priors={n_continuum + params.index(name): prior for name, prior in priors.items()})
    best_fit = {**initial_guess, **{name: float(value) for name, value in zip(params, fit.x[n_continuum:])}}
    variances = parameter_variances(fit, n_rejected=np.sum(np.logical_not(used)))
    return best_fit, dict(zip(params, np.sqrt(variances[n_continuum:])))
