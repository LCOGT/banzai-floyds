"""
Build the line-by-line telluric transmission grid that `banzai_floyds.utils.telluric_utils` interpolates.

LBLRTM (Clough et al. 2005, JQSRT 91, 233) is run through TelFit (Gullikson et al. 2014, AJ 148, 53) at zenith for
each FLOYDS site, once for dry air (every molecule but water) and once for water alone. 
Columns are relative to the site's dry air at zenith (O2) and precipitable water vapor in mm (H2O), both along the
line of sight. Wavelengths are in air.

Needs TelFit with LBLRTM built (pip install banzai-floyds[telluric], which needs a fortran compiler):

    python scripts/make_telluric_grid.py --output banzai_floyds/data/telluric_grid.fits.gz
"""
import argparse
import os
import re
import sys
import types

import numpy as np
from astropy.io import fits
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

# TelFit's FittingUtilities imports pysynphot, which does not import under numpy 2. MakeModel only uses it to
# resample onto a wavegrid, which is never passed here.
sys.modules.setdefault('FittingUtilities', types.ModuleType('FittingUtilities'))
from MakeModel import Modeler  # noqa: E402

# Median WMSPRES (hPa) and WMSTEMP of the FLOYDS frames, and HEIGHT (km) and LATITUDE, at each site
SITES = {'ogg': {'pressure': 711.3, 'temperature': 283.7, 'alt': 3.0506, 'lat': 20.7069},
         'coj': {'pressure': 892.0, 'temperature': 284.85, 'alt': 1.130, 'lat': -31.2728}}
WAVELENGTH_RANGE = (4800.0, 10600.0)
# Extra Angstroms computed past each end so the convolution has no edge
MARGIN = 50.0
RESOLUTION = 1.0
SAMPLING = 0.5
# Box the line-by-line spectrum is averaged in before convolving: far narrower than RESOLUTION
BIN_WIDTH = 0.05
# Ln column steps. The grid only ever scales the reference up, so the lowest columns set the references
O2_COLUMNS = np.exp(np.arange(np.log(0.5), np.log(5.0) + 0.05, 0.1))
PWV_COLUMNS = np.exp(np.arange(np.log(0.05), np.log(200.0) + 0.075, 0.15))
# The cores of the A band saturate the single precision transmission at the full column
O2_REFERENCE = 0.1
PWV_REFERENCE = 0.05
MIN_TRANSMISSION = 1e-30
# Molecules per cm^2 in 1 mm of precipitable water: 0.1 g cm^-2 / 18.015 g mol^-1 * N_A
WATER_MOLECULES_PER_MM = 0.1 / 18.015 * 6.02214076e23
# TelFit's default mixing ratios (ppmv) of everything but water, which all scale with the dry air column
DRY_AIR = {'co2': 368.5, 'o3': 3.9e-2, 'n2o': 0.32, 'co': 0.14, 'ch4': 1.8, 'o2': 2.1e5, 'no': 1.1e-19, 'so2': 1e-4,
           'no2': 1e-4, 'nh3': 1e-4, 'hno3': 5.6e-4}
DRY_REFERENCE = {name: ppmv * O2_REFERENCE for name, ppmv in DRY_AIR.items()}
WATER_ONLY = {name: 0.0 for name in DRY_AIR}


def run_lblrtm(modeler: Modeler, site: dict, humidity: float, molecules: dict,
               wavelength_range: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Line-by-line zenith transmission at `site` between `wavelength_range` (air Angstroms), ascending."""
    model = modeler.MakeModel(pressure=site['pressure'], temperature=site['temperature'], angle=0.0,
                              humidity=humidity, lat=site['lat'], alt=site['alt'],
                              lowfreq=1e8 / wavelength_range[1], highfreq=1e8 / wavelength_range[0], **molecules)
    wavelength = np.array(model.x) * 10.0
    order = np.argsort(wavelength)
    return wavelength[order], np.array(model.y)[order]


def water_column(modeler: Modeler) -> float:
    """Precipitable water (mm) along the path of the last LBLRTM run, from the total path amounts in its TAPE6."""
    with open(os.path.join(modeler.TelluricModelingDir, 'TAPE6_ex')) as tape6:
        lines = tape6.readlines()
    header = next(i for i, line in enumerate(lines) if 'ACCUMULATED MOLECULAR AMOUNTS FOR TOTAL PATH' in line)
    # PATH BOUNDARIES FROM TO, PBAR, TBAR, then the AIR and H2O columns
    values = re.split(r'\s+', lines[header + 4].strip())
    return float(values[7]) / WATER_MOLECULES_PER_MM


def optical_depth(transmission: np.ndarray) -> np.ndarray:
    # Single precision LBLRTM returns small negative transmissions in saturated cores
    return -np.log(np.clip(transmission, 1e-37, 1.0))


def convolve(wavelength: np.ndarray, transmission: np.ndarray, output_wavelength: np.ndarray,
             resolution: float = RESOLUTION) -> np.ndarray:
    """`transmission` sampled at `wavelength`, box averaged into BIN_WIDTH, then convolved with a Gaussian of
    sigma `resolution` (Angstroms) and resampled onto `output_wavelength`."""
    bins = ((wavelength - wavelength[0]) / BIN_WIDTH).astype(int)
    counts = np.bincount(bins)
    bin_centers = wavelength[0] + (np.arange(len(counts)) + 0.5) * BIN_WIDTH
    # LBLRTM leaves small gaps between the 2000 cm^-1 pieces it is run in
    filled = counts > 0
    binned = np.interp(bin_centers, bin_centers[filled], np.bincount(bins, weights=transmission)[filled] / counts[filled])
    sigma = np.sqrt(resolution ** 2.0 - BIN_WIDTH ** 2.0 / 12.0)
    smoothed = gaussian_filter1d(binned, sigma / BIN_WIDTH, mode='nearest')
    return np.interp(output_wavelength, bin_centers, smoothed)


def column_grid(wavelength: np.ndarray, reference_depth: np.ndarray, reference_column: float,
                columns: np.ndarray, output_wavelength: np.ndarray) -> np.ndarray:
    """Transmission at `columns`, shape (n_columns, n_wavelength), scaling the line-by-line optical depth."""
    grid = [convolve(wavelength, np.exp(-column / reference_column * reference_depth), output_wavelength)
            for column in columns]
    # Floor the saturated band cores so the grid can be interpolated in ln T
    return np.clip(grid, MIN_TRANSMISSION, None)


def report_accuracy(site_name: str, wavelength: np.ndarray, depths: dict, references: dict,
                    output_wavelength: np.ndarray, grids: dict, typical: dict, instrument_sigma: float = 4.0):
    """Largest error in transmission, at `instrument_sigma`, from storing the dry and water transmissions
    separately and from interpolating the grid in ln column, at the `typical` columns."""
    def at_instrument(transmission):
        return gaussian_filter1d(transmission, np.sqrt(instrument_sigma ** 2.0 - RESOLUTION ** 2.0) / SAMPLING)

    joint_depth = sum(typical[name] / references[name] * depths[name] for name in depths)
    joint = at_instrument(convolve(wavelength, np.exp(-joint_depth), output_wavelength))
    separate = at_instrument(np.prod([column_grid(wavelength, depths[name], references[name], [typical[name]],
                                                  output_wavelength)[0] for name in depths], axis=0))
    print(f'{site_name}: dry x water separately vs together: max |dT| = {np.max(np.abs(separate - joint)):.2e}')
    for name, (columns, grid) in grids.items():
        # Leave out every other node and predict it from the rest
        spline = CubicSpline(np.log(columns[::2]), np.log(grid[::2]), axis=0)
        predicted = at_instrument(np.exp(spline(np.log(columns[1:-1:2]))))
        exact = at_instrument(grid[1:-1:2])
        print(f'{site_name} {name}: interpolation at twice the grid step: max |dT| = '
              f'{np.max(np.abs(predicted - exact)):.2e}')


def site_grid(modeler: Modeler, site_name: str, output_wavelength: np.ndarray) -> list[fits.ImageHDU]:
    site = SITES[site_name]
    wavelength_range = (WAVELENGTH_RANGE[0] - MARGIN, WAVELENGTH_RANGE[1] + MARGIN)
    wavelength, dry = run_lblrtm(modeler, site, 0.0, DRY_REFERENCE, wavelength_range)

    # Water is proportional to the humidity at fixed pressure and temperature
    run_lblrtm(modeler, site, 10.0, WATER_ONLY, (7600.0, 7601.0))
    humidity = 10.0 * PWV_REFERENCE / water_column(modeler)
    water_wavelength, water = run_lblrtm(modeler, site, humidity, WATER_ONLY, wavelength_range)
    pwv_reference = water_column(modeler)
    print(f'{site_name}: {pwv_reference:.4f} mm of water in the reference run, at {humidity:.3f}% humidity')
    water = np.interp(wavelength, water_wavelength, water)

    depths = {'O2': optical_depth(dry), 'H2O': optical_depth(water)}
    references = {'O2': O2_REFERENCE, 'H2O': pwv_reference}
    grids = {'O2': (O2_COLUMNS, column_grid(wavelength, depths['O2'], O2_REFERENCE, O2_COLUMNS, output_wavelength)),
             'H2O': (PWV_COLUMNS, column_grid(wavelength, depths['H2O'], pwv_reference, PWV_COLUMNS,
                                              output_wavelength))}
    typical = {'O2': 1.3, 'H2O': {'ogg': 4.0, 'coj': 15.0}[site_name]}
    report_accuracy(site_name, wavelength, depths, references, output_wavelength, grids, typical)

    hdus = []
    for name, (columns, grid) in grids.items():
        header = fits.Header()
        header['CTYPE1'] = 'AWAV', 'Air wavelength'
        header['CUNIT1'] = 'Angstrom'
        header['CRPIX1'] = 1.0
        header['CRVAL1'] = output_wavelength[0]
        header['CDELT1'] = SAMPLING
        header['CTYPE2'] = 'LNCOLUMN', {'O2': 'ln(slant / site zenith dry air)', 'H2O': 'ln(slant PWV / mm)'}[name]
        header['CRPIX2'] = 1.0
        header['CRVAL2'] = np.log(columns[0])
        header['CDELT2'] = np.log(columns[1] / columns[0])
        header['RESOLUT'] = RESOLUTION, '[Angstrom] Gaussian sigma of the transmission'
        header['SITE'] = site_name
        header['PRESSURE'] = site['pressure'], '[hPa] Surface pressure of the model atmosphere'
        header['TEMPERAT'] = site['temperature'], '[K] Surface temperature of the model atmosphere'
        header['ALTITUDE'] = site['alt'], '[km] Altitude of the site'
        header['REFCOL'] = references[name], 'Column of the line-by-line run'
        hdus.append(fits.ImageHDU(grid.astype(np.float32), header=header, name=f'{site_name.upper()}_{name}'))
    return hdus


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', default='banzai_floyds/data/telluric_grid.fits.gz')
    parser.add_argument('--sites', nargs='+', default=list(SITES))
    args = parser.parse_args()

    modeler = Modeler(print_lblrtm_output=False)
    output_wavelength = np.arange(WAVELENGTH_RANGE[0], WAVELENGTH_RANGE[1] + SAMPLING / 2.0, SAMPLING)
    primary = fits.PrimaryHDU()
    primary.header['ORIGIN'] = 'scripts/make_telluric_grid.py', 'LBLRTM through TelFit'
    hdus = [primary]
    for site_name in args.sites:
        hdus += site_grid(modeler, site_name, output_wavelength)
    fits.HDUList(hdus).writeto(args.output, overwrite=True)


if __name__ == '__main__':
    main()
