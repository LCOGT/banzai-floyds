from banzai.lco import LCOObservationFrame, LCOCalibrationFrame, LCOFrameFactory
from banzai.data import DataProduct, HeaderOnly, ArrayData, DataTable
from banzai_floyds.orders import orders_from_fits
from banzai_floyds.utils.wavelength_utils import WavelengthSolution
import numpy as np
import os
from astropy.io import fits
from astropy.coordinates import Angle
from banzai_floyds.utils.profile_utils import load_profile_fits, profile_fits_to_data, profile_sigmas
from banzai_floyds.utils.profile_utils import profile_gamma_ratios
from banzai_floyds.utils.profile_utils import profile_fits_to_header
from banzai_floyds.utils.telluric_utils import TELLURIC_KEYWORDS
from astropy.table import Table
from banzai_floyds import dbs
from typing import Optional
from banzai.frames import ObservationFrame

# Most of the fringes are at the 50% level
# so we set bounds that are a little bigger to keep the model from going crazy
MIN_FRINGE_VALUE = 0.1
MAX_FRINGE_VALUE = 2.5

# Mask bits on the master fringe frame.
FRINGE_NO_PATTERN = 32


class NoUsableFringePattern(Exception):
    """Raised when a fringe pattern has no pixels we could correct a frame with."""


# CAT-RA/CAT-DEC come first since that is the object requested by the user
RA_KEYWORDS = [('CAT-RA', 'hourangle'), ('RA', 'hourangle'), ('CRVAL1', 'degree')]
DEC_KEYWORDS = [('CAT-DEC', 'degree'), ('DEC', 'degree'), ('CRVAL2', 'degree')]


def header_coordinate(meta, keywords: list[tuple[str, str]]) -> float:
    """The first of the (keyword, unit) pairs that parses as an angle, in degrees, or NaN if none does.

    A keyword can be present but unusable (e.g. 'N/A'), so each one is tried in turn rather than only
    falling back when it is missing.
    """
    for keyword, unit in keywords:
        try:
            return Angle(meta.get(keyword), unit=unit).deg
        except (ValueError, TypeError):
            continue
    return np.nan


def valid_fringe_pixels(fringe: np.ndarray) -> np.ndarray:
    """Pixels of a fringe pattern that carry real fringing rather than slit edges or division artifacts."""
    return np.logical_and(fringe > MIN_FRINGE_VALUE, fringe < MAX_FRINGE_VALUE)


class FLOYDSObservationFrame(LCOObservationFrame):
    def __init__(self, hdu_list: list, file_path: str, frame_id: int = None, hdu_order: list = None):
        self.orders = None
        self._wavelengths = None
        self._profile_fits = None
        self._background_fits = None
        self._binned_data = None
        self._extracted = None
        self._spectrum = None
        self._fringe = None
        self.object_fringe = None
        # Where ObjectDetector found the object, for the fringe correction and the profile fit
        self.point_sources = None
        self.object_traces = None
        # The orders the object was detected or traced in, which are the ones extracted
        self.object_orders = None
        self._sensitivity = None
        self._telluric = None
        self.background_windows = None
        self.extraction_windows = None
        LCOObservationFrame.__init__(self, hdu_list, file_path, frame_id=frame_id, hdu_order=hdu_order)
        # Override ra and dec to use the RA and Dec values because the CRVAL keywords don't really
        # have a lot of meaning when the slitmask is in place

        # Set a default BIASSEC and TRIMSEC if they are unknown
        if self.meta.get('BIASSEC', 'UNKNOWN').lower() in ['unknown', 'n/a']:
            self.meta['BIASSEC'] = '[2049:2079,1:512]'
        if self.meta.get('TRIMSEC', 'UNKNOWN').lower() in ['unknown', 'n/a']:
            self.meta['TRIMSEC'] = '[1:2048,1:512]'
        # Load the orders if they exist
        if 'ORDER_COEFFS' in self:
            self.orders = orders_from_fits(self['ORDER_COEFFS'].data, self['ORDER_COEFFS'].meta, self.shape)

        # We need both the WAVELENGTH and LSF extensions to construct the
        # WavelengthSolution object
        if ('WAVELENGTH' in self) != ('LSF' in self):
            present, missing = ('WAVELENGTH', 'LSF') if 'WAVELENGTH' in self else ('LSF', 'WAVELENGTH')
            raise ValueError(f'Found the {present} extension but not {missing}; the wavelength solution '
                             f'needs both extensions.')
        if 'WAVELENGTH' in self:
            self.wavelengths = WavelengthSolution.from_fits(self['WAVELENGTH'].meta, self.orders,
                                                            lsf_header=self['LSF'].meta)
        if 'PROFILEFITS' in self:
            self.profile = load_profile_fits(self['PROFILEFITS'])
        if 'BINNED2D' in self:
            binned_data = Table(self['BINNED2D'].data)
            self.binned_data = binned_data.group_by(('order', 'order_wavelength_bin'))
        if 'EXTRACTED' in self:
            self.extracted = self['EXTRACTED'].data
        if 'FRINGE' in self:
            self.fringe = self['FRINGE'].data
        if 'TELLURIC' in self:
            telluric = self['TELLURIC'].data
            telluric.meta.update({keyword: self['TELLURIC'].meta[keyword] for keyword in TELLURIC_KEYWORDS
                                  if keyword in self['TELLURIC'].meta})
            self.telluric = telluric
        if 'SENSITIVITY' in self:
            self.sensitivity = self['SENSITIVITY'].data
        if 'SPECTRUM' in self:
            self.spectrum = self['SPECTRUM'].data

    def get_1d_and_2d_spectra_products(self, runtime_context):
        filename_1d = self.get_output_filename(runtime_context).replace('.fits', '-1d.fits')
        self.meta.pop('EXTNAME')
        hdus_1d = list(filter(None, [HeaderOnly(self.meta.copy(), name='SCI'),
                                     self['SPECTRUM'],
                                     self['EXTRACTED'],
                                     self['SENSITIVITY'],
                                     self['TELLURIC']]))
        frame_1d = LCOObservationFrame(hdus_1d, os.path.join(self.get_output_directory(runtime_context), filename_1d))
        fits_1d = frame_1d.to_fits(runtime_context)

        # TODO: Save telluric and sensitivity corrections that were applied

        fits_1d[0].header['L1ID2D'] = filename_1d.replace('-1d.fits', '-2d.fits')
        output_product_1d = DataProduct.from_fits(fits_1d, filename_1d, self.get_output_directory(runtime_context))
        output_product_2d = self.get_2d_spectrum_product(runtime_context, filename_1d=filename_1d)
        return output_product_1d, output_product_2d

    def get_2d_spectrum_product(self, runtime_context, filename_1d=None):
        """The 2D spectrum, named the same whether or not it has a 1D spectrum alongside it.

        filename_1d is None when there is no 1D spectrum to cross reference.
        """
        # TODO consider saving the background coeffs or the profile coeffs?
        filename_2d = self.get_output_filename(runtime_context).replace('.fits', '-2d.fits')
        self.meta.pop('EXTNAME', None)
        frame_2d = LCOObservationFrame([hdu for hdu in self._hdus
                                        if hdu.name not in ['SPECTRUM', 'EXTRACTED', 'SENSITIVITY', 'TELLURIC']],
                                       os.path.join(self.get_output_directory(runtime_context), filename_2d))
        if filename_1d is not None:
            frame_2d.meta['L1ID1D'] = filename_1d
        fits_2d = frame_2d.to_fits(runtime_context)
        return DataProduct.from_fits(fits_2d, filename_2d, self.get_output_directory(runtime_context))

    def get_output_data_products(self, runtime_context):
        if self.obstype != 'SPECTRUM' and self.obstype != 'STANDARD':
            return super().get_output_data_products(runtime_context)
        # With no object detected in either order the trace falls back to the middle of the order, so
        # an extraction is a sum of noise at an arbitrary position in the slit. The 2D frame is still
        # wavelength calibrated and sky subtracted and worth keeping, but a 1D spectrum that looks
        # like any other while containing no object is worse than no 1D spectrum at all.
        if not self.meta.get('L1OBJDET', True):
            return [self.get_2d_spectrum_product(runtime_context)]
        return self.get_1d_and_2d_spectra_products(runtime_context)

    def save_processing_metadata(self, context):
        super().save_processing_metadata(context)
        if 'REDUCER' not in self.meta:
            self.meta['REDUCER'] = 'BANZAI'

    @property
    def profile(self):
        return self['PROFILE'].data

    @profile.setter
    def profile(self, value):
        """Store the fitted profile: one (center, FWHM, gamma_ratio) Legendre in wavelength per order.

        The polynomials go into the PROFILEFITS header alongside the chunk measurements they were fit
        through, the evaluated profile goes into the PROFILE extension as the extraction weights, and
        the binned data gets the per pixel columns the background and extraction stages read.
        """
        centers, fwhms, gamma_ratios, fitted_points = value
        self._profile_fits = centers, fwhms, gamma_ratios
        if fitted_points is None:
            fitted_points = Table({'wavelength': [], 'center': [], 'order': []})
        header = profile_fits_to_header(centers, fwhms, gamma_ratios)
        self.add_or_update(DataTable(fitted_points, name='PROFILEFITS', meta=header))

        profile_hdu = ArrayData(profile_fits_to_data(self.data.shape, centers, fwhms, gamma_ratios,
                                                     self.orders, self.wavelengths.data),
                                name='PROFILE', meta=fits.Header({}))
        self.add_or_update(profile_hdu)
        if self.binned_data is None:
            return
        self.binned_data['y_profile'] = 0.0
        self.binned_data['profile_sigma'] = 0.0
        # The background stage fits the object alongside the sky, so it needs the wings too
        self.binned_data['profile_gamma_ratio'] = 0.0
        # An order the object was not found in has no profile, and keeps a profile_sigma of zero
        for order in [1, 2]:
            if centers[order - 1] is None:
                continue
            in_order = self.binned_data['order'] == order
            wavelengths = self.binned_data['wavelength'][in_order]
            center = centers[order - 1](wavelengths)
            self.binned_data['y_profile'][in_order] = self.binned_data['y_order'][in_order] - center
            max_sigma = self.orders.order_heights[order - 1] / 2.0
            self.binned_data['profile_sigma'][in_order] = profile_sigmas(wavelengths, fwhms[order - 1],
                                                                         max_sigma=max_sigma)
            self.binned_data['profile_gamma_ratio'][in_order] = profile_gamma_ratios(wavelengths,
                                                                                     gamma_ratios[order - 1])
        x, y = self.binned_data['x'].astype(int), self.binned_data['y'].astype(int)
        self.binned_data['weights'] = self['PROFILE'].data[y, x]

    @property
    def profile_fits(self):
        return self._profile_fits

    @property
    def binned_data(self):
        return self._binned_data

    @binned_data.setter
    def binned_data(self, value):
        self._binned_data = value
        self.add_or_update(DataTable(value, name='BINNED2D', meta=fits.Header({})))

    @property
    def obstype(self):
        return self.primary_hdu.meta.get('OBSTYPE')

    @obstype.setter
    def obstype(self, value):
        self.primary_hdu.meta['OBSTYPE'] = value

    @property
    def airmass(self):
        return self.meta['AIRMASS']

    @property
    def background(self):
        if self['BACKGROUND'] is None:
            return None
        return self['BACKGROUND'].data

    @background.setter
    def background(self, value):
        background_data = np.zeros(self.data.shape)
        background_data[value['y'].astype(int), value['x'].astype(int)] = value['background']
        self.add_or_update(ArrayData(background_data, name='BACKGROUND', meta=fits.Header({})))
        if self.binned_data is not None:
            x, y = self.binned_data['x'].astype(int), self.binned_data['y'].astype(int)
            self.binned_data['background'] = background_data[y, x]

    @property
    def extracted(self):
        return self._extracted

    @extracted.setter
    def extracted(self, value):
        self._extracted = value
        self.add_or_update(DataTable(value, name='EXTRACTED', meta=fits.Header({})))

    @property
    def spectrum(self):
        return self._spectrum

    @spectrum.setter
    def spectrum(self, value):
        self._spectrum = value
        self.add_or_update(DataTable(value, name='SPECTRUM', meta=fits.Header({})))

    @property
    def telluric(self):
        return self._telluric

    @telluric.setter
    def telluric(self, value):
        self._telluric = value
        header = fits.Header([(keyword, value.meta[keyword], comment) for keyword, comment in TELLURIC_KEYWORDS.items()
                              if keyword in value.meta])
        self.add_or_update(DataTable(value, name='TELLURIC', meta=header))

    @property
    def sensitivity(self):
        return self._sensitivity

    @sensitivity.setter
    def sensitivity(self, value):
        self._sensitivity = value
        self.add_or_update(DataTable(value, name='SENSITIVITY', meta=fits.Header({})))

    @property
    def fringe(self):
        return self._fringe

    @fringe.setter
    def fringe(self, value):
        """
        Store a fringe pattern, zeroing the pixels that should not be corrected with.

        Everything downstream reads a zero in the pattern as "no fringing here". A pattern with
        nothing left to correct with is an error rather than a pattern that silently corrects
        nothing.
        """
        if value is None:
            self._fringe = None
            return
        fringe = np.where(valid_fringe_pixels(value), value, 0.0)
        if not np.any(fringe):
            raise NoUsableFringePattern(f'No pixels of the fringe pattern are between {MIN_FRINGE_VALUE} '
                                        f'and {MAX_FRINGE_VALUE}')
        self._fringe = fringe
        if 'FRINGE' in self:
            self['FRINGE'].data[:, :] = fringe
        else:
            self.add_or_update(ArrayData(fringe.astype(np.float32), name='FRINGE', meta=fits.Header({})))

    @property
    def fringe_correction(self) -> np.ndarray:
        """What each pixel has been divided by to take out the fringing: the FRINGE pattern once FringeCorrector
        has applied it, and 1 everywhere else."""
        correction = np.ones(self.data.shape)
        if self.fringe is not None and self.meta.get('L1STATFR') == 1:
            applied = self.fringe > 0
            correction[applied] = self.fringe[applied]
        return correction

    @property
    def wavelengths(self):
        return self._wavelengths

    @wavelengths.setter
    def wavelengths(self, value):
        self._wavelengths = value
        self.add_or_update(ArrayData(value.data, meta=value.to_header(), name='WAVELENGTH'))
        if value.lsf_params is not None:
            self.add_or_update(DataTable(value.lsf_to_table(), name='LSF', meta=value.lsf_to_header()))

    @property
    def elevation(self):
        return self.meta['HEIGHT']

    @elevation.setter
    def elevation(self, value):
        self.meta['HEIGHT'] = value

    @property
    def slit_width(self):
        return self.meta['APERWID']

    @property
    def slit_position_angle(self) -> float | None:
        # The rotator is set to the parallactic angle at acquisition, so this is where the slit
        # actually sat on the sky
        try:
            return float(self.meta.get('ROTSKYPA'))
        except (ValueError, TypeError):
            return None

    @property
    def ra(self):
        return header_coordinate(self.meta, RA_KEYWORDS)

    @ra.setter
    def ra(self, value):
        if value is None:
            coord = 'N/A'
            if 'CRVAL1' in self.meta:
                self.meta.pop('CRVAL1')
        else:
            self.meta['CRVAL1'] = float(value)
            coord = Angle(value, unit='degree')
            coord = coord.to('hourangle').to_string(sep=':', pad=True)
        self.meta['RA'] = coord
        self.meta['CAT-RA'] = coord

    @property
    def dec(self):
        return header_coordinate(self.meta, DEC_KEYWORDS)

    @dec.setter
    def dec(self, value):
        if value is None:
            coord = 'N/A'
            if 'CRVAL2' in self.meta:
                self.meta.pop('CRVAL2')
        else:
            self.meta['CRVAL2'] = float(value)
            coord = Angle(value, unit='degree')
            coord = coord.to_string(sep=':', pad=True)
        self.meta['DEC'] = coord
        self.meta['CAT-DEC'] = coord

    @property
    def blockid(self):
        id = self.primary_hdu.meta.get('BLKUID')
        if str(id).lower() in ['n/a', 'unknown', 'none', '']:
            id = None
        return id

    @property
    def altitude(self):
        return self.meta.get('ALTITUDE', None)

    @property
    def read_noise(self):
        return self.meta.get('RDNOISE', 0.0)

    @read_noise.setter
    def read_noise(self, value):
        self.meta['RDNOISE'] = value

class FLOYDSCalibrationFrame(LCOCalibrationFrame, FLOYDSObservationFrame):
    def __init__(self, hdu_list: list, file_path: str, frame_id: int = None, grouping_criteria: list = None,
                 hdu_order: list = None):
        LCOCalibrationFrame.__init__(self, hdu_list, file_path,  grouping_criteria=grouping_criteria)
        FLOYDSObservationFrame.__init__(self, hdu_list, file_path, frame_id=frame_id, hdu_order=hdu_order)

    def to_db_record(self, output_product):
        record_attributes = {'type': self.obstype.upper(),
                             'filename': output_product.filename,
                             'filepath': output_product.filepath,
                             'dateobs': self.dateobs,
                             'datecreated': self.datecreated,
                             'instrument_id': self.instrument.id,
                             'is_master': self.is_master,
                             'is_bad': self.is_bad,
                             'frameid': output_product.frame_id,
                             'blockid': self.blockid,
                             'proposal': self.proposal,
                             'public_date': self.public_date,
                             'attributes': {}}
        for attribute in self.grouping_criteria:
            record_attributes['attributes'][attribute] = str(getattr(self, attribute))
        return dbs.FLOYDSCalibrationImage(**record_attributes)

    def write(self, runtime_context):
        output_products = FLOYDSObservationFrame.write(self, runtime_context)
        if self.obstype == 'STANDARD':
            cal_products = []
            for product in output_products:
                if '-1d.fits' in product.filename:
                    cal_products.append(product)
        else:
            cal_products = output_products

        for product in cal_products:
            dbs.save_calibration_info(self.to_db_record(product), runtime_context.db_address)

    @classmethod
    def from_frame(cls, frame, runtime_context):
        return cls(frame._hdus, frame._file_path, frame.frame_id,
                   runtime_context.CALIBRATION_SET_CRITERIA.get(frame.obstype, []), frame.hdu_order)


class FLOYDSStandardFrame(FLOYDSCalibrationFrame):
    def to_db_record(self, output_product):
        # Only save the 1d extraction to the db
        if 'EXTRACTED' in output_product:
            return super().to_db_record(output_product)
        else:
            return None


class FLOYDSFrameFactory(LCOFrameFactory):
    @property
    def observation_frame_class(self):
        return FLOYDSObservationFrame

    @property
    def calibration_frame_class(self):
        return FLOYDSCalibrationFrame

    @staticmethod
    def is_empty_coordinate(coordinate):
        return 'nan' in str(coordinate).lower() or 'n/a' in str(coordinate).lower()

    def open(self, file_info, runtime_context) -> Optional[ObservationFrame]:
        frame = super(FLOYDSFrameFactory, self).open(file_info, runtime_context)
        if frame is None:
            return None
        # Munge the SATURATE keyword in en12 because it's been wrong for years
        if frame.instrument.camera == 'en12':
            for hdu in frame.ccd_hdus:
                if hdu.saturate is not None and int(hdu.saturate) == 38400:
                    hdu.saturate = 59000
                    hdu.max_linearity = 56000

        # See gain_characterization.py for the script that produced these
        # Coj were from lamp flats taken during the day on 2026-12-15
        # The gain statistical errors were about +-0.01
        MEASURED_GAINS = {'en06': (2.0, 1.80, 3.0), 'en12': (2.3, 2.11, 3.35)}

        if frame.instrument.camera in MEASURED_GAINS:
            header_gain, gain, read_noise = MEASURED_GAINS[frame.instrument.camera]
            for hdu in frame.ccd_hdus:
                if hdu.gain == header_gain:
                    hdu.gain = gain
                    hdu.meta['RDNOISE'] = read_noise
                    hdu.uncertainty[:] = read_noise / gain
        return frame
