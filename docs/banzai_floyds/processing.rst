Processing Stages 
=================
Choosing Calibrations
---------------------
Due to flexure in the instrument, FLOYDS calibrations are often taken by the observing program rather than by a global
calibration program. To maintain data propriety, calibrations are selected in a tiered approach. Calibrations taken in the 
same block are prefered. If none exist, calibrations taken under the same program are used. If no calibrations have been taken 
under the same program we fall back to the most recent public data.

To produce a fringe frame, we need lamp flats taken at multiple pointings. We combine lamp flats across programs, anonymizing 
the resultant super fringe.

Sky flats
---------
To estimate an initial position of the of the orders on the detector, we use a twilight sky flat. This 
is required to start the reduction process. We use a sky flat instead of a lamp flat because of FLYODS has a
dichroic that blocks the lamp light in the blue order. The order centers are estimated using a match filter. 
We then fit a Legendre polynomial to the order centers to produce a smooth model of the order positions.

Wavelength Solution
-------------------
We use a HgAr arc lamp frame to find the wavelength solution. We use the arc frame taken closest to the science
exposure, preferably in the same block. If an arc in the same block does not exist, we fall back to other arcs taken
under the same program, and finally to any arc taken in the same configuration that is now public.
We work one order at a time, using the lines in `banzai_floyds.arc_lines` as the reference catalog.

For an initial estimate, we collapse the order to a 1-D arc in the center using a guess of the line tilt. We then need an initial wavelength
solution to anchor the line matching: if a recent solution is available we warm-start from it, otherwise we run a linear
matched filter with a guess for the dispersion to find the initial offset. With that initial solution we identify peaks
in the 1-D arc and match them against the catalog.

Lines that are within a few sigma of each other (where sigma is either from the initial guess or a previous fit), we treat as blends. Only the bright, isolated, matched lines are used to measure the line-spread function (LSF), which we model as a free Gauss-Hermite shape (sigma plus h3, h4; Cappellari 2017).
Every line is traced row by row up and down the order: the bright isolated lines are fit with the free LSF,
while blends and faint lines are centroided with the LSF held fixed. Blends are fit
jointly with a single shared center, fixed component offsets, and free per-component amplitudes, and are anchored at the
strength-weighted mean wavelength of their components so the one fitted center lands where the blended flux actually
centroids. We include blends because they fill the otherwise sparse gap in the middle of each order.

From each line's row-by-row centroids we fit, independently per line, its tilt angle and its centroid at the order
center (a weighted straight-line fit of x against the position along the order). The row-by-row fits are all optimized with a Huber T loss to minimize the effect of outliers, e.g., cosmic rays. We model the variation in the tilt angle as a Legendre polynomial across the order. For the wavelength solution itself,
the centroids carry the measurement errors (in pixels), so we fit x as a function of wavelength, x = g(wavelength), as a
Legendre polynomial and then invert it to get wavelength(x) over the order domain.

Cosmic Ray Rejection
--------------------
We use the `astroscrappy` package to identify cosmic rays in the science frame based on their sharp morphology.
This is based on the LA Cosmic algorithm from van Dokkum 2001, PASP, 113, 1420.
For the science data, we iterate a background estimation as recommended by the original paper,
because sky lines are sharp features and often get flagged if we don't.
For flat field frames, we use a higher `sigclip` value to avoid flagging the fringes as cosmic rays.
Since flats are generally short, there are likely few cosmic ray hits anyway.
For this same reason, we do not apply cosmic ray rejection to the arcs.

Object Detection
----------------
The object is found before the fringe correction, because the fringe correction needs to know which pixels are the
object's. Each order is searched over its own wavelength window where it has throughput, and the red order's window is
blueward of the fringing. The columns in each window are combined with a median, so a cosmic ray, which has not been
flagged yet, is not mistaken for the object. The object is chosen in the order with the best detection and matched in
the other order. An order the object is not both detected and traced in is not extracted; it is never given the
other order's position in the slit. See :doc:`object-detection` for the details.

Fringe Correction
-----------------
We have found that the fringe pattern shifts on the chip likely due to flexure. Oddly though, the fringe pattern
movement is not correlated with the position of the orders on the chip. We stack all lampflat frames taken in the 
past three days, shifting them to achieve more coverage of the fringe pattern than any single frame alone. We then
use a match filter to find the best fringe pattern removal of the science frame, dividing out the stacked frame.
The shift is only fit if the match filter detects the pattern with a signal-to-noise of at least 10. Otherwise the
pattern is applied unshifted.

The sky fills the slit like the lamp does, but an object narrower than the slit puts a smaller range of wavelengths
on each pixel. Its fringes are stronger than the flat's and are displaced along the dispersion by where it sits in the
slit, so we fit a second shift and an amplitude on the pixels where the object is brighter than the sky. For slits
wider than 2", where the lamp's fringes are smeared out, the object is fit with the stacked 2" slit fringe frame
instead. Each pixel is then corrected with the two patterns in proportion to its object and sky flux.

Pixels near the object's trace are left out of the fit for the sky's shift. Otherwise a bright object would set the
sky's shift with its own, displaced fringes. The object's share of the flux in each pixel is measured from the data:
the median of the slit at each wavelength is the sky, and the rest, smoothed along each slit row, is the object. See
:doc:`object-detection` for how the two patterns are fit and combined.

Profile Fitting
---------------
The profile fit starts from the object detected before the fringe correction and traces it again on the defringed
data. To estimate the center of the profile that we want to extract, we perform a match filter with a Gaussian, fixing Gaussian's
width. We fit in bins of 25 columns to increase the signal to noise over a single column but to maintain small enough steps
to fully characterize any spatial variation. We perform a standard least squares fit to estimate width of the profile
again taking 25 column steps to handle low signal to noise spectra.

Background Subtraction
----------------------
To estimate the background, we use a Clough-Tocher 2-D interpolation method to interpolate the pixels to the center of
the wavelegnth bins of the extractions. The background is then estimated by fitting a polynomial excluding 5-σ from the center of the profile, bin by wavelength bin. This model is then interpolated back to the native wavelength/pixel grid
to be used in the extraction. This method ensures that we do not resample our data pixels, capturing small scale 
background variations, and handles fitting instabilities when attempting a fit on the full 2-D dataset.

Extraction
----------
We perform both an optimal extraction ala Horne 1986, PASP, 98, 609, and an unweighted extraction. The optimal
extraction weights each pixel by the profile over the variance of the model of its counts rather than of its observed
counts, which would bias faint fluxes low. The unweighted extraction sums the extraction window and divides by the
fraction of the profile it covers. See the data products page for the details.
 

Flux Calibration and Telluric Correction
----------------------------------------
Flux standards are observed periodically and are calibrated with known reference fluxes. The `README` in the 
`banzai_floyds/data/standards` directory provides more details. We adopt the
coarse atmospheric attenuation curve from the Apache Point Observatory which is then corrected for elevation and airmass
of the observation.

The telluric features are treated as a multiplicative correction to the red order. The correction is a model of the
transmission through the dry air (O2) and the water vapor along the line of sight, convolved with a Gaussian and shifted
in wavelength. The transmission comes from line-by-line models of the atmosphere at each site (LBLRTM, Clough et al.
2005, JQSRT, 91, 233, run through TelFit, Gullikson et al. 2014, AJ, 148, 53) on a grid of columns, made by
`scripts/make_telluric_grid.py` (`pip install banzai-floyds[telluric]` to rebuild it). The columns scale the optical
depths of the individual lines before they are convolved, so each band deepens with the column as it physically does:
the saturated bands (the A band and the 9400 Angstrom water band) grow more slowly than the weak ones. The width and the
shift are those of the object rather than of the arc lines: a point source lights only its seeing disk and not the
whole slit, so its lines are narrower than the arc lines and are offset by its position in the slit.

For a flux standard, the zenith dry air column, the zenith precipitable water vapor, the width, and the shift are fit
to the ratio of the standard to its reference flux, under a continuum with knots every 150 Angstroms, and the
sensitivity is then fit with that telluric absorption taken out. The sensitivity's own spline is too stiff redward of
6500 Angstroms: under it the bands absorb the misfit of the continuum, and the 9400 Angstrom band wants twice the water
of the bluer bands. For every other frame the dry air column is that of its standard, along
the frame's own airmass, and the width, shift, and precipitable water vapor are fit to the flux calibrated spectrum of
the frame itself. The water vapor is fit under two continua, one stiff and one flexible enough to follow the broad
features of a supernova. How much it differs between them is added to its uncertainty before it is combined with the
water vapor of the standard, so a spectrum whose water vapor depends on how its continuum is modeled falls back to
its standard. Frames with a median signal-to-noise per pixel below 10 redward of 6700 Angstroms take the columns and
width of their standard, with no shift.
