import numpy as np
import pytest
from astropy.table import Table
from banzai import context

from banzai_floyds.cosmics import CosmicRayDetector, order_edge_guard_band
from banzai_floyds.fringe import FringeCorrector
from banzai_floyds.tests.utils import generate_fake_science_frame, load_cosmic_ray_stamps, inject_cosmic_ray_stamps
from banzai_floyds.tests.utils import set_up_profile, inject_dispersion_aligned_tracks

N_INJECTIONS = 2000

# Completeness is scored against the cosmic rays that are detectable in this frame, i.e. above
# 5 sigma per pixel, so this asks whether we found everything we should have. Given the true sky
# this fixture measures 0.918 completeness at a 0.066 false discovery rate.
MIN_COMPLETENESS = 0.85
MAX_FALSE_DISCOVERY_RATE = 0.09

# A trace peaking at 87000 electrons, a little brighter than the brightest flux standard in the
# characterization set and still below saturation, at the width bright standards are usually taken at
BRIGHT_FLUX = 4e5
BRIGHT_PROFILE_FWHM = 5.0
EXTRACTION_WINDOW_SIGMA = 2.5
MAX_BRIGHT_TRACE_FLAGGED = 0.05

N_TRACKS = 300
MIN_TRACK_COMPLETENESS = 0.9


def recovery_rates(frame, detectable: np.ndarray, injected: np.ndarray) -> tuple[float, float]:
    """Completeness and false discovery rate of the cosmic rays flagged in a frame."""
    detected = (frame.mask & 8) > 0
    # CosmicRayDetector explicitly masks out the order edges (see order_edge_guard_band); pixels
    # there are never flagged by design, so exclude them from our statistics
    guard_band = order_edge_guard_band(frame.orders, CosmicRayDetector.ORDER_EDGE_BUFFER)
    valid = np.logical_and(frame.orders.data > 0, np.logical_not(guard_band))
    true_positive = np.logical_and.reduce([detected, detectable, valid])
    false_positive = np.logical_and.reduce([detected, np.logical_not(injected), valid])
    missed = np.logical_and.reduce([detectable, np.logical_not(detected), valid])

    completeness = true_positive.sum() / (true_positive.sum() + missed.sum())
    false_discovery_rate = false_positive.sum() / (true_positive.sum() + false_positive.sum())
    return completeness, false_discovery_rate


def test_cosmic_ray_recovery_and_false_discovery_rate():
    """CosmicRayDetector should recover the detectable injected cosmic rays without over-flagging.
    """
    np.random.seed(923746)  # generate_fake_science_frame draws sky lines with the legacy np.random API
    frame = generate_fake_science_frame(include_sky=True, flat_spectrum=True)
    read_noise = frame.meta['RDNOISE']

    stamps = load_cosmic_ray_stamps()
    rng = np.random.default_rng(93519437)
    detectable, injected = inject_cosmic_ray_stamps(frame, stamps, N_INJECTIONS, rng, read_noise)

    y2d, x2d = np.indices(frame.data.shape)
    in_order = frame.orders.data > 0
    frame.background = Table({'x': x2d[in_order], 'y': y2d[in_order],
                              'background': frame.input_sky[in_order]})
    set_up_profile(frame)

    CosmicRayDetector(context.Context({})).do_stage(frame)
    completeness, false_discovery_rate = recovery_rates(frame, detectable, injected)

    assert completeness >= MIN_COMPLETENESS
    assert false_discovery_rate <= MAX_FALSE_DISCOVERY_RATE


def test_cosmic_ray_detection_without_background():
    """A frame with no object gets no background fit, and the detector has to run on it anyway."""
    np.random.seed(923746)
    frame = generate_fake_science_frame(include_sky=True, flat_spectrum=True, include_trace=False)
    stamps = load_cosmic_ray_stamps()
    rng = np.random.default_rng(93519437)
    inject_cosmic_ray_stamps(frame, stamps, N_INJECTIONS, rng, frame.meta['RDNOISE'])
    assert frame.background is None

    CosmicRayDetector(context.Context({})).do_stage(frame)

    # Without the sky model the detector still flags the bright cores of the injected events
    assert ((frame.mask & 8) > 0).sum() > 0


def test_cosmic_ray_recovery_on_a_defringed_frame():
    np.random.seed(923746)
    frame = generate_fake_science_frame(include_sky=True, flat_spectrum=True, fringe=True,
                                        include_super_fringe=True)
    stamps = load_cosmic_ray_stamps()
    rng = np.random.default_rng(93519437)
    detectable, injected = inject_cosmic_ray_stamps(frame, stamps, N_INJECTIONS, rng, frame.meta['RDNOISE'])
    frame = FringeCorrector(context.Context({'FRINGE_CUTOFF_WAVELENGTH': 6000.0})).do_stage(frame)
    assert np.any(frame.fringe_correction != 1.0)

    y2d, x2d = np.indices(frame.data.shape)
    in_order = frame.orders.data > 0
    frame.background = Table({'x': x2d[in_order], 'y': y2d[in_order], 'background': frame.input_sky[in_order]})
    set_up_profile(frame)
    CosmicRayDetector(context.Context({})).do_stage(frame)
    completeness, false_discovery_rate = recovery_rates(frame, detectable, injected)

    # Searching the defringed frame with its noise in the same units does as well as a frame with no fringing
    assert completeness >= MIN_COMPLETENESS
    assert false_discovery_rate <= MAX_FALSE_DISCOVERY_RATE


def trace_distance(frame) -> np.ndarray:
    """|y - trace center| in units of the profile sigma the fake frame was built with."""
    y2d, x2d = np.indices(frame.data.shape)
    centers = np.zeros(frame.data.shape)
    for index, center in enumerate(frame.input_profile_centers):
        this_order = frame.orders.data == index + 1
        centers[this_order] = (center(frame.wavelengths.data[this_order])
                               + frame.orders.center(x2d)[index][this_order])
    return np.abs(y2d - centers) / frame.input_profile_sigma


def set_true_sky(frame) -> None:
    y2d, x2d = np.indices(frame.data.shape)
    in_order = frame.orders.data > 0
    frame.background = Table({'x': x2d[in_order], 'y': y2d[in_order],
                              'background': frame.input_sky[in_order]})
    set_up_profile(frame)


def bright_trace_frame():
    """A frame with an object bright enough that the curvature of its cross-section alone is many
    sigma, which is what the detector mistakes for cosmic rays.
    """
    np.random.seed(923746)
    frame = generate_fake_science_frame(include_sky=True, flat_spectrum=True,
                                        flux_normalization=BRIGHT_FLUX, profile_fwhm=BRIGHT_PROFILE_FWHM)
    set_true_sky(frame)
    window = np.logical_and(frame.orders.data > 0, trace_distance(frame) < EXTRACTION_WINDOW_SIGMA)
    return frame, window


def test_a_bright_trace_is_not_flagged_as_cosmic_rays():
    """The flanks of a bright trace are not cosmic rays, and are not flagged as them."""
    frame, window = bright_trace_frame()
    CosmicRayDetector(context.Context({})).do_stage(frame)
    assert np.mean((frame.mask & 8)[window] > 0) < MAX_BRIGHT_TRACE_FLAGGED


@pytest.mark.parametrize('on_trace', [False, True])
def test_dispersion_aligned_tracks_are_recovered(on_trace):
    """A track along a row is reproduced by the running median, and must still be flagged on and off the trace."""
    np.random.seed(923746)
    frame = generate_fake_science_frame(include_sky=True, flat_spectrum=True)
    tracks = inject_dispersion_aligned_tracks(frame, N_TRACKS, np.random.default_rng(81726354))
    set_true_sky(frame)
    near_trace = trace_distance(frame) < EXTRACTION_WINDOW_SIGMA
    guard_band = order_edge_guard_band(frame.orders, CosmicRayDetector.ORDER_EDGE_BUFFER)
    scored = np.logical_and.reduce([tracks, near_trace == on_trace, np.logical_not(guard_band)])

    CosmicRayDetector(context.Context({})).do_stage(frame)

    assert scored.sum() > 100
    assert np.mean((frame.mask & 8)[scored] > 0) >= MIN_TRACK_COMPLETENESS
