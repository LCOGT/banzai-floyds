# Reprocessing the characterization dataset

To start running the large scale testing, run
WavelengthCalibration.ipynb notebook, the FringeFrameMaker.ipynb
notebook and then the following

```bash
python process_arcs.py --workers 8      
python process_lamp_flats.py --workers 8 --science
python fringe_correction_results.py --workers 8
python single_flat_fringe_comparison.py --workers 8
python profile_results.py --workers 8 --skip-download
python background_results.py --workers 8 --skip-download
python flux_calibration_results.py --workers 8
```

`profile_results.py` writes both `trace_overlay_results.pdf` and
`profile_cross_sections.pdf` from a single reduction of each frame.

`background_results.py` writes `background_results.pdf` and a CSV of the sky
subtraction metrics defined in its module docstring. Pass `--output` and `--csv`
to keep a baseline and score a change to the background fit against it.

`flux_calibration_results.py` writes `sensitivity_results.pdf`, the sensitivity
fit to every flux standard, and `flux_calibration_results.pdf`.

`telluric_correction_results.py` corrects every frame with another night's
standard and writes `telluric_smoothness.pdf` (dips and excess scatter left in
each telluric region) and `telluric_models.csv` (the telluric model parameters fit
to each standard). Pass `--standards-only` to skip the science targets, which have
no reference flux.

`order_stitching.py` reduces every frame through the combined spectrum (calibrated with the nearest standard at its
site, as `flux_calibration_results.py` does) and measures how the blue order lines up with the red in their overlap:
the median-ratio and chi^2 scales, whether a constant is enough, and each order's signal-to-noise. Pass `--cache`,
`--csv` and `--pdf` to keep a baseline. `--analyze-only` remeasures a cache without reducing again.

`red_detection.py` injects sources at empty slit positions to compare the detection completeness of the usual
windows with windows redward of the fringe cutoff, and lists every source each window finds. `--defringed` runs
the same on the fringe corrected data.

`gain_characterization.py` measures the read noise of each camera from the overscan of the lamp flats and the gain
from the photon transfer curve of small patches at the blue end of the red order, using pairs of flats so that the
fixed pattern cancels. It writes `gain_characterization.pdf`, one page per camera, and a CSV of the pairs and of the
overscan of each flat.

Note that you will need to export your archive token
`export ARCHIVE_AUTH_TOKEN=your_token` to get all of the most recent data.
