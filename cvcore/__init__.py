"""
cvcore - shared computer-vision library for CSc 8830 Module 2.

Modules
-------
imageio      : load photos (incl. smartphone EXIF orientation) as OpenCV BGR arrays
calibration  : Step 1 - checkerboard camera calibration with OpenCV
measurement  : Step 2 - real-world 2D dimensions via perspective projection
validation   : Step 3 - error statistics over the validation experiment
stereo_theory: Theory - numerical check of the two-camera projection relation

Both the command-line scripts (scripts/) and the web application (webapp/)
import from here, so the math lives in exactly one place.
"""

__all__ = ["imageio", "calibration", "measurement", "validation", "stereo_theory"]
