"""Rigid alignment of one sequence onto the reference grid (CPU, a few seconds per sequence)."""
from __future__ import annotations

import numpy as np


def same_grid(a, b, tol: float = 1e-3) -> bool:
    return (a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=tol)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-2) and np.allclose(a.GetDirection(), b.GetDirection(), atol=tol))


def _overlap(fixed, moving) -> bool:
    """Do the two volumes overlap in physical space (i.e. do they share a scanner coordinate frame)?"""
    def box(img):
        size = np.array(img.GetSize()) - 1
        corners = [img.TransformIndexToPhysicalPoint([int(c) for c in (size * np.array(m))]) for m in np.ndindex(2, 2, 2)]
        c = np.array(corners)
        return c.min(0), c.max(0)
    f0, f1 = box(fixed)
    m0, m1 = box(moving)
    inter = np.clip(np.minimum(f1, m1) - np.maximum(f0, m0), 0, None)
    return float(np.prod(inter)) > 0.2 * float(np.prod(f1 - f0))


def rigid_register(fixed, moving, iterations: int = 100):
    """Euler3D transform mapping fixed-space points to moving space, plus a short report.

    Starts from the scanner geometry when the volumes overlap (same examination), otherwise from
    the centres of mass. If optimisation makes the match worse than the start, the start is kept.
    """
    import SimpleITK as sitk

    f = sitk.Cast(fixed, sitk.sitkFloat32)
    m = sitk.Cast(moving, sitk.sitkFloat32)
    init_mode = sitk.CenteredTransformInitializerFilter.GEOMETRY if _overlap(f, m) else sitk.CenteredTransformInitializerFilter.MOMENTS
    init = sitk.CenteredTransformInitializer(f, m, sitk.Euler3DTransform(), init_mode)

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.05, seed=2026)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-3, numberOfIterations=iterations, relaxationFactor=0.5)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    reg.SetInitialTransform(init, inPlace=False)
    start_metric = reg.MetricEvaluate(f, m)
    final = reg.Execute(f, m)
    reg.SetInitialTransform(final, inPlace=False)
    end_metric = reg.MetricEvaluate(f, m)
    report = {"init": "geometry" if init_mode == sitk.CenteredTransformInitializerFilter.GEOMETRY else "moments",
              "metric_start": round(float(start_metric), 4), "metric_end": round(float(end_metric), 4)}
    if end_metric > start_metric:  # Mattes MI is minimised: larger is worse
        report["kept"] = "initial"
        return init, report
    report["kept"] = "registered"
    return final, report


def resample_to(reference, moving, transform=None, label: bool = False):
    import SimpleITK as sitk

    t = transform if transform is not None else sitk.Transform()
    interp = sitk.sitkNearestNeighbor if label else sitk.sitkLinear
    pixel = sitk.sitkUInt8 if label else sitk.sitkFloat32
    return sitk.Resample(moving, reference, t, interp, 0.0, pixel)
