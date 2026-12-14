"""SemiSeg: semi-automatic brain-tumour segmentation for building BraTS-format datasets.

A technician loads an MRI examination (DICOM or NIfTI, any subset of t1n / t1c / t2w / t2f),
lets an nnU-Net model propose a segmentation on the CPU, corrects it, writes a case note and
exports the case in BraTS 2023 layout at the native resolution of the reference sequence.
"""
__version__ = "0.1.0"
