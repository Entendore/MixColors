#!/usr/bin/env python3
"""
Photorealistic Spectral Color Mixer — Formulation & Harmony Suite
==================================================================
An advanced physically-based spectral color mixing application supporting
multi-pigment formulation, auto-matching, glazing, and harmony generation.
"""

import sys
import csv
import json
import numpy as np
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Tuple, List

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QSlider, QLabel,
                               QColorDialog, QFrame, QComboBox, QGroupBox,
                               QGridLayout, QFileDialog, QCheckBox, QScrollArea,
                               QSpinBox, QSizePolicy, QMenu)
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QFont, QBrush, QMouseEvent
from PySide6.QtCore import Qt, QPointF, Signal

# ============================================================================
# CONSTANTS & MAGIC NUMBERS
# ============================================================================
GAMUT_EPS = 1e-4
GAMUT_TOL = 1e-3
CCT_VALID_RANGE = (1000, 40000)
DE_ACCEPTABLE = 3.0
MI_BAD_THRESHOLD = 2.0
WCAG_AA = 4.5
WCAG_AAA = 7.0

# ============================================================================
# SPECTRAL DATA — CIE Standard Observers & Illuminants
# ============================================================================
WAVELENGTHS = np.arange(380, 781, 10, dtype=float)

# --- CIE 1931 2° Standard Observer ---
CIE_XBAR_2 = np.array([
    0.001368, 0.002236, 0.004243, 0.007650, 0.014310, 0.023190, 0.043510, 0.077630,
    0.134380, 0.214800, 0.283900, 0.348280, 0.348060, 0.336200, 0.318700, 0.290800,
    0.251100, 0.195360, 0.142100, 0.095640, 0.057950, 0.032010, 0.014700, 0.004900,
    0.002361, 0.003182, 0.005558, 0.009276, 0.014446, 0.021296, 0.029416, 0.038676,
    0.049526, 0.060436, 0.071046, 0.080806, 0.089536, 0.096886, 0.102636, 0.106836, 0.107536
])
CIE_YBAR_2 = np.array([
    0.000039, 0.000064, 0.000120, 0.000217, 0.000396, 0.000640, 0.001210, 0.002180,
    0.004000, 0.007300, 0.011600, 0.016840, 0.023000, 0.029800, 0.038000, 0.048000,
    0.060000, 0.073900, 0.091000, 0.112600, 0.139020, 0.169300, 0.208020, 0.258600,
    0.323000, 0.407300, 0.503000, 0.608200, 0.710000, 0.793200, 0.862000, 0.914850,
    0.954000, 0.980300, 0.994950, 1.000000, 0.995000, 0.978600, 0.952000, 0.915400, 0.870000
])
CIE_ZBAR_2 = np.array([
    0.006450, 0.010550, 0.020050, 0.036210, 0.067850, 0.110200, 0.207400, 0.371300,
    0.645600, 0.863700, 1.062200, 1.189100, 1.252200, 1.257600, 1.228700, 1.173400,
    1.092600, 0.980400, 0.833600, 0.655200, 0.460400, 0.295000, 0.180400, 0.101600,
    0.050000, 0.019610, 0.008170, 0.004063, 0.002110, 0.001120, 0.000620, 0.000350,
    0.000210, 0.000130, 0.000080, 0.000050, 0.000030, 0.000020, 0.000010, 0.000010, 0.000000
])

# --- CIE 1964 10° Standard Observer ---
CIE_XBAR_10 = np.array([
    0.000160, 0.000662, 0.002362, 0.007242, 0.019110, 0.043400, 0.084736, 0.140638,
    0.204492, 0.264737, 0.314679, 0.357719, 0.383734, 0.386726, 0.370702, 0.342957,
    0.302273, 0.254085, 0.195618, 0.132349, 0.080507, 0.041072, 0.016172, 0.005132,
    0.003816, 0.015444, 0.037465, 0.071358, 0.117749, 0.172953, 0.236491, 0.304213,
    0.376772, 0.451584, 0.529826, 0.616053, 0.705224, 0.793832, 0.878655, 0.951162, 1.014160
])
CIE_YBAR_10 = np.array([
    0.000017, 0.000072, 0.000253, 0.000769, 0.002004, 0.004509, 0.008756, 0.014456,
    0.021391, 0.029497, 0.038676, 0.049508, 0.062077, 0.074704, 0.089456, 0.106256,
    0.128201, 0.152761, 0.185190, 0.219940, 0.253589, 0.297665, 0.339133, 0.395379,
    0.460777, 0.531360, 0.606741, 0.686641, 0.761757, 0.823330, 0.875211, 0.923834,
    0.961988, 0.982200, 0.991761, 0.997340, 1.000000, 0.997345, 0.987258, 0.969445, 0.943112
])
CIE_ZBAR_10 = np.array([
    0.000705, 0.002928, 0.010482, 0.032344, 0.086011, 0.197120, 0.389366, 0.656756,
    0.972542, 1.282500, 1.553480, 1.798500, 1.967280, 2.053500, 2.004500, 1.844500,
    1.661200, 1.453000, 1.210000, 0.954000, 0.690000, 0.438000, 0.265000, 0.157000,
    0.088000, 0.047000, 0.025000, 0.013000, 0.007000, 0.004000, 0.002000, 0.001000,
    0.001000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000
])

# --- CIE Illuminants (Corrected to 41 elements) ---
D65 = np.array([
    49.9755, 54.6482, 82.7549, 91.4867, 93.4318, 86.6823, 104.8650, 117.0080, 117.8120,
    114.8610, 115.8230, 108.8110, 109.3540, 107.8020, 104.7900, 107.6890, 104.4050,
    104.0470, 97.9540, 97.0430, 101.0670, 101.1170, 99.0970, 95.5990, 96.3330, 95.6000,
    95.5000, 95.7000, 96.5000, 96.9000, 97.2000, 97.7000, 98.9000, 99.7000, 100.0000,
    100.4000, 100.5000, 100.6000, 101.0000, 100.7000, 100.0000
])
CIE_A = np.array([
    9.7950, 10.9000, 12.0870, 13.3540, 14.7080, 16.1490, 17.6750, 19.2840, 20.9760,
    22.7480, 24.5950, 26.5130, 28.5000, 30.5510, 32.6620, 34.8300, 37.0520, 39.3240,
    41.6440, 44.0090, 46.4150, 48.8600, 51.3410, 53.8560, 56.4010, 58.9750, 61.5750,
    64.2000, 66.8470, 69.5150, 72.2020, 74.9060, 77.6250, 80.3580, 83.1030, 85.8600,
    88.6260, 91.4010, 94.1830, 96.9700, 99.7630
])
CIE_F2 = np.array([
    1.4440, 1.9410, 2.7320, 3.7490, 4.9300, 6.2730, 7.7540, 9.3630, 11.0720, 12.8660,
    14.7310, 16.6560, 18.6320, 20.6510, 22.7060, 24.7910, 26.9000, 29.0260, 31.1660,
    33.3140, 35.4660, 37.6170, 39.7610, 41.8940, 44.0110, 46.1080, 48.1790, 50.2210,
    52.2300, 54.2010, 56.1310, 58.0150, 59.8500, 61.6320, 63.3580, 65.0240, 66.6250,
    68.1580, 69.6190, 71.0050, 72.3120
])

# Assertions to prevent silent broadcasting errors
assert len(D65) == len(CIE_A) == len(CIE_F2) == len(WAVELENGTHS), "Illuminant length mismatch"
for name, arr in [("XBAR_2", CIE_XBAR_2), ("YBAR_2", CIE_YBAR_2), ("ZBAR_2", CIE_ZBAR_2),
                  ("XBAR_10", CIE_XBAR_10), ("YBAR_10", CIE_YBAR_10), ("ZBAR_10", CIE_ZBAR_10)]:
    assert len(arr) == len(WAVELENGTHS), f"{name} length mismatch"

M_RGB2XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041]
])
M_XYZ2RGB = np.linalg.inv(M_RGB2XYZ)

WP_D65 = np.array([0.95047, 1.00000, 1.08883])
WP_A   = np.array([1.09850, 1.00000, 0.35585])
WP_F2  = np.array([0.99186, 1.00000, 0.67393])

# ============================================================================
# COLOR SCIENCE FUNCTIONS
# ============================================================================

def srgb_to_linear(c):
    c = np.asarray(c, dtype=float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    val = np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(val * 255.0), 0, 255).astype(int)

# --- Chromatic Adaptation (Bradford) ---
M_BFD = np.array([
    [ 0.8951,  0.2664, -0.1614],
    [-0.7502,  1.7135,  0.0367],
    [ 0.0389, -0.0685,  1.0296]
])
M_BFD_INV = np.linalg.inv(M_BFD)

@lru_cache(maxsize=16)
def get_bradford_adaptation(wp_src_tuple, wp_dst_tuple=WP_D65):
    src_lms = M_BFD @ np.array(wp_src_tuple)
    dst_lms = M_BFD @ np.array(wp_dst_tuple)
    D = np.diag(dst_lms / src_lms)
    return M_BFD_INV @ D @ M_BFD

def xyz_to_linear_rgb(xyz, wp=WP_D65):
    M_adapt = get_bradford_adaptation(tuple(wp), tuple(WP_D65))
    xyz_d65 = M_adapt @ np.asarray(xyz, dtype=float)
    return M_XYZ2RGB @ xyz_d65

def xyz_to_lab(xyz, wp=WP_D65):
    x, y, z = np.asarray(xyz, dtype=float) / wp
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = np.where(x > eps, x ** (1.0 / 3.0), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, y ** (1.0 / 3.0), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, z ** (1.0 / 3.0), (kappa * z + 16.0) / 116.0)
    return np.array([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)])

def lab_to_xyz(lab, wp=WP_D65):
    L, a, b = lab
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx3, fy3, fz3 = fx**3, fy**3, fz**3
    xr = fx3 if fx3 > eps else (116.0 * fx - 16.0) / kappa
    yr = fy3 if fy3 > eps else (116.0 * fy - 16.0) / kappa
    zr = fz3 if fz3 > eps else (116.0 * fz - 16.0) / kappa
    return np.array([xr * wp[0], yr * wp[1], zr * wp[2]])

def lab_to_lch(lab):
    L, a, b = lab
    C = np.sqrt(a**2 + b**2)
    H = np.degrees(np.arctan2(b, a)) % 360.0
    return np.array([L, C, H])

def ciede2000(lab1, lab2):
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C1 = np.sqrt(a1 ** 2 + b1 ** 2)
    C2 = np.sqrt(a2 ** 2 + b2 ** 2)
    C_bar = (C1 + C2) / 2.0
    G = 0.5 * (1.0 - np.sqrt(C_bar ** 7 / (C_bar ** 7 + 25.0 ** 7)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p ** 2 + b1 ** 2)
    C2p = np.sqrt(a2p ** 2 + b2 ** 2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    if np.abs(dhp) > 180.0:
        dhp -= 360.0 if dhp > 0 else -360.0
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2.0))
    Lp_bar = (L1 + L2) / 2.0
    Cp_bar = (C1p + C2p) / 2.0
    if C1p * C2p == 0:
        hp_bar = h1p + h2p
    else:
        h_diff = np.abs(h1p - h2p)
        h_avg = (h1p + h2p) / 2.0
        if h_diff <= 180.0: hp_bar = h_avg
        elif h_avg < 360.0: hp_bar = h_avg + 180.0
        else: hp_bar = h_avg - 180.0
    T = (1.0 - 0.17 * np.cos(np.radians(hp_bar - 30.0)) + 0.24 * np.cos(np.radians(2.0 * hp_bar))
         + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0)) - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0)))
    d_theta = 30.0 * np.exp(-((hp_bar - 275.0) / 25.0) ** 2)
    RC = 2.0 * np.sqrt(Cp_bar ** 7 / (Cp_bar ** 7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * (Lp_bar - 50.0) ** 2) / np.sqrt(20.0 + (Lp_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC
    return float(np.sqrt((dLp/SL)**2 + (dCp/SC)**2 + (dHp/SH)**2 + RT*(dCp/SC)*(dHp/SH)))

def perceptual_gamut_clip(rgb_lin):
    rgb_lin = np.asarray(rgb_lin, dtype=float)
    if np.all(rgb_lin >= -GAMUT_EPS) and np.all(rgb_lin <= 1.0 + GAMUT_EPS):
        return np.clip(rgb_lin, 0.0, 1.0)
    
    xyz = M_RGB2XYZ @ np.clip(rgb_lin, 0, None)
    lab = xyz_to_lab(xyz, WP_D65)
    
    # Step 1: Binary search for chroma reduction
    low, high = 0.0, 1.0
    best_rgb = np.clip(rgb_lin, 0.0, 1.0)
    for _ in range(24):
        mid = (low + high) / 2.0
        test_lab = np.array([lab[0], lab[1] * mid, lab[2] * mid])
        test_xyz = lab_to_xyz(test_lab, WP_D65)
        test_rgb = M_XYZ2RGB @ test_xyz
        if np.all(test_rgb >= -GAMUT_TOL) and np.all(test_rgb <= 1.0 + GAMUT_TOL):
            best_rgb = test_rgb
            low = mid
        else:
            high = mid
            
    # Step 2: If still out of gamut, also reduce L* towards neutral
    if np.any(best_rgb < 0) or np.any(best_rgb > 1.0):
        L_target = lab[0]
        lo_L, hi_L = 0.0, L_target
        for _ in range(16):
            mid_L = (lo_L + hi_L) / 2
            test_lab = np.array([mid_L, lab[1] * 0.5, lab[2] * 0.5])
            test_rgb = M_XYZ2RGB @ lab_to_xyz(test_lab, WP_D65)
            if np.all(test_rgb >= 0) and np.all(test_rgb <= 1.0):
                best_rgb, lo_L = test_rgb, mid_L
            else:
                hi_L = mid_L
    return np.clip(best_rgb, 0.0, 1.0)

_BASIS_R = np.exp(-0.5 * ((WAVELENGTHS - 610.0) / 35.0) ** 2)
_BASIS_G = np.exp(-0.5 * ((WAVELENGTHS - 550.0) / 30.0) ** 2)
_BASIS_B = np.exp(-0.5 * ((WAVELENGTHS - 450.0) / 25.0) ** 2)
_BASIS_W = np.ones_like(WAVELENGTHS) * 0.92

def linear_rgb_to_spectrum(rgb_linear):
    r, g, b = float(rgb_linear[0]), float(rgb_linear[1]), float(rgb_linear[2])
    w = min(r, g, b)
    r_c, g_c, b_c = r - w, g - w, b - w
    spectrum = (w * _BASIS_W + r_c * _BASIS_R + g_c * _BASIS_G + b_c * _BASIS_B)
    return np.clip(spectrum, 0.001, 0.999)

@dataclass
class ObsIllumProduct:
    illum: np.ndarray
    y_norm: float
    wp: np.ndarray
    X_wavelength: np.ndarray
    Y_wavelength: np.ndarray
    Z_wavelength: np.ndarray

def spectrum_to_xyz_fast(spectrum, product: ObsIllumProduct):
    X = np.dot(spectrum, product.X_wavelength) / product.y_norm
    Y = np.dot(spectrum, product.Y_wavelength) / product.y_norm
    Z = np.dot(spectrum, product.Z_wavelength) / product.y_norm
    return np.array([X, Y, Z])

def spectrum_to_srgb(spectrum, product: ObsIllumProduct):
    xyz_true = spectrum_to_xyz_fast(spectrum, product)
    rgb_lin = xyz_to_linear_rgb(xyz_true, product.wp)
    
    out_of_gamut = np.any(rgb_lin < -GAMUT_EPS) or np.any(rgb_lin > 1.0 + GAMUT_EPS)
    rgb_clipped = perceptual_gamut_clip(rgb_lin)
    xyz_clipped = M_RGB2XYZ @ rgb_clipped
    
    srgb = linear_to_srgb(rgb_clipped)
    lab = xyz_to_lab(xyz_true, product.wp)
    return srgb, xyz_true, xyz_clipped, lab, out_of_gamut, rgb_lin

def reflectance_to_KS(R, n=1.5):
    k1 = ((n - 1.0) / (n + 1.0)) ** 2
    k2 = 1.0 - k1
    R_inf = (R - k1) / (1.0 - k1 - k2 + k2 * R)
    R_inf = np.clip(R_inf, 0.001, 0.999)
    return (1.0 - R_inf) ** 2 / (2.0 * R_inf)

def KS_to_reflectance(KS, n=1.5):
    R_inf = 1.0 + KS - np.sqrt(KS ** 2 + 2.0 * KS)
    R_inf = np.clip(R_inf, 0.0, 0.999)
    k1 = ((n - 1.0) / (n + 1.0)) ** 2
    k2 = 1.0 - k1
    return np.clip(k1 + (1.0 - k1) * (1.0 - k2) * R_inf / (1.0 - k2 * R_inf), 0.0, 1.0)

def _gaussian_peak(center, width, peak=0.8, baseline=0.05):
    return baseline + (peak - baseline) * np.exp(-0.5 * ((WAVELENGTHS - center) / width) ** 2)

def _gaussian_notch(notch_center, notch_width, peak=0.8, dip=0.03):
    return peak - (peak - dip) * np.exp(-0.5 * ((WAVELENGTHS - notch_center) / notch_width) ** 2)

@dataclass
class Pigment:
    name: str
    spectrum: np.ndarray
    description: str = ""
    scattering: float = 1.0

PIGMENTS = {
    "Custom Color": None,
    "Cadmium Red Medium": Pigment("Cadmium Red Medium", _gaussian_notch(495, 80, peak=0.72, dip=0.04), "CdSe/CdS — high opacity"),
    "Cadmium Yellow Deep": Pigment("Cadmium Yellow Deep", _gaussian_notch(460, 60, peak=0.75, dip=0.02), "CdS — deep warm yellow"),
    "Indian Yellow": Pigment("Indian Yellow", _gaussian_notch(430, 70, peak=0.70, dip=0.02), "Transparent, organic"),
    "Naples Yellow": Pigment("Naples Yellow", _gaussian_notch(450, 90, peak=0.75, dip=0.15), "Lead antimonate — opaque, muted"),
    "Ultramarine Blue": Pigment("Ultramarine Blue", _gaussian_notch(580, 75, peak=0.50, dip=0.03), "Na₈Al₆Si₆O₂₄S₄ — semi-transparent"),
    "Cobalt Blue": Pigment("Cobalt Blue", _gaussian_notch(600, 70, peak=0.65, dip=0.05), "CoAl₂O₄ — granulating, stable"),
    "Cobalt Teal": Pigment("Cobalt Teal", _gaussian_notch(620, 100, peak=0.60, dip=0.10), "CoAl₂O₄ + Cr₂O₃ — opaque"),
    "Hansa Yellow Light": Pigment("Hansa Yellow Light", _gaussian_notch(445, 50, peak=0.78, dip=0.02), "Arylide yellow — transparent"),
    "Phthalo Green": Pigment("Phthalo Green", _gaussian_notch(620, 90, peak=0.45, dip=0.02), "Phthalocyanine — transparent"),
    "Viridian": Pigment("Viridian", _gaussian_notch(630, 80, peak=0.55, dip=0.04), "Cr₂O₃·2H₂O — semi-transparent"),
    "Quinacridone Magenta": Pigment("Quinacridone Magenta", _gaussian_notch(545, 55, peak=0.58, dip=0.02), "High chroma, absorbs green"),
    "Burnt Sienna": Pigment("Burnt Sienna", _gaussian_notch(480, 100, peak=0.55, dip=0.05), "Fe₂O₃ — earth pigment"),
    "Raw Umber": Pigment("Raw Umber", _gaussian_notch(500, 120, peak=0.45, dip=0.08), "Fe₂O₃·MnO₂ — dark earth"),
    "Payne's Gray": Pigment("Payne's Gray", _gaussian_notch(580, 150, peak=0.45, dip=0.20), "Muted blue-gray composite"),
    "Titanium White": Pigment("Titanium White", np.ones_like(WAVELENGTHS) * 0.93, "TiO₂ — maximum scattering", 5.0),
    "Ivory Black": Pigment("Ivory Black", np.ones_like(WAVELENGTHS) * 0.035, "Carbon-based — uniform absorption"),
}

SUBSTRATES = {
    "Pure White Paper": np.ones_like(WAVELENGTHS) * 0.95,
    "Warm Cream Paper": _gaussian_peak(575, 150, peak=0.92, baseline=0.85),
    "Newsprint (Gray)": _gaussian_peak(580, 100, peak=0.75, baseline=0.65),
    "Canvas (Toned Gray)": _gaussian_peak(580, 120, peak=0.65, baseline=0.55),
    "Black Velvet": np.ones_like(WAVELENGTHS) * 0.02,
}

def wavelength_to_rgb(wl):
    if wl < 380 or wl > 780: return (0, 0, 0)
    if   wl < 440: r, g, b = -(wl - 440) / 60, 0.0, 1.0
    elif wl < 490: r, g, b = 0.0, (wl - 440) / 50, 1.0
    elif wl < 510: r, g, b = 0.0, 1.0, -(wl - 510) / 20
    elif wl < 580: r, g, b = (wl - 510) / 70, 1.0, 0.0
    elif wl < 645: r, g, b = 1.0, -(wl - 645) / 65, 0.0
    else:          r, g, b = 1.0, 0.0, 0.0

    if wl < 420:
        factor = 0.3 + 0.7 * (wl - 380) / 40
    elif wl > 700:
        factor = 0.3 + 0.7 * (780 - wl) / 80
    else:
        factor = 1.0
    return (int(r * 255 * factor), int(g * 255 * factor), int(b * 255 * factor))

@dataclass
class ColorSource:
    rgb: np.ndarray
    spectrum: np.ndarray
    name: str = "Custom"
    xyz: np.ndarray = field(default_factory=lambda: np.zeros(3))
    lab: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def from_rgb(cls, rgb, product=None):
        rgb = np.array(rgb, dtype=float)
        linear = srgb_to_linear(rgb)
        spec = linear_rgb_to_spectrum(linear)
        if product:
            _, xyz, _, lab, _, _ = spectrum_to_srgb(spec, product)
        else:
            y_norm = np.sum(D65 * CIE_YBAR_2)
            xyz = spectrum_to_xyz_fast(spec, ObsIllumProduct(D65, y_norm, WP_D65, D65*CIE_XBAR_2, D65*CIE_YBAR_2, D65*CIE_ZBAR_2))
            lab = xyz_to_lab(xyz, WP_D65)
        return cls(rgb, spec, "#{:02x}{:02x}{:02x}".format(int(rgb[0]), int(rgb[1]), int(rgb[2])), xyz, lab)

    @classmethod
    def from_pigment(cls, p: Pigment, product=None):
        if product:
            rgb, xyz, _, lab, _, _ = spectrum_to_srgb(p.spectrum, product)
        else:
            y_norm = np.sum(D65 * CIE_YBAR_2)
            xyz = spectrum_to_xyz_fast(p.spectrum, ObsIllumProduct(D65, y_norm, WP_D65, D65*CIE_XBAR_2, D65*CIE_YBAR_2, D65*CIE_ZBAR_2))
            lab = xyz_to_lab(xyz, WP_D65)
            rgb = linear_to_srgb(xyz_to_linear_rgb(xyz, WP_D65))
        return cls(np.array(rgb, dtype=float), p.spectrum, p.name, xyz, lab)


# ============================================================================
# GUI WIDGETS
# ============================================================================

class ColorDisplayWidget(QFrame):
    def __init__(self, title):
        super().__init__()
        self.setFixedSize(110, 110)
        self.setStyleSheet("background-color: black; border: 1px solid #555; border-radius: 6px;")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self.label = QLabel(title)
        self.label.setStyleSheet("color: white; font-weight: bold; background-color: transparent; font-size: 11px;")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setWordWrap(True)
        self._layout.addWidget(self.label)
        self._layout.addStretch()

    def set_color(self, r, g, b, gamut_warning=False):
        border_color = "#ff3333" if gamut_warning else "#555"
        self.setStyleSheet(f"background-color: rgb({r}, {g}, {b}); border: 2px solid {border_color}; border-radius: 6px;")

class SmallSwatch(QFrame):
    def __init__(self, title=""):
        super().__init__()
        self.setFixedSize(50, 50)
        self.setStyleSheet("background-color: #333; border: 1px solid #555; border-radius: 4px;")
        self.setToolTip(title)

    def set_color(self, r, g, b, title=""):
        self.setStyleSheet(f"background-color: rgb({r}, {g}, {b}); border: 1px solid #777; border-radius: 4px;")
        self.setToolTip(title)

class SpectralCurveWidget(QFrame):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(180)
        self.setStyleSheet("background-color: #1a1a1a; border: 1px solid #444; border-radius: 6px;")
        self.spectrums = []
        self.spectrum_mix = None
        self.ks_mix = None
        self.show_KS = False

    def set_spectra(self, specs, s_mix, ks_mix):
        self.spectrums = specs
        self.spectrum_mix, self.ks_mix = s_mix, ks_mix
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        ml, mr, mt, mb = 40, 15, 25, 30
        pw, ph = w - ml - mr, h - mt - mb

        painter.fillRect(self.rect(), QColor("#1a1a1a"))
        for i in range(pw):
            wl = 380 + (780 - 380) * i / max(pw - 1, 1)
            r, g, b = wavelength_to_rgb(wl)
            painter.setPen(QColor(r, g, b, 180))
            painter.drawLine(ml + i, mt - 12, ml + i, mt - 4)

        painter.setPen(QPen(QColor("#333"), 1, Qt.DashLine))
        for i in range(5):
            y = mt + ph * i / 4
            painter.drawLine(ml, int(y), ml + pw, int(y))

        painter.setPen(QColor("#888"))
        painter.setFont(QFont("Consolas", 8))
        max_val = 5.0 if self.show_KS else 1.0
        for i, val in enumerate([max_val, max_val*0.75, max_val*0.5, max_val*0.25, 0.0]):
            y = mt + ph * i / 4
            painter.drawText(5, int(y) + 4, f"{val:.2f}")

        for wl in [400, 500, 600, 700]:
            x = ml + pw * (wl - 380) / (780 - 380)
            painter.drawText(int(x) - 15, h - 12, f"{wl}nm")

        title = "Kubelka-Munk Absorption (K/S) →" if self.show_KS else "Wavelength (nm) → Reflectance"
        painter.drawText(ml + pw // 2 - 80, h - 1, title)

        painter.setBrush(QBrush(QColor(0, 0, 0, 150)))
        painter.setPen(Qt.NoPen)
        painter.drawRect(ml + 5, mt + 5, 80, 75)
        
        colors = [QColor(255, 90, 90, 200), QColor(90, 130, 255, 200), QColor(90, 220, 90, 200)]
        for i, spec in enumerate(self.spectrums):
            if spec is not None:
                self._draw_curve(painter, spec, colors[i], ml, mt, pw, ph, 1.0, True, max_val)
        
        if not self.show_KS and self.spectrum_mix is not None:
            self._draw_curve(painter, self.spectrum_mix, QColor(255, 220, 60, 255), ml, mt, pw, ph, 2, False, max_val)
        elif self.show_KS and self.ks_mix is not None:
            self._draw_curve(painter, self.ks_mix, QColor(255, 220, 60, 255), ml, mt, pw, ph, 2, False, max_val)

        painter.setFont(QFont("Arial", 9))
        for i, (c, t) in enumerate([(colors[0], "C1"), (colors[1], "C2"), (colors[2], "C3"), (QColor(255, 220, 60), "Mix")]):
            painter.setPen(QPen(c, 2 if i == 3 else 1, Qt.SolidLine if i == 3 else Qt.DashLine))
            painter.drawLine(ml + 15, mt + 15 + i * 16, ml + 35, mt + 15 + i * 16)
            painter.setPen(QColor("#ccc"))
            painter.drawText(ml + 40, mt + 19 + i * 16, t)

    def _draw_curve(self, p, spec, color, ml, mt, pw, ph, width, dashed, max_val):
        p.setPen(QPen(color, width, Qt.DashLine if dashed else Qt.SolidLine))
        pts = []
        for i, v in enumerate(spec):
            x = ml + pw * i / max(len(spec) - 1, 1)
            y = mt + ph * (1.0 - min(v / max_val, 1.0))
            pts.append(QPointF(x, y))
        if len(pts) > 1: p.drawPolyline(QPolygonF(pts))


class ChromaticityDiagramWidget(QFrame):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(280)
        self.setStyleSheet("background-color: #1a1a1a; border: 1px solid #444; border-radius: 6px;")
        self.points = []
        
        xy = []
        for i in range(len(WAVELENGTHS)):
            X, Y, Z = CIE_XBAR_2[i], CIE_YBAR_2[i], CIE_ZBAR_2[i]
            s = X + Y + Z
            xy.append((X/s, Y/s))
        self.locus_2 = xy
        
        xy = []
        for i in range(len(WAVELENGTHS)):
            X, Y, Z = CIE_XBAR_10[i], CIE_YBAR_10[i], CIE_ZBAR_10[i]
            s = X + Y + Z
            xy.append((X/s, Y/s))
        self.locus_10 = xy
        self.locus = self.locus_2

    def set_points(self, pts, observer="2° (1931)"):
        self.points = pts
        self.locus = self.locus_2 if observer == "2° (1931)" else self.locus_10
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#1a1a1a"))
        w, h = self.width(), self.height()
        size = min(w, h) - 40
        ox, oy = (w - size) // 2, 20

        p.setPen(QColor("#555"))
        p.drawRect(ox, oy, size, size)
        p.setFont(QFont("Consolas", 8))
        for i in range(5):
            v = i * 0.25
            p.drawText(ox + int(size * v) - 5, oy + size + 12, f"{v:.2f}")
            p.drawText(ox - 25, oy + size - int(size * v) + 4, f"{v:.2f}")

        p.setPen(QPen(QColor("#888"), 1.5))
        pts = [QPointF(ox + x * size, oy + (1 - y) * size) for x, y in self.locus]
        p.drawPolyline(QPolygonF(pts))
        p.drawLine(pts[-1], pts[0]) 

        r_xyz = M_RGB2XYZ @ np.array([1, 0, 0])
        g_xyz = M_RGB2XYZ @ np.array([0, 1, 0])
        b_xyz = M_RGB2XYZ @ np.array([0, 0, 1])
        r_xy = r_xyz[0]/sum(r_xyz), r_xyz[1]/sum(r_xyz)
        g_xy = g_xyz[0]/sum(g_xyz), g_xyz[1]/sum(g_xyz)
        b_xy = b_xyz[0]/sum(b_xyz), b_xyz[1]/sum(b_xyz)
        p.setPen(QPen(QColor("#fff"), 1, Qt.DashLine))
        tri = QPolygonF([
            QPointF(ox + r_xy[0]*size, oy + (1-r_xy[1])*size),
            QPointF(ox + g_xy[0]*size, oy + (1-g_xy[1])*size),
            QPointF(ox + b_xy[0]*size, oy + (1-b_xy[1])*size)
        ])
        p.drawPolyline(tri)
        
        p.setPen(QColor("#fff"))
        p.setFont(QFont("Arial", 8, QFont.Bold))
        p.drawText(ox + r_xy[0]*size - 5, oy + (1-r_xy[1])*size - 5, "R")
        p.drawText(ox + g_xy[0]*size - 5, oy + (1-g_xy[1])*size - 5, "G")
        p.drawText(ox + b_xy[0]*size + 5, oy + (1-b_xy[1])*size + 10, "B")

        d65_xy = WP_D65[0]/sum(WP_D65), WP_D65[1]/sum(WP_D65)
        p.setBrush(QBrush(QColor("#ffffff")))
        p.setPen(QPen(QColor("#000"), 1))
        p.drawEllipse(QPointF(ox + d65_xy[0]*size, oy + (1-d65_xy[1])*size), 4, 4)
        p.setPen(QColor("#fff"))
        p.drawText(ox + d65_xy[0]*size + 6, oy + (1-d65_xy[1])*size + 4, "D65")

        for pt_data in self.points:
            xy, c, label, is_clipped = pt_data
            if not xy: continue
            x, y = xy
            pt = QPointF(ox + x * size, oy + (1 - y) * size)
            if is_clipped:
                p.setBrush(QBrush(QColor("#000000")))
                p.setPen(QPen(c, 2))
                p.drawEllipse(pt, 7, 7)
            else:
                p.setPen(QPen(c, 2))
                p.setBrush(QBrush(c))
                p.drawEllipse(pt, 6, 6)
            p.setPen(QColor("#ccc"))
            p.drawText(pt.x() + 8, pt.y() - 8, label)

class LabPlotWidget(QFrame):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(280)
        self.setStyleSheet("background-color: #1a1a1a; border: 1px solid #444; border-radius: 6px;")
        self.points = []

    def set_points(self, pts):
        self.points = pts
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#1a1a1a"))
        w, h = self.width(), self.height()
        size = min(w, h) - 40
        ox, oy = (w - size) // 2, 20

        p.setPen(QColor("#555"))
        p.drawRect(ox, oy, size, size)
        p.setFont(QFont("Consolas", 8))
        
        p.setPen(QPen(QColor("#333"), 1, Qt.DashLine))
        for i in range(-100, 101, 25):
            if i == 0: continue
            x_pos = ox + size//2 + int(i * size / 200.0)
            y_pos = oy + size//2 - int(i * size / 200.0)
            p.drawLine(x_pos, oy, x_pos, oy + size)
            p.drawLine(ox, y_pos, ox + size, y_pos)

        p.setPen(QColor("#888"))
        p.drawLine(ox + size//2, oy, ox + size//2, oy + size)
        p.drawLine(ox, oy + size//2, ox + size, oy + size//2)
        
        for i in range(-100, 101, 50):
            if i == 0: continue
            x_pos = ox + size//2 + int(i * size / 200.0)
            y_pos = oy + size//2 - int(i * size / 200.0)
            p.drawText(x_pos - 10, oy + size + 12, str(i))
            p.drawText(ox - 30, y_pos + 4, str(i))
            
        p.drawText(ox + size - 15, oy + size//2 - 5, "a*")
        p.drawText(ox + size//2 + 5, oy + 10, "b*")

        for pt_data in self.points:
            ab, c, label = pt_data
            if ab is None: continue
            a, b = ab
            x = ox + size//2 + a/2.0
            y = oy + size//2 - b/2.0
            pt = QPointF(x, y)
            p.setPen(QPen(c, 2))
            p.setBrush(QBrush(c))
            p.drawEllipse(pt, 6, 6)
            p.setPen(QColor("#ccc"))
            p.drawText(pt.x() + 8, pt.y() - 8, label)

class TriangleMixerWidget(QFrame):
    ratiosChanged = Signal(float, float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(280)
        self.setStyleSheet("background-color: #1a1a1a; border: 1px solid #444; border-radius: 6px;")
        self.w1, self.w2, self.w3 = 0.33, 0.33, 0.34
        self.dragging = False

    def mousePressEvent(self, e: QMouseEvent):
        self.dragging = True
        self.update_point(e.position())

    def mouseMoveEvent(self, e: QMouseEvent):
        if self.dragging:
            self.update_point(e.position())

    def mouseReleaseEvent(self, e: QMouseEvent):
        self.dragging = False

    def update_point(self, pos: QPointF):
        w, h = self.width(), self.height()
        pad = 30
        size = min(w, h) - 2 * pad
        v1 = QPointF(w/2, h/2 - size/2)
        v2 = QPointF(w/2 - size/2 * 0.866, h/2 + size/4)
        v3 = QPointF(w/2 + size/2 * 0.866, h/2 + size/4)
        x, y = pos.x(), pos.y()
        
        denom = ((v2.y() - v3.y()) * (v1.x() - v3.x()) + (v3.x() - v2.x()) * (v1.y() - v3.y()))
        if abs(denom) < 1e-6: return
        self.w1 = ((v2.y() - v3.y()) * (x - v3.x()) + (v3.x() - v2.x()) * (y - v3.y())) / denom
        self.w2 = ((v3.y() - v1.y()) * (x - v3.x()) + (v1.x() - v3.x()) * (y - v3.y())) / denom
        self.w3 = 1.0 - self.w1 - self.w2

        self.w1 = max(0.0, min(1.0, self.w1))
        self.w2 = max(0.0, min(1.0, self.w2))
        self.w3 = max(0.0, min(1.0, self.w3))

        total = self.w1 + self.w2 + self.w3
        if total > 0:
            self.w1 /= total; self.w2 /= total; self.w3 /= total

        self.ratiosChanged.emit(self.w1, self.w2, self.w3)
        self.update()

    def set_ratios(self, w1, w2, w3):
        self.w1, self.w2, self.w3 = w1, w2, w3
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#1a1a1a"))
        w, h = self.width(), self.height()
        pad = 30
        size = min(w, h) - 2 * pad
        v1 = QPointF(w/2, h/2 - size/2)
        v2 = QPointF(w/2 - size/2 * 0.866, h/2 + size/4)
        v3 = QPointF(w/2 + size/2 * 0.866, h/2 + size/4)

        p.setPen(QPen(QColor("#888"), 2))
        tri = QPolygonF([v1, v2, v3])
        p.drawPolygon(tri)

        p.setFont(QFont("Arial", 10, QFont.Bold))
        p.setPen(QColor(255, 90, 90))
        p.drawText(v1.x()-10, v1.y()-10, "C1")
        p.setPen(QColor(90, 130, 255))
        p.drawText(v2.x()-20, v2.y()+15, "C2")
        p.setPen(QColor(90, 220, 90))
        p.drawText(v3.x()+10, v3.y()+15, "C3")

        mix_pt = QPointF(
            self.w1 * v1.x() + self.w2 * v2.x() + self.w3 * v3.x(),
            self.w1 * v1.y() + self.w2 * v2.y() + self.w3 * v3.y()
        )
        p.setPen(QPen(QColor(255, 220, 60), 2))
        p.setBrush(QBrush(QColor(255, 220, 60)))
        p.drawEllipse(mix_pt, 8, 8)


# ============================================================================
# MAIN APPLICATION
# ============================================================================

@dataclass
class ColorSlot:
    display: ColorDisplayWidget
    r_spin: QSpinBox
    g_spin: QSpinBox
    b_spin: QSpinBox
    combo: QComboBox
    info: QLabel

class SpectralMixerApp(QMainWindow):
    REFRACTIVE_INDICES = {
        "Oil Paint (linseed, n=1.48)": 1.48,
        "Acrylic (n=1.49)": 1.49,
        "Gouache (n=1.50)": 1.50,
        "Tempera (n=1.46)": 1.46,
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spectral Color Mixer — Formulation & Harmony Suite")
        self.resize(1500, 950)
        self.setStyleSheet("""QMainWindow { background-color: #2b2b2b; } 
                              QLabel { color: #ddd; } 
                              QPushButton { background-color: #3a3a3a; border: 1px solid #555; padding: 6px; border-radius: 4px; } 
                              QPushButton:hover { background-color: #4a4a4a; } 
                              QComboBox { background-color: #3a3a3a; border: 1px solid #555; padding: 4px; border-radius: 4px; } 
                              QSlider::groove:horizontal { height: 6px; background: #444; border-radius: 3px; } 
                              QSlider::handle:horizontal { background: #6ba3ff; width: 16px; margin: -5px 0; border-radius: 8px; } 
                              QSlider::sub-page:horizontal { background: #4a7fc0; border-radius: 3px; }
                              QSlider::groove:vertical { width: 6px; background: #444; border-radius: 3px; }
                              QSlider::handle:vertical { background: #6ba3ff; height: 16px; margin: 0 -5px; border-radius: 8px; }
                              QSlider::sub-page:vertical { background: #4a7fc0; border-radius: 3px; width: 6px; left: -1px; }
                              QScrollArea { border: none; }
                              QSpinBox { background-color: #3a3a3a; border: 1px solid #555; padding: 2px; border-radius: 4px; }""")
        
        self.observers = {
            "2° (1931)": (CIE_XBAR_2, CIE_YBAR_2, CIE_ZBAR_2),
            "10° (1964)": (CIE_XBAR_10, CIE_YBAR_10, CIE_ZBAR_10),
        }
        self.illuminants = {
            "D65 (Daylight)": (D65, WP_D65),
            "A (Tungsten)": (CIE_A, WP_A),
            "F2 (Fluorescent)": (CIE_F2, WP_F2),
        }
        self.current_observer = "2° (1931)"
        self._products = {} # Cache for ObsIllumProduct
        
        self.colors = [
            ColorSource.from_rgb([255, 0, 0]),
            ColorSource.from_rgb([0, 0, 255]),
            ColorSource.from_rgb([0, 255, 0])
        ]
        
        self.target_color = ColorSource.from_rgb([128, 128, 128])
        self.glaze_color = ColorSource.from_pigment(PIGMENTS["Quinacridone Magenta"])
        
        self.w1, self.w2, self.w3 = 0.33, 0.33, 0.34
        
        self.init_ui()
        self.update_mix()

    def get_observer_data(self):
        return self.observers[self.current_observer]

    def get_illuminant_data(self, name="D65 (Daylight)"):
        key = (self.current_observer, name)
        if key not in self._products:
            illum, wp = self.illuminants[name]
            xb, yb, zb = self.get_observer_data()
            Xp = illum * xb
            Yp = illum * yb
            Zp = illum * zb
            self._products[key] = ObsIllumProduct(illum, np.sum(Yp), wp, Xp, Yp, Zp)
        return self._products[key]

    def init_ui(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.setCentralWidget(scroll)
        
        central = QWidget()
        scroll.setWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # === Top Layout ===
        top_layout = QHBoxLayout()
        top_layout.setSpacing(12)

        # Left: 3 Color Panels
        left_panel = QHBoxLayout()
        left_panel.setSpacing(10)
        self.slots = []

        for i in range(3):
            group = QGroupBox(f"Color {i+1}")
            v = QVBoxLayout(group)
            disp = ColorDisplayWidget(f"Color {i+1}")
            disp.set_color(*self.colors[i].rgb)
            disp.setContextMenuPolicy(Qt.CustomContextMenu)
            disp.customContextMenuRequested.connect(lambda pos, idx=i: self._slot_context_menu(idx, pos))
            v.addWidget(disp, alignment=Qt.AlignCenter)
            
            spin_row = QHBoxLayout()
            r_spin = QSpinBox(); r_spin.setRange(0, 255); r_spin.setValue(self.colors[i].rgb[0])
            g_spin = QSpinBox(); g_spin.setRange(0, 255); g_spin.setValue(self.colors[i].rgb[1])
            b_spin = QSpinBox(); b_spin.setRange(0, 255); b_spin.setValue(self.colors[i].rgb[2])
            
            for s in [r_spin, g_spin, b_spin]:
                s.valueChanged.connect(lambda _, idx=i: self.spin_color_changed(idx))
                spin_row.addWidget(s)
            v.addLayout(spin_row)
            
            btn = QPushButton("Pick Color")
            btn.clicked.connect(lambda _, idx=i: self.pick_color(idx))
            v.addWidget(btn)
            
            combo = QComboBox()
            for name in PIGMENTS: combo.addItem(name)
            combo.currentTextChanged.connect(lambda t, idx=i: self.select_pigment(idx, t))
            v.addWidget(combo)
            
            info = QLabel("XYZ: —\nLab: —")
            info.setStyleSheet("color: #aaa; font-size: 11px;")
            v.addWidget(info)

            self.slots.append(ColorSlot(disp, r_spin, g_spin, b_spin, combo, info))
            left_panel.addWidget(group)

        top_layout.addLayout(left_panel, stretch=0)

        # Center: Mixer & Controls
        center_panel = QVBoxLayout()
        center_panel.setSpacing(8)

        mixer_group = QGroupBox("3-Color Mixing Pad (Barycentric) + Tint/Shade")
        mixer_v = QHBoxLayout(mixer_group)
        
        self.mixer_widget = TriangleMixerWidget()
        self.mixer_widget.ratiosChanged.connect(self.ratios_changed)
        mixer_v.addWidget(self.mixer_widget, stretch=1)

        ts_panel = QVBoxLayout()
        ts_label_w = QLabel("Tint (White)")
        ts_label_w.setAlignment(Qt.AlignCenter)
        ts_panel.addWidget(ts_label_w)
        
        self.tint_shade_slider = QSlider(Qt.Vertical)
        self.tint_shade_slider.setRange(-100, 100)
        self.tint_shade_slider.setValue(0)
        self.tint_shade_slider.valueChanged.connect(self.update_mix)
        ts_panel.addWidget(self.tint_shade_slider, stretch=1)
        
        ts_label_b = QLabel("Shade (Black)")
        ts_label_b.setAlignment(Qt.AlignCenter)
        ts_panel.addWidget(ts_label_b)
        mixer_v.addLayout(ts_panel)

        self.ratio_label = QLabel("Mix: 33% C1 | 33% C2 | 34% C3\nValue: 100% Pure Mix")
        self.ratio_label.setStyleSheet("color: #ddd; font-size: 12px; font-weight: bold;")
        self.ratio_label.setAlignment(Qt.AlignCenter)
        mixer_v.addWidget(self.ratio_label)
        center_panel.addWidget(mixer_group)

        ctrl_group = QGroupBox("Physical Parameters")
        ctrl_v = QVBoxLayout(ctrl_group)
        ctrl_v.setSpacing(6)

        config_row = QHBoxLayout()
        config_row.addWidget(QLabel("Observer:"))
        self.obs_combo = QComboBox()
        self.obs_combo.addItems(list(self.observers.keys()))
        self.obs_combo.currentTextChanged.connect(self.change_observer)
        config_row.addWidget(self.obs_combo)
        
        config_row.addWidget(QLabel("Medium:"))
        self.ri_combo = QComboBox()
        for n in self.REFRACTIVE_INDICES: self.ri_combo.addItem(n)
        self.ri_combo.currentTextChanged.connect(self.update_mix)
        config_row.addWidget(self.ri_combo)
        ctrl_v.addLayout(config_row)

        ctrl_v.addWidget(QLabel("Medium (Watercolor ◄──► Oil Paint)"))
        self.medium_slider = QSlider(Qt.Horizontal); self.medium_slider.setRange(0, 100); self.medium_slider.setValue(100)
        self.medium_slider.valueChanged.connect(self.update_mix); ctrl_v.addWidget(self.medium_slider)
        self.medium_label = QLabel("Oil Paint (Kubelka-Munk)"); self.medium_label.setStyleSheet("color: #888; font-size: 11px;")
        ctrl_v.addWidget(self.medium_label)

        ctrl_v.addWidget(QLabel("Watercolor Layer Thickness / Oil Paint Opacity"))
        self.thickness_slider = QSlider(Qt.Horizontal); self.thickness_slider.setRange(1, 500); self.thickness_slider.setValue(100)
        self.thickness_slider.valueChanged.connect(self.update_mix); ctrl_v.addWidget(self.thickness_slider)
        self.thickness_label = QLabel("1.00"); self.thickness_label.setStyleSheet("color: #888; font-size: 11px;")
        ctrl_v.addWidget(self.thickness_label)

        sub_row = QHBoxLayout()
        sub_row.addWidget(QLabel("Substrate / Ground:"))
        self.sub_combo = QComboBox()
        for s in SUBSTRATES: self.sub_combo.addItem(s)
        self.sub_combo.currentTextChanged.connect(self.update_mix)
        sub_row.addWidget(self.sub_combo, stretch=1)
        ctrl_v.addLayout(sub_row)

        center_panel.addWidget(ctrl_group)
        top_layout.addLayout(center_panel, stretch=1)

        # Right: Result & Target
        right_panel = QVBoxLayout()
        right_panel.setSpacing(8)

        res_group = QGroupBox("Mixed Result & Metamerism")
        res_v = QVBoxLayout(res_group)
        
        self.result_display = ColorDisplayWidget("Mixed Result")
        res_v.addWidget(self.result_display, alignment=Qt.AlignCenter)

        self.info_panel = QGridLayout()
        self.info_panel.setSpacing(4)
        metrics = [
            ("d65_rgb", "sRGB (D65):"), ("d65_lch", "LCH (D65):"),
            ("cct", "CCT Estimate:"), ("gamut", "Gamut Status:"),
            ("a_lch", "LCH (CIE A):"), ("f2_lch", "LCH (CIE F2):"),
            ("mi", "Metamerism Idx (MI):"), ("de_target", "ΔE₀₀ (Mix vs Target):"),
            ("wcag", "WCAG Contrast vs Sub:"),
        ]
        self.labels = {}
        for i, (k, t) in enumerate(metrics):
            lbl = QLabel(t)
            lbl.setStyleSheet("color: #999; font-size: 11px; font-weight: bold;")
            val = QLabel("—")
            val.setStyleSheet("color: #ddd; font-size: 11px; font-family: Consolas;")
            self.info_panel.addWidget(lbl, i % 5, 2 * (i // 5))
            self.info_panel.addWidget(val, i % 5, 2 * (i // 5) + 1)
            self.labels[k] = val
        res_v.addLayout(self.info_panel)
        
        meta_preview_row = QHBoxLayout()
        self.sw_d65 = SmallSwatch("D65 Appearance")
        self.sw_a = SmallSwatch("A Appearance")
        self.sw_f2 = SmallSwatch("F2 Appearance")
        meta_preview_row.addWidget(QLabel("Live Appearances:"))
        meta_preview_row.addWidget(self.sw_d65)
        meta_preview_row.addWidget(self.sw_a)
        meta_preview_row.addWidget(self.sw_f2)
        meta_preview_row.addStretch()
        res_v.addLayout(meta_preview_row)

        target_group = QGroupBox("Target Color Matching")
        target_v = QVBoxLayout(target_group)
        target_row = QHBoxLayout()
        self.target_display = ColorDisplayWidget("Target")
        target_row.addWidget(self.target_display)
        
        target_controls = QVBoxLayout()
        target_btn = QPushButton("Set Target Color")
        target_btn.clicked.connect(self.pick_target)
        target_controls.addWidget(target_btn)
        
        self.auto_match_btn = QPushButton("Run Auto-Matcher (Nelder-Mead)")
        self.auto_match_btn.setStyleSheet("background-color: #4a7fc0; font-weight: bold;")
        self.auto_match_btn.clicked.connect(self.run_auto_matcher)
        target_controls.addWidget(self.auto_match_btn)
        
        self.target_hint = QLabel("ΔE₀₀: —\nHint: —")
        self.target_hint.setStyleSheet("color: #ddd; font-size: 11px;")
        target_controls.addWidget(self.target_hint)
        target_row.addLayout(target_controls)
        target_v.addLayout(target_row)
        res_v.addWidget(target_group)

        glaze_group = QGroupBox("Transparent Glaze Layer")
        glaze_v = QVBoxLayout(glaze_group)
        glaze_row = QHBoxLayout()
        glaze_row.addWidget(QLabel("Glaze Pigment:"))
        self.glaze_combo = QComboBox()
        for name in PIGMENTS: self.glaze_combo.addItem(name)
        self.glaze_combo.setCurrentText("Quinacridone Magenta")
        self.glaze_combo.currentTextChanged.connect(self.select_glaze)
        glaze_row.addWidget(self.glaze_combo, stretch=1)
        glaze_v.addLayout(glaze_row)

        glaze_v.addWidget(QLabel("Glaze Thickness / Concentration"))
        self.glaze_slider = QSlider(Qt.Horizontal); self.glaze_slider.setRange(0, 100); self.glaze_slider.setValue(0)
        self.glaze_slider.valueChanged.connect(self.update_mix); glaze_v.addWidget(self.glaze_slider)
        self.glaze_label = QLabel("No Glaze"); self.glaze_label.setStyleSheet("color: #888; font-size: 11px;")
        glaze_v.addWidget(self.glaze_label)
        res_v.addWidget(glaze_group)
        
        right_panel.addWidget(res_group)
        top_layout.addLayout(right_panel, stretch=1)
        main_layout.addLayout(top_layout, stretch=0)

        # === Bottom Layout ===
        bot_layout = QHBoxLayout()
        bot_layout.setSpacing(12)

        spec_group = QGroupBox("Spectral Data")
        spec_v = QVBoxLayout(spec_group)
        ks_check = QCheckBox("Show Kubelka-Munk K/S (Absorption) instead of Reflectance")
        ks_check.stateChanged.connect(self.toggle_ks_view)
        spec_v.addWidget(ks_check)
        self.spectral_widget = SpectralCurveWidget()
        spec_v.addWidget(self.spectral_widget)
        
        export_row = QHBoxLayout()
        export_csv_btn = QPushButton("Export CSV")
        export_csv_btn.clicked.connect(self.export_csv)
        export_json_btn = QPushButton("Save Session (JSON)")
        export_json_btn.clicked.connect(self.save_session)
        load_json_btn = QPushButton("Load Session (JSON)")
        load_json_btn.clicked.connect(self.load_session)
        export_row.addWidget(export_csv_btn)
        export_row.addWidget(export_json_btn)
        export_row.addWidget(load_json_btn)
        spec_v.addLayout(export_row)
        
        bot_layout.addWidget(spec_group, stretch=1)

        chroma_group = QGroupBox("CIE 1931 Chromaticity Diagram")
        chroma_v = QVBoxLayout(chroma_group)
        self.chroma_widget = ChromaticityDiagramWidget()
        chroma_v.addWidget(self.chroma_widget)
        bot_layout.addWidget(chroma_group, stretch=1)

        lab_group = QGroupBox("CIE L*a*b* a-b Plane & Harmonies")
        lab_v = QVBoxLayout(lab_group)
        self.lab_widget = LabPlotWidget()
        lab_v.addWidget(self.lab_widget)
        
        harmony_row = QHBoxLayout()
        harmony_row.addWidget(QLabel("Harmonies:"))
        self.harmony_swatches = {
            "Base": SmallSwatch("Base Mix"),
            "Comp": SmallSwatch("Complementary"),
            "T1": SmallSwatch("Triadic 1"),
            "T2": SmallSwatch("Triadic 2"),
            "A1": SmallSwatch("Analogous 1"),
            "A2": SmallSwatch("Analogous 2"),
        }
        for sw in self.harmony_swatches.values():
            harmony_row.addWidget(sw)
        harmony_row.addStretch()
        lab_v.addLayout(harmony_row)
        
        bot_layout.addWidget(lab_group, stretch=1)
        main_layout.addLayout(bot_layout, stretch=1)

    # ==================== Event Handlers ====================

    def ratios_changed(self, w1, w2, w3):
        self.w1, self.w2, self.w3 = w1, w2, w3
        self.update_mix()

    def change_observer(self, text):
        self.current_observer = text
        self._products.clear() # Invalidate cache
        obs = self.get_observer_data()
        illum = self.get_illuminant_data()
        
        for i, c in enumerate(self.colors):
            if c.name in PIGMENTS and PIGMENTS[c.name] is not None:
                self.colors[i] = ColorSource.from_pigment(PIGMENTS[c.name], illum)
            else:
                self.colors[i] = ColorSource.from_rgb(c.rgb, illum)
            self._refresh_color_widget(i)
        self.update_mix()

    def toggle_ks_view(self, state):
        self.spectral_widget.show_KS = (state == Qt.Checked)
        self.spectral_widget.update()

    def export_csv(self):
        if not hasattr(self, 'last_R_final'): return
        path, _ = QFileDialog.getSaveFileName(self, "Export Spectral Data", "mixed_spectrum.csv", "CSV Files (*.csv)")
        if path:
            with open(path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(["Wavelength (nm)", "C1 Refl", "C2 Refl", "C3 Refl", "Mixture Refl", "Mixture K/S"])
                for i, wl in enumerate(WAVELENGTHS):
                    w.writerow([wl, self.colors[0].spectrum[i], self.colors[1].spectrum[i], self.colors[2].spectrum[i], self.last_R_final[i], self.last_KS_mix[i]])

    def save_session(self):
        data = {
            "observer": self.current_observer,
            "medium_ri": self.ri_combo.currentText(),
            "substrate": self.sub_combo.currentText(),
            "medium_slider": self.medium_slider.value(),
            "thickness_slider": self.thickness_slider.value(),
            "tint_shade_slider": self.tint_shade_slider.value(),
            "glaze_pigment": self.glaze_combo.currentText(),
            "glaze_slider": self.glaze_slider.value(),
            "weights": [self.w1, self.w2, self.w3],
            "colors": [
                {"name": self.colors[i].name, "rgb": self.colors[i].rgb.tolist()} for i in range(3)
            ],
            "target": {"name": self.target_color.name, "rgb": self.target_color.rgb.tolist()}
        }
        path, _ = QFileDialog.getSaveFileName(self, "Save Session", "session.json", "JSON Files (*.json)")
        if path:
            with open(path, 'w') as f:
                json.dump(data, f, indent=4)

    def load_session(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Session", "", "JSON Files (*.json)")
        if path:
            with open(path, 'r') as f:
                data = json.load(f)
            
            self.obs_combo.setCurrentText(data["observer"])
            self.ri_combo.setCurrentText(data["medium_ri"])
            self.sub_combo.setCurrentText(data["substrate"])
            self.medium_slider.setValue(data["medium_slider"])
            self.thickness_slider.setValue(data["thickness_slider"])
            self.tint_shade_slider.setValue(data["tint_shade_slider"])
            self.glaze_combo.setCurrentText(data["glaze_pigment"])
            self.glaze_slider.setValue(data["glaze_slider"])
            
            for i in range(3):
                c_data = data["colors"][i]
                if c_data["name"] in PIGMENTS:
                    self._set_color_source(i, ColorSource.from_pigment(PIGMENTS[c_data["name"]], self.get_illuminant_data()))
                    self.slots[i].combo.setCurrentText(c_data["name"])
                else:
                    self._set_color_source(i, ColorSource.from_rgb(c_data["rgb"], self.get_illuminant_data()))
                    self.slots[i].combo.setCurrentText("Custom Color")
            
            t_data = data["target"]
            self.target_color = ColorSource.from_rgb(t_data["rgb"], self.get_illuminant_data())
            self.target_display.set_color(*self.target_color.rgb)
            self.target_display.label.setText(self.target_color.name)
            
            self.mixer_widget.set_ratios(*data["weights"])
            self.ratios_changed(*data["weights"])

    def spin_color_changed(self, idx):
        r = self.slots[idx].r_spin.value()
        g = self.slots[idx].g_spin.value()
        b = self.slots[idx].b_spin.value()
        
        combo = self.slots[idx].combo
        combo.blockSignals(True)
        combo.setCurrentText("Custom Color")
        combo.blockSignals(False)
        
        self._set_color_source(idx, ColorSource.from_rgb([r, g, b], self.get_illuminant_data()))

    def pick_color(self, idx):
        current = self.colors[idx]
        initial = QColor(int(current.rgb[0]), int(current.rgb[1]), int(current.rgb[2]))
        color = QColorDialog.getColor(initial, self, "Select Color")
        if color.isValid():
            combo = self.slots[idx].combo
            combo.blockSignals(True)
            combo.setCurrentText("Custom Color")
            combo.blockSignals(False)
            
            r_spin = self.slots[idx].r_spin
            g_spin = self.slots[idx].g_spin
            b_spin = self.slots[idx].b_spin
            
            for spin, val in [(r_spin, color.red()), (g_spin, color.green()), (b_spin, color.blue())]:
                spin.blockSignals(True)
                spin.setValue(val)
                spin.blockSignals(False)
                
            self._set_color_source(idx, ColorSource.from_rgb([color.red(), color.green(), color.blue()], self.get_illuminant_data()))

    def pick_target(self):
        current = self.target_color
        initial = QColor(int(current.rgb[0]), int(current.rgb[1]), int(current.rgb[2]))
        color = QColorDialog.getColor(initial, self, "Select Target Color")
        if color.isValid():
            self.target_color = ColorSource.from_rgb([color.red(), color.green(), color.blue()], self.get_illuminant_data())
            self.target_display.set_color(*self.target_color.rgb)
            self.target_display.label.setText(self.target_color.name)
            self.update_mix()

    def select_pigment(self, idx, name):
        if name == "Custom Color": return
        if name in PIGMENTS:
            self._set_color_source(idx, ColorSource.from_pigment(PIGMENTS[name], self.get_illuminant_data()))

    def select_glaze(self, name):
        if name == "Custom Color": return
        if name in PIGMENTS:
            self.glaze_color = ColorSource.from_pigment(PIGMENTS[name], self.get_illuminant_data())
            self.update_mix()

    def _slot_context_menu(self, idx, pos):
        menu = QMenu(self)
        menu.addAction("Copy Hex", lambda: QApplication.clipboard().setText(self.colors[idx].name))
        menu.addAction("Set as Target", lambda: self._copy_to_target(idx))
        menu.addAction("Use as Glaze", lambda: self._copy_to_glaze(idx))
        menu.exec(self.slots[idx].display.mapToGlobal(pos))

    def _copy_to_target(self, idx):
        c = self.colors[idx]
        self.target_color = ColorSource.from_rgb(c.rgb, self.get_illuminant_data())
        self.target_display.set_color(*c.rgb)
        self.target_display.label.setText("Target (from C{})".format(idx+1))
        self.update_mix()

    def _copy_to_glaze(self, idx):
        c = self.colors[idx]
        self.glaze_color = ColorSource.from_rgb(c.rgb, self.get_illuminant_data())
        self.glaze_combo.blockSignals(True)
        self.glaze_combo.setCurrentText("Custom Color")
        self.glaze_combo.blockSignals(False)
        self.update_mix()

    def _set_color_source(self, idx, source):
        self.colors[idx] = source
        self._refresh_color_widget(idx)
        self.update_mix()

    def _refresh_color_widget(self, idx):
        slot = self.slots[idx]
        c = self.colors[idx]
        slot.display.set_color(*c.rgb)
        slot.display.label.setText(c.name)
        slot.info.setText(
            f"XYZ: {c.xyz[0]:.2f}, {c.xyz[1]:.2f}, {c.xyz[2]:.2f}\n"
            f"Lab: {c.lab[0]:.1f}, {c.lab[1]:.1f}, {c.lab[2]:.1f}"
        )

    # ==================== Core Logic ====================

    def calculate_mix_spectrum(self, w1, w2, w3):
        medium_type = self.medium_slider.value() / 100.0
        thickness = self.thickness_slider.value() / 100.0
        opacity = np.clip(thickness / 2.0, 0.0, 1.0)
        n = self.REFRACTIVE_INDICES[self.ri_combo.currentText()]
        R_sub = SUBSTRATES[self.sub_combo.currentText()]

        specs = [c.spectrum for c in self.colors]
        KS1 = reflectance_to_KS(specs[0], n=n)
        KS2 = reflectance_to_KS(specs[1], n=n)
        KS3 = reflectance_to_KS(specs[2], n=n)
        
        KS_mix = KS1 * w1 + KS2 * w2 + KS3 * w3
        
        ts_val = self.tint_shade_slider.value() / 100.0
        if ts_val > 0:
            KS_white = reflectance_to_KS(PIGMENTS["Titanium White"].spectrum, n=n)
            KS_mix = KS_mix * (1.0 - ts_val) + KS_white * ts_val
        elif ts_val < 0:
            KS_black = reflectance_to_KS(PIGMENTS["Ivory Black"].spectrum, n=n)
            KS_mix = KS_mix * (1.0 - abs(ts_val)) + KS_black * abs(ts_val)
        
        R_oil_inf = KS_to_reflectance(KS_mix, n=n)
        R_oil = R_oil_inf * opacity + R_sub * (1.0 - opacity)
        
        K_eff = np.clip(KS_mix * 1.5, 0, None)
        transmittance = np.exp(-K_eff * thickness)
        R_water = R_sub * transmittance + R_oil_inf * (1.0 - transmittance)
        
        R_opaque = R_water * (1.0 - medium_type) + R_oil * medium_type
        
        glaze_thickness = self.glaze_slider.value() / 100.0
        if glaze_thickness > 0.01:
            KS_glaze = reflectance_to_KS(self.glaze_color.spectrum, n=n)
            R_final = R_opaque * np.exp(-2.0 * KS_glaze * glaze_thickness)
        else:
            R_final = R_opaque
            
        return R_final, KS_mix

    def run_auto_matcher(self):
        target_lab = self.target_color.lab
        obs = self.get_observer_data()
        illum = self.get_illuminant_data()

        def objective(logit_w):
            # Softmax to ensure weights stay positive and sum to 1
            w = np.exp(logit_w - logit_w.max())
            w /= w.sum()
            R_final, _ = self.calculate_mix_spectrum(*w)
            _, _, _, lab, _, _ = spectrum_to_srgb(R_final, illum)
            return ciede2000(lab, target_lab)

        # Simple, dependency-free Nelder-Mead / Coordinate Descent hybrid
        best_w = np.array([self.w1, self.w2, self.w3])
        best_de = objective(np.log(best_w + 1e-4))
        step = 0.2
        
        while step > 0.001:
            improved = False
            for i in range(3):
                for delta in [-step, step]:
                    logit_w = np.log(best_w + 1e-4).copy()
                    logit_w[i] += delta
                    de = objective(logit_w)
                    if de < best_de:
                        best_de = de
                        best_w = np.exp(logit_w - logit_w.max())
                        best_w /= best_w.sum()
                        improved = True
            if not improved:
                step /= 2.0
                
        self.w1, self.w2, self.w3 = float(best_w[0]), float(best_w[1]), float(best_w[2])
        self.mixer_widget.set_ratios(self.w1, self.w2, self.w3)
        self.ratios_changed(self.w1, self.w2, self.w3)

    def update_mix(self):
        ts_val = self.tint_shade_slider.value() / 100.0
        if ts_val > 0:
            ts_txt = f"Value: {int(ts_val*100)}% Tint (White)"
        elif ts_val < 0:
            ts_txt = f"Value: {int(abs(ts_val)*100)}% Shade (Black)"
        else:
            ts_txt = "Value: 100% Pure Mix"
        self.ratio_label.setText(f"Mix: {self.w1*100:.0f}% C1 | {self.w2*100:.0f}% C2 | {self.w3*100:.0f}% C3\n{ts_txt}")

        R_final, KS_mix = self.calculate_mix_spectrum(self.w1, self.w2, self.w3)
        self.last_R_final = R_final
        self.last_KS_mix = KS_mix

        res_d65 = spectrum_to_srgb(R_final, self.get_illuminant_data("D65 (Daylight)"))
        res_a   = spectrum_to_srgb(R_final, self.get_illuminant_data("A (Tungsten)"))
        res_f2  = spectrum_to_srgb(R_final, self.get_illuminant_data("F2 (Fluorescent)"))

        rgb_d65, xyz_true_d65, xyz_clip_d65, lab_d65, oog_d65, _ = res_d65
        rgb_a, _, _, lab_a, _, _ = res_a
        rgb_f2, _, _, lab_f2, _, _ = res_f2

        self.result_display.set_color(*rgb_d65, gamut_warning=oog_d65)
        self.result_display.label.setText(f"Mixed Result\n#{rgb_d65[0]:02x}{rgb_d65[1]:02x}{rgb_d65[2]:02x}")
        
        self.sw_d65.set_color(*rgb_d65, "D65 Appearance")
        self.sw_a.set_color(*rgb_a, "CIE A Appearance")
        self.sw_f2.set_color(*rgb_f2, "CIE F2 Appearance")

        lch_d65 = lab_to_lch(lab_d65)
        lch_a = lab_to_lch(lab_a)
        lch_f2 = lab_to_lch(lab_f2)

        xy_d65 = lambda x: (x[0]/sum(x), x[1]/sum(x)) if sum(x) > 0 else (0, 0)
        
        chroma_pts = []
        for i, c in enumerate(self.colors):
            chroma_pts.append((xy_d65(c.xyz), [QColor(255,90,90), QColor(90,130,255), QColor(90,220,90)][i], f"C{i+1}", False))
        chroma_pts.append((xy_d65(xyz_true_d65), QColor(255, 0, 0), "True Mix", True))
        chroma_pts.append((xy_d65(xyz_clip_d65), QColor(255, 220, 60), "Display Mix", False))
        self.chroma_widget.set_points(chroma_pts, self.current_observer)

        lab_pts = []
        for i, c in enumerate(self.colors):
            lab_pts.append(((c.lab[1], c.lab[2]), [QColor(255,90,90), QColor(90,130,255), QColor(90,220,90)][i], f"C{i+1}"))
        lab_pts.append(((lab_d65[1], lab_d65[2]), QColor(255, 220, 60), "Mix"))
        lab_pts.append(((self.target_color.lab[1], self.target_color.lab[2]), QColor(255, 255, 255), "Target"))
        self.lab_widget.set_points(lab_pts)

        specs = [c.spectrum for c in self.colors]
        self.spectral_widget.set_spectra(specs, R_final, KS_mix)

        dE_target = ciede2000(lab_d65, self.target_color.lab)
        hint = self._generate_match_hint(lab_d65, self.target_color.lab)
        self.target_hint.setText(f"ΔE₀₀: {dE_target:.2f}\nHint: {hint}")

        mi = ciede2000(lab_d65, lab_a)

        x, y = xy_d65(xyz_true_d65)
        n_cct = (x - 0.3320) / (0.1858 - y)
        cct = 449 * n_cct**3 + 3525 * n_cct**2 + 6823.3 * n_cct + 5520.33 if n_cct > 0 else 0

        # WCAG Contrast
        L_mix = xyz_true_d65[1]
        R_sub_spec = SUBSTRATES[self.sub_combo.currentText()]
        prod_d65 = self.get_illuminant_data("D65 (Daylight)")
        xyz_sub = spectrum_to_xyz_fast(R_sub_spec, prod_d65)
        L_sub = xyz_sub[1]
        L1, L2 = max(L_mix, L_sub), min(L_mix, L_sub)
        wcag_cr = (L1 + 0.05) / (L2 + 0.05)

        # Expanded Harmonies
        L, a, b = lab_d65
        harmonies = {
            "Base": (L, a, b),
            "Comp": (L, -a, -b),
            "T1": (L, a * np.cos(np.radians(120)) - b * np.sin(np.radians(120)), a * np.sin(np.radians(120)) + b * np.cos(np.radians(120))),
            "T2": (L, a * np.cos(np.radians(240)) - b * np.sin(np.radians(240)), a * np.sin(np.radians(240)) + b * np.cos(np.radians(240))),
            "A1": (L, a * np.cos(np.radians(30)) - b * np.sin(np.radians(30)), a * np.sin(np.radians(30)) + b * np.cos(np.radians(30))),
            "A2": (L, a * np.cos(np.radians(-30)) - b * np.sin(np.radians(-30)), a * np.sin(np.radians(-30)) + b * np.cos(np.radians(-30))),
        }
        
        for key, h_lab in harmonies.items():
            h_xyz = lab_to_xyz(h_lab, WP_D65)
            h_rgb_lin = xyz_to_linear_rgb(h_xyz, WP_D65)
            h_rgb = linear_to_srgb(h_rgb_lin)
            self.harmony_swatches[key].set_color(*h_rgb, f"Harmony {key}")

        # Update Text Labels
        self.labels["d65_rgb"].setText(f"{rgb_d65[0]}, {rgb_d65[1]}, {rgb_d65[2]}")
        self.labels["d65_lch"].setText(f"L:{lch_d65[0]:.1f} C:{lch_d65[1]:.1f} H:{lch_d65[2]:.1f}°")
        self.labels["cct"].setText(f"{cct:.0f} K" if CCT_VALID_RANGE[0] < cct < CCT_VALID_RANGE[1] else "N/A")
        self.labels["gamut"].setText("OUT OF GAMUT (Clipped)" if oog_d65 else "Inside sRGB Gamut")
        self.labels["gamut"].setStyleSheet("color: #ff5555; font-weight: bold;" if oog_d65 else "color: #55ff55; font-weight: bold;")
        
        self.labels["a_lch"].setText(f"L:{lch_a[0]:.1f} C:{lch_a[1]:.1f} H:{lch_a[2]:.1f}°")
        self.labels["f2_lch"].setText(f"L:{lch_f2[0]:.1f} C:{lch_f2[1]:.1f} H:{lch_f2[2]:.1f}°")
        self.labels["mi"].setText(f"{mi:.2f} (D65→A)")
        self.labels["mi"].setStyleSheet("color: #ff5555;" if mi > MI_BAD_THRESHOLD else "color: #55ff55;")
        
        self.labels["de_target"].setText(f"{dE_target:.2f}")
        self.labels["de_target"].setStyleSheet("color: #ff5555;" if dE_target > DE_ACCEPTABLE else "color: #55ff55;")
        
        grade, color = ("AAA", "#55ff55") if wcag_cr >= WCAG_AAA else ("AA", "#ffaa55") if wcag_cr >= WCAG_AA else ("Fail", "#ff5555")
        self.labels["wcag"].setText(f"{wcag_cr:.2f}:1  ({grade})")
        self.labels["wcag"].setStyleSheet(f"color: {color};")

    def _generate_match_hint(self, lab_mix, lab_target):
        dL = lab_target[0] - lab_mix[0]
        da = lab_target[1] - lab_mix[1]
        db = lab_target[2] - lab_mix[2]
        
        hints = []
        if abs(dL) > 2: hints.append("Lighter" if dL > 0 else "Darker")
        if abs(da) > 2: hints.append("More Red" if da > 0 else "More Green")
        if abs(db) > 2: hints.append("More Yellow" if db > 0 else "More Blue")
        return ", ".join(hints) if hints else "Perfect Match!"


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = SpectralMixerApp()
    window.show()
    sys.exit(app.exec())