"""
backend/app/core/palm_health.py
================================
Scientific Palm Health Analytics & Temporal Change Detection Engine.

Implements:
1. Savitzky-Golay Filter (sg_smooth) with Linear Interpolation for noise/cloud attenuation.
2. Ecological Normalization (normalize_vi) for NDVI, NDRE, EVI, SAVI, GNDVI.
3. Weighted Health Score & Health Index computation with 5-tier classification.
4. Two-Period SAR Classification Change Detection (Delta P, Delta P_pct) with 5-tier classification.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from scipy.signal import savgol_filter

VI_RANGES = {
    "ndvi":  {"lo": -1.0, "hi": 1.0},
    "ndre":  {"lo": -1.0, "hi": 1.0},
    "savi":  {"lo": -1.0, "hi": 1.0},
    "gndvi": {"lo": -1.0, "hi": 1.0},
    "ndmi":  {"lo": -1.0, "hi": 1.0},
    "evi":   {"lo": -0.2, "hi": 1.0},
}

# Health classification criteria
HEALTH_LEVELS = [
    (0.65, 1.01, "High Healthy", "สมบูรณ์สูง", "#22c55e"),
    (0.53, 0.65, "Good Healthy", "สมบูรณ์ดี", "#86efac"),
    (0.45, 0.53, "Moderate / Watch", "ปานกลาง / เริ่มเฝ้าระวัง", "#fbbf24"),
    (0.35, 0.45, "Stressed", "เครียด", "#f97316"),
    (-1.0, 0.35, "Critical Stress", "เครียดวิกฤต", "#ef4444"),
]

# SAR Change classification criteria
CHANGE_LEVELS = [
    (5.0, 1000.0, "Increased", "ความเป็นปาล์มเพิ่มขึ้น", "#22c55e", [34, 197, 94, 210]),
    (0.0, 5.0,    "Stable", "คงที่", "#86efac", [134, 239, 172, 180]),
    (-5.0, 0.0,   "Slight decrease", "ลดลงเล็กน้อย", "#94a3b8", [148, 163, 184, 170]),
    (-15.0, -5.0, "Decreased", "ลดลง", "#f97316", [249, 115, 22, 220]),
    (-1000.0, -15.0, "Severe decrease", "ลดลงรุนแรง (ตัดโค่น/กวาดล้าง)", "#ef4444", [239, 68, 68, 240]),
]


def sg_smooth(series: np.ndarray, window: int = 5, poly: int = 2) -> np.ndarray:
    """
    ขั้นตอนที่ 1: กรองสัญญาณรบกวน (Smoothing)
    กรอง Noise จากเมฆ/หมอกควันด้วย Savitzky-Golay Filter (w=5, d=2)
    พร้อมทำ Linear Interpolation อุดช่องว่างข้อมูล (NaN / Missing gaps).
    """
    arr = np.array(series, dtype=np.float64).copy()
    n = len(arr)
    if n == 0:
        return arr

    # 1. Linear interpolation to fill NaN / Inf
    invalid_mask = ~np.isfinite(arr)
    if np.all(invalid_mask):
        return np.zeros_like(arr)
    
    if np.any(invalid_mask):
        valid_indices = np.where(~invalid_mask)[0]
        invalid_indices = np.where(invalid_mask)[0]
        arr[invalid_indices] = np.interp(invalid_indices, valid_indices, arr[valid_indices])

    # 2. Savitzky-Golay Filter
    # Ensure window is odd and <= n
    w = window if window % 2 != 0 else window + 1
    p = poly
    if n < w:
        # If time-series is shorter than window, adjust window or return array
        if n > p + 1:
            w = n if n % 2 != 0 else n - 1
            if w <= p:
                return arr
        else:
            return arr

    smoothed = savgol_filter(arr, window_length=w, polyorder=p, mode="nearest")
    return smoothed


def normalize_vi(value: float, vi_type: str = "ndvi") -> float:
    """
    ขั้นตอนที่ 2: ปรับสเกลให้อยู่ในรูป Normalized (0 ถึง 1)
    อิงช่วงตามหลักนิเวศวิทยา (VI_RANGES):
      NDVI, NDRE, SAVI, GNDVI: [-1.0, 1.0] => (Value + 1.0) / 2.0
      EVI: [-0.2, 1.0] => (Value + 0.2) / 1.2
    """
    vi_key = vi_type.lower().strip()
    r = VI_RANGES.get(vi_key, {"lo": -1.0, "hi": 1.0})
    lo, hi = r["lo"], r["hi"]

    if np.isnan(value) or np.isinf(value):
        return 0.0

    normalized = (value - lo) / (hi - lo)
    return float(np.clip(normalized, 0.0, 1.0))


def compute_health_index(
    metrics: Dict[str, float],
    weights: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    ขั้นตอนที่ 3: รวมคะแนน Health Score และ Health Index
    - health_score (Radar Breakdown): เก็บค่า Normalized ของแต่ละดัชนีแยกรายตัว
    - health_index: คำนวณเป็นค่าเฉลี่ยถ่วงน้ำหนัก (Weighted Average) ตามน้ำหนัก w_i
    - health_level: ตัดเกรด 5 ระดับ (High, Good, Moderate, Stressed, Critical)
    """
    metric_names = ["ndvi", "ndre", "savi", "gndvi", "ndmi"]
    normalized_values = []
    active_metrics = []

    sum_weighted_val = 0.0
    sum_weights = 0.0

    if weights is None:
        weights = {}

    for m in metric_names:
        if m in metrics:
            val = metrics[m]
            norm_val = normalize_vi(val, m)
            w = float(weights.get(m, 1.0))
            
            normalized_values.append(round(norm_val, 4))
            active_metrics.append(m)
            sum_weighted_val += norm_val * w
            sum_weights += w

    if sum_weights > 0:
        h_index = round(sum_weighted_val / sum_weights, 4)
    else:
        h_index = 0.5000

    # Determine Health Level
    h_level_en = "Moderate / Watch"
    h_level_th = "ปานกลาง / เริ่มเฝ้าระวัง"
    color_hex = "#fbbf24"

    for lo, hi, en, th, c in HEALTH_LEVELS:
        if lo <= h_index < hi or (hi > 1.0 and h_index >= lo):
            h_level_en = en
            h_level_th = th
            color_hex = c
            break

    return {
        "health_score": {
            "metric": active_metrics,
            "value": normalized_values,
        },
        "health_index": h_index,
        "health_level": h_level_en,
        "health_level_th": h_level_th,
        "color_hex": color_hex,
    }


def compute_change_detection(p_recent: float, p_previous: float) -> Dict[str, Any]:
    """
    2.1 การตรวจจับการเปลี่ยนแปลงความเป็นปาล์มระหว่าง 2 ช่วงเวลาล่าสุด (Classify Change Detection)
    ผลต่างสัมบูรณ์: Delta P = P_recent - P_previous
    ผลต่างร้อยละ : Delta P_% = (P_recent - P_previous) * 100
    เกณฑ์แปลผล 5 ระดับ:
      Delta P_% >= +5%       : ความเป็นปาล์มเพิ่มขึ้น (Increased)
      0% <= Delta P_% < +5%  : คงที่ (Stable)
      -5% <= Delta P_% < 0%  : ลดลงเล็กน้อย (Slight decrease)
      -15% <= Delta P_% < -5%: ลดลง (Decreased)
      Delta P_% <= -15%      : ลดลงรุนแรง (Severe decrease — ตัดโค่น/กวาดล้าง)
    """
    delta_p = round(float(p_recent - p_previous), 4)
    delta_p_pct = round(float(delta_p * 100.0), 2)

    change_level_en = "Stable"
    change_level_th = "คงที่"
    color_hex = "#86efac"
    rgba_color = [134, 239, 172, 180]

    for lo, hi, en, th, c_hex, c_rgba in CHANGE_LEVELS:
        if lo <= delta_p_pct < hi or (hi >= 1000.0 and delta_p_pct >= lo):
            change_level_en = en
            change_level_th = th
            color_hex = c_hex
            rgba_color = c_rgba
            break

    return {
        "p_recent": round(float(p_recent), 4),
        "p_previous": round(float(p_previous), 4),
        "delta_p": delta_p,
        "delta_p_pct": delta_p_pct,
        "change_level": change_level_en,
        "change_level_th": change_level_th,
        "color_hex": color_hex,
        "rgba": rgba_color,
    }
