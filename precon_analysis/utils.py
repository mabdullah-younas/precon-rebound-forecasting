"""
utils.py
--------
Shared utility functions for the PRECON analysis pipeline.
These are the canonical versions — imported by section modules.
"""

import numpy as np
import pandas as pd
from scipy import stats, integrate


def normalize_appliance_name(col_name):
    """Map raw appliance column names to standard categories."""
    col_lower = col_name.lower()

    if 'ac' in col_lower:
        return 'AC'
    if 'kitchen' in col_lower:
        return 'Kitchen'
    if any(x in col_lower for x in ['ref', 'refrigerator', 'regrigerator']):
        return 'Refrigerator'
    if 'ups' in col_lower:
        return 'UPS'
    if any(x in col_lower for x in ['wp', 'pump']):
        return 'WaterPump'
    if any(x in col_lower for x in ['laund', 'wd']):
        return 'Laundry'
    if any(x in col_lower for x in ['lr', 'dr', 'living', 'drawing']):
        return 'LivingRoom'
    if any(x in col_lower for x in ['br', 'bedroom']):
        return 'Bedroom'
    return col_name.replace('_kW', '')

def compute_threshold(series, fallback=0.05, floor=0.02):
    """
    Compute household-specific outage detection threshold.
    Uses 1st percentile of non-zero readings, with a minimum floor.
    Returns (threshold_value, source_string).
    """
    non_zero = series[series > 0].dropna()
    if len(non_zero) > 100:
        dynamic = float(non_zero.quantile(0.01))
        threshold = max(dynamic, floor)   # never go below 20W
        source = 'dynamic_1pct' if dynamic >= floor else 'dynamic_floored'
        return threshold, source
    return fallback, 'fallback_fixed'

def create_counterfactual_baseline(df, outage_time, window_hours=4, historical_days=7):
    """
    Create counterfactual baseline using similar historical periods.
    Enhanced with quality diagnostics.
    """
    outage_time = pd.Timestamp(outage_time)

    # Get time features for matching
    hour_of_day = outage_time.hour
    day_of_week = outage_time.dayofweek

    # Look for similar historical periods
    match_candidates = []

    for days_back in range(1, min(historical_days + 1, 30)):
        candidate_date = outage_time - pd.Timedelta(days=days_back)

        # Check if we have data for this candidate
        candidate_start = candidate_date - pd.Timedelta(hours=window_hours)
        candidate_end = candidate_date + pd.Timedelta(hours=window_hours)

        if candidate_start >= df.index.min() and candidate_end <= df.index.max():
            candidate_data = pd.to_numeric(
                df.loc[candidate_start:candidate_end, 'Usage_kW_clean'],
                errors='coerce'
            ).to_numpy(dtype=float, copy=False)

            # Calculate coverage
            if candidate_data.size > 0:
                coverage = np.isfinite(candidate_data).sum() / candidate_data.size
            else:
                coverage = 0

            if candidate_data.size > 0 and coverage > 0.8:  # Require at least 50% coverage
                # Calculate similarity (hour and day of week match)
                similarity = 0 
                if candidate_date.hour == hour_of_day:
                    similarity += 0.5
                if candidate_date.dayofweek == day_of_week:
                    similarity += 0.5

                if similarity > 0:
                    match_candidates.append({
                        'date': candidate_date,
                        'data': candidate_data,
                        'similarity': similarity,
                        'coverage': coverage,
                        'days_back': days_back
                    })

    if not match_candidates:
        # Fallback to simple pre-outage average
        pre_start = outage_time - pd.Timedelta(hours=window_hours)
        pre_data = df.loc[pre_start:outage_time, 'Usage_kW_clean']
        return pre_data.mean() if not pre_data.empty else np.nan, {
            'similarity': np.nan,
            'coverage': np.nan,
            'days_back': np.nan,
            'fallback': True
        }

    # Use the best match (highest similarity, best coverage, most recent)
    match_candidates.sort(key=lambda x: (-x['similarity'], -x['coverage'], x['days_back']))
    best_match = match_candidates[0]

    # Check if match quality is sufficient
    if best_match['similarity'] < 0.5:
        # Low similarity - use fallback
        pre_start = outage_time - pd.Timedelta(hours=window_hours)
        pre_data = df.loc[pre_start:outage_time, 'Usage_kW_clean']
        return pre_data.mean() if not pre_data.empty else np.nan, {
            'similarity': best_match['similarity'],
            'coverage': best_match['coverage'],
            'days_back': best_match['days_back'],
            'fallback': True
        }

    # Get baseline from matched period
    matched_start = best_match['date']
    matched_end = matched_start + pd.Timedelta(hours=window_hours)
    baseline_data = df.loc[matched_start:matched_end, 'Usage_kW_clean']

    diagnostics = {
        'similarity': best_match['similarity'],
        'coverage': best_match['coverage'],
        'days_back': best_match['days_back'],
        'fallback': False
    }

    return baseline_data.mean(), diagnostics



def adaptive_rebound_window(post_data, baseline, min_window_hours=1, max_window_hours=24, threshold=1.10):
    """
    Dynamically determine rebound window.
    Enhanced with configurable threshold parameter.
    """
    if len(post_data) < 2 or baseline <= 0:
        return pd.Series([False] * len(post_data), index=post_data.index), 0

    # Calculate moving average to smooth noise
    window_size = min(15, len(post_data))
    if window_size > 1:
        smoothed = post_data.rolling(window=window_size, min_periods=1).mean()
    else:
        smoothed = post_data

    # Find when consumption stabilizes near baseline
    below_threshold = smoothed <= (baseline * threshold)

    if not below_threshold.any():
        return pd.Series([True] * len(post_data), index=post_data.index), min(len(post_data)/60, max_window_hours)

    # Find the first sustained drop below threshold (consecutive 30 minutes)
    sustained_drop = (below_threshold.rolling(window=30, min_periods=1).sum() == 30)

    if sustained_drop.any():
        rebound_end_idx = sustained_drop.idxmax()
        rebound_duration_hours = (rebound_end_idx - post_data.index[0]).total_seconds() / 3600
    else:
        rebound_duration_hours = min(len(post_data)/60, max_window_hours)

    rebound_duration_hours = max(min_window_hours, min(rebound_duration_hours, max_window_hours))

    # Create window mask
    window_end = post_data.index[0] + pd.Timedelta(hours=rebound_duration_hours)
    window_mask = (post_data.index >= post_data.index[0]) & (post_data.index <= window_end)

    return window_mask, rebound_duration_hours



def extract_shape_features(post_data, baseline, outage_duration_hours, enable_wavelets=True):
    """
    Extract shape-based features from rebound curve.
    """
    if len(post_data) < 2 or baseline <= 0:
        return {
            'time_to_peak_min': np.nan,
            'peak_magnitude_ratio': np.nan,
            'auc_trapezoid_kWh': np.nan,
            'decay_rate_per_hour': np.nan,
            'decay_half_life_hours': np.nan,
            'rebound_skewness': np.nan,
            'rebound_intensity_kw_per_hour': np.nan,
            'rebound_asymmetry': np.nan
        }

    # Ensure we have valid data
    valid_mask = post_data.notna()
    if not valid_mask.any():
        return {k: np.nan for k in ['time_to_peak_min', 'peak_magnitude_ratio', 'auc_trapezoid_kWh',
                                     'decay_rate_per_hour', 'decay_half_life_hours',
                                     'rebound_skewness', 'rebound_intensity_kw_per_hour', 'rebound_asymmetry']}

    post_data_clean = post_data[valid_mask]

    if len(post_data_clean) < 2:
        return {k: np.nan for k in ['time_to_peak_min', 'peak_magnitude_ratio', 'auc_trapezoid_kWh',
                                     'decay_rate_per_hour', 'decay_half_life_hours',
                                     'rebound_skewness', 'rebound_intensity_kw_per_hour', 'rebound_asymmetry']}

    time_minutes = np.arange(len(post_data_clean))
    values = post_data_clean.values

    # 1. Time to peak (minutes)
    peak_idx = np.argmax(values)
    time_to_peak_min = peak_idx

    # 2. Peak magnitude (ratio to baseline)
    peak_magnitude = values[peak_idx] / baseline if baseline > 0 else np.nan

    # 3. Excess area under curve (kWh)
    excess_values = np.maximum(values - baseline, 0)
    if len(excess_values) > 1:
        auc_trapezoid_kWh = integrate.trapezoid(excess_values, dx=1/60)
    else:
        auc_trapezoid_kWh = 0

    # 4. Decay analysis (after peak)
    if peak_idx < len(values) - 1 and len(values[peak_idx:]) >= 3:
        post_peak_values = values[peak_idx:]
        post_peak_time = time_minutes[peak_idx:]

        try:
            valid_decay_mask = post_peak_values > baseline * 1.01
            if valid_decay_mask.sum() >= 3:
                decay_time = post_peak_time[valid_decay_mask]
                decay_values = post_peak_values[valid_decay_mask]

                y_adjusted = decay_values - baseline
                y_adjusted = np.maximum(y_adjusted, 1e-10)

                slope, intercept, r_value, p_value, std_err = stats.linregress(
                    decay_time, np.log(y_adjusted)
                )
                decay_rate = -slope
                decay_half_life = np.log(2) / decay_rate if decay_rate > 0 else np.inf
            else:
                decay_rate = np.nan
                decay_half_life = np.nan
        except:
            decay_rate = np.nan
            decay_half_life = np.nan
    else:
        decay_rate = np.nan
        decay_half_life = np.nan

    # 5. Rebound asymmetry (early vs late excess)
    if len(excess_values) >= 2:
        midpoint = len(excess_values) // 2
        early_excess = np.mean(excess_values[:midpoint]) if midpoint > 0 else 0
        late_excess = np.mean(excess_values[midpoint:]) if len(excess_values) - midpoint > 0 else 0

        if early_excess + late_excess > 0:
            rebound_asymmetry = (early_excess - late_excess) / (early_excess + late_excess)
        else:
            rebound_asymmetry = np.nan

        if len(excess_values) > 2:
            rebound_skewness = stats.skew(excess_values)
        else:
            rebound_skewness = np.nan
    else:
        rebound_asymmetry = np.nan
        rebound_skewness = np.nan

    # 6. Rebound intensity (peak excess per outage hour)
    if outage_duration_hours > 0:
        rebound_intensity = (values[peak_idx] - baseline) / outage_duration_hours
    else:
        rebound_intensity = np.nan

    result = {
        'time_to_peak_min': time_to_peak_min,
        'peak_magnitude_ratio': peak_magnitude,
        'auc_trapezoid_kWh': auc_trapezoid_kWh,
        'decay_rate_per_hour': decay_rate * 60 if not np.isnan(decay_rate) else np.nan,
        'decay_half_life_hours': decay_half_life / 60 if not np.isnan(decay_half_life) else np.nan,
        'rebound_skewness': rebound_skewness,
        'rebound_intensity_kw_per_hour': rebound_intensity,
        'rebound_asymmetry': rebound_asymmetry
    }

    if enable_wavelets:
        result.update(extract_wavelet_features(post_data))
    else:
        result.update({
            'wavelet_detail_energy': np.nan,
            'wavelet_smoothness': np.nan,
            'wavelet_max_detail_level': np.nan
        })

    return result


def extract_wavelet_features(post_data, wavelet='db4', level=3):
    """
    Extract wavelet-based features from rebound curve.
    Requires pywt. Returns dict with detail energy, smoothness,
    and the max detail level.
    """
    try:
        import pywt

        valid = pd.to_numeric(post_data, errors='coerce').dropna().values.copy()
        if len(valid) < 16:
            return {
                'wavelet_detail_energy': np.nan,
                'wavelet_smoothness': np.nan,
                'wavelet_max_detail_level': np.nan
            }

        max_level = min(level, pywt.dwt_max_level(len(valid), pywt.Wavelet(wavelet).dec_len))
        if max_level < 1:
            return {
                'wavelet_detail_energy': np.nan,
                'wavelet_smoothness': np.nan,
                'wavelet_max_detail_level': np.nan
            }

        coeffs = pywt.wavedec(valid, wavelet, level=max_level)
        detail_energies = [np.sum(c ** 2) for c in coeffs[1:]]
        total_energy = np.sum(valid ** 2) + 1e-10

        detail_energy = sum(detail_energies) / total_energy
        approx_energy = np.sum(coeffs[0] ** 2)
        smoothness = approx_energy / (approx_energy + sum(detail_energies) + 1e-10)
        max_level_idx = int(np.argmax(detail_energies)) + 1 if detail_energies else np.nan

        return {
            'wavelet_detail_energy': detail_energy,
            'wavelet_smoothness': smoothness,
            'wavelet_max_detail_level': max_level_idx
        }
    except Exception:
        return {
            'wavelet_detail_energy': np.nan,
            'wavelet_smoothness': np.nan,
            'wavelet_max_detail_level': np.nan
        }



def calculate_rebound_metrics(post_data, baseline, window_label,
                               expected_post_baseline=None):
    """
    Calculate standard rebound metrics for any window definition.
    expected_post_baseline: time-of-day adjusted expected consumption
    during the post window. If provided, rebound_percent uses this
    instead of the pre-outage baseline, eliminating the ToD confound.
    """
    if len(post_data) < 1 or baseline <= 0:
        return {
            f'rebound_kWh_{window_label}': np.nan,
            f'rebound_duration_h_{window_label}': np.nan,
            f'peak_rebound_kW_{window_label}': np.nan,
            f'rebound_ratio_{window_label}': np.nan,
            f'rebound_percent_{window_label}': np.nan,
            f'window_hours_{window_label}': np.nan
        }

    excess_kW = (post_data - baseline).clip(lower=0)
    rebound_excess_kWh = excess_kW.sum() * (1/60)
    rebound_duration_hours = (post_data > baseline * 1.1).sum() / 60
    peak_rebound_kW = excess_kW.max()
    post_mean = post_data.mean()
    rebound_ratio = post_mean / baseline if baseline > 0 else 0

    # Use ToD-adjusted expected if available, else fall back to pre-baseline
    comparison_base = expected_post_baseline if expected_post_baseline else baseline
    rebound_percent = ((post_mean - comparison_base) / comparison_base * 100
                       ) if comparison_base > 0 else 0
    window_hours = len(post_data) / 60

    return {
        f'rebound_kWh_{window_label}': rebound_excess_kWh,
        f'rebound_duration_h_{window_label}': rebound_duration_hours,
        f'peak_rebound_kW_{window_label}': peak_rebound_kW,
        f'rebound_ratio_{window_label}': rebound_ratio,
        f'rebound_percent_{window_label}': rebound_percent,
        f'window_hours_{window_label}': window_hours
    }


