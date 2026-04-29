"""
EMG+IMU Preprocessing Pipeline
===============================
Single self-contained script that processes raw EMG+IMU sensor data through:
  Step 0: Dataset exploration and reporting
  Step 1: Signal preprocessing (filtering, rectification, envelope, quaternion processing)
  Step 2: Windowed segmentation (1s, 3s, 5s windows with 50% overlap)
  Step 3: Feature extraction (302 features per window)
  Step 4: Save outputs to data/processed/

Usage: .venv/Scripts/python scripts/preprocess.py
"""

import os
import time
import warnings
import pickle
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy.signal import resample
from scipy.stats import skew, kurtosis
from sklearn.decomposition import NMF
from pyts.image import RecurrencePlot, GramianAngularField

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw", "nas")
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")

SAMPLING_RATE = 200  # Hz
NYQUIST = SAMPLING_RATE / 2.0  # 100 Hz

# EMG filtering
EMG_BANDPASS_LOW = 20.0   # Hz
EMG_BANDPASS_HIGH = 95.0  # Hz (capped below Nyquist; spec says 450 Hz but Fs=200)
EMG_BANDPASS_ORDER = 4
NOTCH_FREQ = 50.0         # Hz (power line)
NOTCH_Q = 30.0
RMS_WINDOW = 100          # samples (0.5s at 200 Hz)

# Windowing
WINDOW_CONFIGS = {
    "1s": {"size": 200, "stride": 100},
    "2s": {"size": 400, "stride": 200},
    "3s": {"size": 600, "stride": 300},
    "4s": {"size": 800, "stride": 400},
    "5s": {"size": 1000, "stride": 500},
}
EDGE_DISCARD = 2  # discard first/last N windows per file

# Columns
MUSCLES = ["Biceps", "Triceps", "Gastrocnemious", "Rectus"]
EMG_COLS = [f"{m}_EMG" for m in MUSCLES]
QUAT_COLS = {m: [f"{m}_Q{i}" for i in range(1, 5)] for m in MUSCLES}
ALL_SIGNAL_COLS = []
for m in MUSCLES:
    ALL_SIGNAL_COLS.append(f"{m}_EMG")
    ALL_SIGNAL_COLS.extend([f"{m}_Q{i}" for i in range(1, 5)])
# 20 channels total: 4 muscles x (1 EMG envelope + 4 quaternion components)

# Willison amplitude threshold
WILLISON_THRESH = 0.01

# Participants
ALL_PARTICIPANTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]

# Selected exercises (only these will be processed for windowing/features)
SELECTED_EXERCISES = [
    "Burpees",
    "High knee run",
    "Jump squats",
    "Lunge (left leg forward)",
    "Lunge (right leg forward)",
    "Push-ups",
    "Standard squat",
    "Triceps push-ups",
    "Wide squat",
]

# Merge similar classes: 9 raw exercises -> 6 output classes
LABEL_MERGE = {
    "Triceps push-ups": "Push-ups",
    "Lunge (left leg forward)": "Lunge",
    "Lunge (right leg forward)": "Lunge",
}

# Minimum signal length for filtering (padlen for 4th order Butterworth = 3*max(len(b),len(a)) = 27)
MIN_SIGNAL_LENGTH = 30


# ============================================================================
# STEP 0: DATASET EXPLORATION
# ============================================================================

def normalize_filename(name):
    """Normalize filename for matching: lowercase, collapse whitespace."""
    return " ".join(name.lower().split())


def match_files(label_files, signal_files):
    """Match label files to signal files with fuzzy matching.

    Handles known mismatches:
    - 'Bridging hold' (label) -> 'Bridging hold (lying on back)' (signal)
    - 'Side plank rot.(L side)' vs 'Side plank rot. (L side)' (space normalization)
    """
    matches = []
    unmatched_labels = []
    used_signals = set()

    # Build normalized signal file lookup
    sig_norm = {}
    for sf in signal_files:
        name = sf.replace(".csv", "")
        sig_norm[normalize_filename(name)] = sf

    for lf in label_files:
        label_name = lf.replace(".csv", "")
        label_norm = normalize_filename(label_name)

        matched = False

        # 1. Exact normalized match
        if label_norm in sig_norm:
            sf = sig_norm[label_norm]
            if sf not in used_signals:
                matches.append((lf, sf))
                used_signals.add(sf)
                matched = True

        # 2. Prefix match: label name is a prefix of signal name
        if not matched:
            for sn, sf in sig_norm.items():
                if sf not in used_signals and sn.startswith(label_norm):
                    matches.append((lf, sf))
                    used_signals.add(sf)
                    matched = True
                    break

        # 3. Space-collapsed match (handles "rot.(L" vs "rot. (L")
        if not matched:
            label_collapsed = label_norm.replace(" ", "")
            for sn, sf in sig_norm.items():
                if sf not in used_signals and sn.replace(" ", "") == label_collapsed:
                    matches.append((lf, sf))
                    used_signals.add(sf)
                    matched = True
                    break

        if not matched:
            unmatched_labels.append(lf)

    unmatched_signals = [sf for sf in signal_files if sf not in used_signals]
    return matches, unmatched_labels, unmatched_signals


def explore_dataset():
    """Step 0: Scan dataset and produce exploration report."""
    print("=" * 60)
    print("STEP 0: Dataset Exploration")
    print("=" * 60)

    report_lines = []
    report_lines.append("EMG+IMU Dataset Exploration Report")
    report_lines.append("=" * 50)
    report_lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"Sampling rate: {SAMPLING_RATE} Hz")
    report_lines.append(f"Nyquist frequency: {NYQUIST} Hz")
    report_lines.append(f"NOTE: Bandpass upper bound capped at {EMG_BANDPASS_HIGH} Hz (below Nyquist)")
    report_lines.append(f"NOTE: Frequency bands 100-200 Hz and 200-450 Hz omitted (above Nyquist)")
    report_lines.append("")

    all_exercises = set()
    total_files = 0
    total_matched = 0
    total_unmatched_labels = 0
    total_unmatched_signals = 0
    participant_info = {}
    nan_info = {}

    for pid in ALL_PARTICIPANTS:
        p_dir = os.path.join(RAW_DIR, str(pid))
        ex_dir = os.path.join(p_dir, "exercises")
        sig_dir = os.path.join(p_dir, "exercises_signals")

        if not os.path.isdir(ex_dir) or not os.path.isdir(sig_dir):
            report_lines.append(f"P{pid}: MISSING directories")
            continue

        label_files = sorted([f for f in os.listdir(ex_dir) if f.endswith(".csv")])
        signal_files = sorted([f for f in os.listdir(sig_dir) if f.endswith(".csv")])

        matches, unmatched_l, unmatched_s = match_files(label_files, signal_files)

        total_files += len(matches)
        total_matched += len(matches)
        total_unmatched_labels += len(unmatched_l)
        total_unmatched_signals += len(unmatched_s)

        # Scan signals for stats
        signal_lengths = []
        nan_counts = 0
        for lf, sf in matches:
            ex_name = sf.replace(".csv", "")
            all_exercises.add(ex_name)
            sig_path = os.path.join(sig_dir, sf)
            df = pd.read_csv(sig_path)
            signal_lengths.append(len(df))
            nans = df[ALL_SIGNAL_COLS].isna().sum().sum()
            if nans > 0:
                nan_counts += nans
                nan_info[f"P{pid}/{ex_name}"] = int(nans)

        participant_info[pid] = {
            "matched": len(matches),
            "unmatched_labels": unmatched_l,
            "unmatched_signals": len(unmatched_s),
            "signal_lengths": signal_lengths,
        }

        report_lines.append(
            f"P{pid}: {len(matches)} matched, "
            f"{len(unmatched_l)} unmatched labels, "
            f"{len(unmatched_s)} unmatched signals, "
            f"signal lengths: {min(signal_lengths)}-{max(signal_lengths)} samples"
        )
        if unmatched_l:
            for ul in unmatched_l:
                report_lines.append(f"  Unmatched label: {ul}")

    report_lines.append("")
    report_lines.append(f"Total participants: {len(ALL_PARTICIPANTS)}")
    report_lines.append(f"Total matched files: {total_matched}")
    report_lines.append(f"Total unmatched labels: {total_unmatched_labels}")
    report_lines.append(f"Total unmatched signals: {total_unmatched_signals}")
    report_lines.append(f"Unique exercises: {len(all_exercises)}")
    report_lines.append("")
    report_lines.append("All exercises found:")
    for ex in sorted(all_exercises):
        report_lines.append(f"  - {ex}")

    report_lines.append("")
    report_lines.append("Files with NaN values:")
    if nan_info:
        for key, count in sorted(nan_info.items()):
            report_lines.append(f"  {key}: {count} NaN values")
    else:
        report_lines.append("  None")

    report_lines.append("")
    report_lines.append("Quality label distributions:")

    # Collect quality labels across all participants
    quality_values = []
    for pid in ALL_PARTICIPANTS:
        ex_dir = os.path.join(RAW_DIR, str(pid), "exercises")
        if not os.path.isdir(ex_dir):
            continue
        for f in os.listdir(ex_dir):
            if not f.endswith(".csv"):
                continue
            df = pd.read_csv(os.path.join(ex_dir, f))
            if "overall quality" in df.columns:
                quality_values.extend(df["overall quality"].dropna().tolist())

    if quality_values:
        q_arr = np.array(quality_values, dtype=int)
        report_lines.append(f"  Range: {q_arr.min()}-{q_arr.max()}")
        report_lines.append(f"  Mean: {q_arr.mean():.2f}, Median: {np.median(q_arr):.1f}")
        for v in sorted(np.unique(q_arr)):
            count = np.sum(q_arr == v)
            report_lines.append(f"  Score {v}: {count} ({100*count/len(q_arr):.1f}%)")

    # Save report
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "exploration_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"  Report saved to {report_path}")
    print(f"  {total_matched} matched files across {len(ALL_PARTICIPANTS)} participants")
    print(f"  {len(all_exercises)} unique exercises")

    return participant_info


# ============================================================================
# STEP 1: SIGNAL PREPROCESSING
# ============================================================================

def design_filters():
    """Pre-compute filter coefficients."""
    # Bandpass filter for EMG
    b_bp, a_bp = scipy_signal.butter(
        EMG_BANDPASS_ORDER,
        [EMG_BANDPASS_LOW / NYQUIST, EMG_BANDPASS_HIGH / NYQUIST],
        btype="band"
    )
    # Notch filter for 50 Hz
    b_notch, a_notch = scipy_signal.iirnotch(NOTCH_FREQ / NYQUIST, NOTCH_Q)

    return b_bp, a_bp, b_notch, a_notch


def preprocess_emg(emg_signal, b_bp, a_bp, b_notch, a_notch):
    """Process a single EMG channel.

    Returns: filtered, rectified, envelope
    """
    # Bandpass filter
    filtered = scipy_signal.filtfilt(b_bp, a_bp, emg_signal)
    # Notch filter
    filtered = scipy_signal.filtfilt(b_notch, a_notch, filtered)
    # Full-wave rectification
    rectified = np.abs(filtered)
    # RMS envelope (sliding window)
    kernel = np.ones(RMS_WINDOW) / RMS_WINDOW
    envelope = np.sqrt(np.convolve(rectified ** 2, kernel, mode="same"))

    return filtered, rectified, envelope


def quaternion_conjugate(q):
    """Compute quaternion conjugate. q shape: (N, 4) -> [w, x, y, z]."""
    conj = q.copy()
    conj[:, 1:] = -conj[:, 1:]
    return conj


def hamilton_product(q1, q2):
    """Hamilton product of two quaternion arrays. Shape: (N, 4) each."""
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2

    return np.column_stack([w, x, y, z])


def preprocess_quaternions(quat_array):
    """Process quaternion data for one muscle.

    Args:
        quat_array: (N, 4) array of [Q1, Q2, Q3, Q4]

    Returns:
        q_rel: (N, 4) relative quaternion orientation
    """
    q = quat_array.copy()

    # Unwrap: fix sign flips via dot product check
    for i in range(1, len(q)):
        if np.dot(q[i], q[i-1]) < 0:
            q[i] = -q[i]

    # Relative orientation: q_rel = q0_conj * q_t
    q0 = q[0:1]  # (1, 4) - reference orientation
    q0_conj = quaternion_conjugate(q0)
    q0_conj_broadcast = np.repeat(q0_conj, len(q), axis=0)
    q_rel = hamilton_product(q0_conj_broadcast, q)

    return q_rel


def preprocess_participant_files(pid, matches):
    """Preprocess all matched files for one participant.

    Returns:
        processed_files: list of dicts with processed data per file
        zscore_stats: dict of (mean, std) per muscle for envelope z-scoring
    """
    p_dir = os.path.join(RAW_DIR, str(pid))
    sig_dir = os.path.join(p_dir, "exercises_signals")
    ex_dir = os.path.join(p_dir, "exercises")

    b_bp, a_bp, b_notch, a_notch = design_filters()

    # First pass: process signals, collect envelopes for z-score computation
    processed_files = []
    all_envelopes = {m: [] for m in MUSCLES}

    for label_file, signal_file in matches:
        sig_path = os.path.join(sig_dir, signal_file)
        lab_path = os.path.join(ex_dir, label_file)

        df_sig = pd.read_csv(sig_path)
        df_lab = pd.read_csv(lab_path)

        # Skip files with too few samples for filtering
        if len(df_sig) < MIN_SIGNAL_LENGTH:
            continue

        # NaN handling: forward-fill then back-fill
        df_sig = df_sig.ffill().bfill()
        # If still NaN (entire column), fill with 0
        df_sig = df_sig.fillna(0.0)

        file_data = {
            "signal_file": signal_file,
            "label_file": label_file,
            "exercise": signal_file.replace(".csv", ""),
            "labels": df_lab,
            "n_samples": len(df_sig),
            "filtered_emg": {},
            "rectified_emg": {},
            "envelope_emg": {},
            "quaternions": {},
        }

        # Process each muscle
        for m in MUSCLES:
            emg = df_sig[f"{m}_EMG"].values.astype(float)
            filtered, rectified, envelope = preprocess_emg(emg, b_bp, a_bp, b_notch, a_notch)

            file_data["filtered_emg"][m] = filtered
            file_data["rectified_emg"][m] = rectified
            file_data["envelope_emg"][m] = envelope
            all_envelopes[m].append(envelope)

            # Quaternions
            q_cols = QUAT_COLS[m]
            q_arr = df_sig[q_cols].values.astype(float)
            q_rel = preprocess_quaternions(q_arr)
            file_data["quaternions"][m] = q_rel

        processed_files.append(file_data)

    # Compute z-score stats per muscle (from concatenated envelopes across all files)
    zscore_stats = {}
    for m in MUSCLES:
        concat = np.concatenate(all_envelopes[m])
        mean = np.mean(concat)
        std = np.std(concat)
        if std < 1e-10:
            std = 1.0  # avoid division by zero
        zscore_stats[m] = (mean, std)

    # Second pass: apply z-score normalization to envelopes
    for fd in processed_files:
        for m in MUSCLES:
            mean, std = zscore_stats[m]
            fd["envelope_emg"][m] = (fd["envelope_emg"][m] - mean) / std

    return processed_files, zscore_stats


# ============================================================================
# STEP 2: WINDOWED SEGMENTATION
# ============================================================================

def create_windows(file_data, window_size, stride):
    """Create windows from a single processed file.

    Each window has 20 channels: 4 muscles x (1 EMG envelope + 4 quaternion).

    Returns:
        windows: (N_windows, window_size, 20) array
        Or None if not enough samples for any windows after edge discard.
    """
    n_samples = file_data["n_samples"]

    # Calculate total windows
    n_windows_total = (n_samples - window_size) // stride + 1
    if n_windows_total <= 2 * EDGE_DISCARD:
        return None

    # Discard first and last EDGE_DISCARD windows
    start_idx = EDGE_DISCARD
    end_idx = n_windows_total - EDGE_DISCARD

    windows = []
    for w_idx in range(start_idx, end_idx):
        start = w_idx * stride
        end = start + window_size

        if end > n_samples:
            break

        # Build 20-channel window
        channels = []
        for m in MUSCLES:
            channels.append(file_data["envelope_emg"][m][start:end])
            for qi in range(4):
                channels.append(file_data["quaternions"][m][start:end, qi])

        window = np.column_stack(channels)  # (window_size, 20)
        windows.append(window)

    if len(windows) == 0:
        return None

    return np.array(windows)


# ============================================================================
# STEP 3: FEATURE EXTRACTION
# ============================================================================

def compute_fft(signal_1d, fs=SAMPLING_RATE):
    """Compute single-sided FFT magnitude and frequencies."""
    n = len(signal_1d)
    fft_vals = np.fft.rfft(signal_1d)
    fft_mag = np.abs(fft_vals)
    freqs = np.fft.rfftfreq(n, d=1.0/fs)
    return freqs, fft_mag


def spectral_entropy(psd):
    """Compute spectral entropy from a power spectral density."""
    psd_norm = psd / (psd.sum() + 1e-12)
    psd_norm = psd_norm[psd_norm > 0]
    return -np.sum(psd_norm * np.log2(psd_norm + 1e-12))


def extract_emg_features(filtered_emg, rectified_emg, envelope_emg):
    """Extract features from EMG signals for one muscle in one window.

    Args:
        filtered_emg: filtered EMG signal (for zero crossings, slope sign changes)
        rectified_emg: rectified EMG (for frequency features)
        envelope_emg: RMS envelope (for time domain features)

    Returns:
        dict of feature_name -> value (34 features)
    """
    feat = {}
    sig = envelope_emg
    n = len(sig)

    # Time domain features (24)
    feat["mean"] = np.mean(sig)
    feat["median"] = np.median(sig)
    feat["std"] = np.std(sig)
    feat["var"] = np.var(sig)
    feat["rms"] = np.sqrt(np.mean(sig ** 2))
    feat["peak"] = np.max(np.abs(sig))
    feat["time_to_peak"] = np.argmax(np.abs(sig)) / n
    feat["min"] = np.min(sig)
    feat["range"] = np.max(sig) - np.min(sig)
    feat["iemg"] = np.sum(np.abs(sig))
    feat["mav"] = np.mean(np.abs(sig))

    # Waveform length
    feat["waveform_length"] = np.sum(np.abs(np.diff(sig)))

    # Zero crossing rate (from filtered signal, before rectification)
    zc = np.sum(np.diff(np.sign(filtered_emg)) != 0)
    feat["zero_crossing_rate"] = zc / n

    # Slope sign changes
    diff_sig = np.diff(filtered_emg)
    ssc = np.sum(np.diff(np.sign(diff_sig)) != 0)
    feat["slope_sign_changes"] = ssc / n

    # Willison amplitude
    diff_abs = np.abs(np.diff(sig))
    feat["willison_amplitude"] = np.sum(diff_abs > WILLISON_THRESH)

    feat["skewness"] = skew(sig)
    feat["kurtosis"] = kurtosis(sig)
    feat["iqr"] = np.percentile(sig, 75) - np.percentile(sig, 25)
    feat["energy"] = np.sum(sig ** 2)
    feat["log_detector"] = np.exp(np.mean(np.log(np.abs(sig) + 1e-12)))
    feat["p10"] = np.percentile(sig, 10)
    feat["p25"] = np.percentile(sig, 25)
    feat["p75"] = np.percentile(sig, 75)
    feat["p90"] = np.percentile(sig, 90)

    # Frequency domain features (10) - from rectified signal
    freqs, fft_mag = compute_fft(rectified_emg)
    power = fft_mag ** 2
    total_power = np.sum(power) + 1e-12

    # Mean/median/peak frequency
    if total_power > 1e-12:
        feat["mean_freq"] = np.sum(freqs * power) / total_power
        cumulative_power = np.cumsum(power)
        median_idx = np.searchsorted(cumulative_power, total_power / 2)
        median_idx = min(median_idx, len(freqs) - 1)
        feat["median_freq"] = freqs[median_idx]
        feat["peak_freq"] = freqs[np.argmax(power)]
    else:
        feat["mean_freq"] = 0.0
        feat["median_freq"] = 0.0
        feat["peak_freq"] = 0.0

    feat["mean_power"] = np.mean(power)
    feat["total_power"] = np.sum(power)
    feat["spectral_entropy"] = spectral_entropy(power)

    # Band powers (2 bands feasible at 200 Hz)
    band_20_50 = np.sum(power[(freqs >= 20) & (freqs < 50)])
    band_50_100 = np.sum(power[(freqs >= 50) & (freqs <= 100)])
    feat["band_20_50_power"] = band_20_50
    feat["band_50_100_power"] = band_50_100
    feat["band_20_50_ratio"] = band_20_50 / total_power
    feat["band_50_100_ratio"] = band_50_100 / total_power

    return feat


def extract_quaternion_features(q_rel):
    """Extract features from quaternion data for one muscle in one window.

    Args:
        q_rel: (window_size, 4) relative quaternion array

    Returns:
        dict of feature_name -> value (38 features)
    """
    feat = {}
    dt = 1.0 / SAMPLING_RATE

    # Per-component features (7 each x 4 = 28)
    for qi in range(4):
        comp = q_rel[:, qi]
        prefix = f"q{qi+1}_"
        feat[f"{prefix}mean"] = np.mean(comp)
        feat[f"{prefix}std"] = np.std(comp)
        feat[f"{prefix}range"] = np.max(comp) - np.min(comp)
        feat[f"{prefix}min"] = np.min(comp)
        feat[f"{prefix}max"] = np.max(comp)
        feat[f"{prefix}skewness"] = skew(comp)
        feat[f"{prefix}kurtosis"] = kurtosis(comp)

    # Derived features (10)

    # Angular velocity from quaternion differences
    # q_dot ≈ (q[t+1] - q[t]) / dt, angular_vel ≈ 2 * ||q_dot||
    q_diff = np.diff(q_rel, axis=0) / dt
    ang_vel = 2.0 * np.linalg.norm(q_diff, axis=1)

    feat["angular_velocity_mean"] = np.mean(ang_vel)
    feat["angular_velocity_std"] = np.std(ang_vel)
    feat["angular_velocity_peak"] = np.max(ang_vel)
    feat["angular_velocity_rms"] = np.sqrt(np.mean(ang_vel ** 2))

    # Range of motion (max angular displacement from reference)
    # Since q_rel is relative to q0, the angle is 2*arccos(|w|)
    angles = 2.0 * np.arccos(np.clip(np.abs(q_rel[:, 0]), 0, 1))
    feat["range_of_motion"] = np.max(angles) - np.min(angles)

    # Jerk (derivative of angular velocity)
    ang_jerk = np.diff(ang_vel) / dt
    feat["rms_jerk"] = np.sqrt(np.mean(ang_jerk ** 2))

    # Arc length (total angular displacement)
    feat["arc_length"] = np.sum(ang_vel * dt)

    # Dominant frequency (from angular velocity FFT)
    if len(ang_vel) > 1:
        freqs, fft_mag = compute_fft(ang_vel)
        power = fft_mag ** 2
        feat["dominant_freq"] = freqs[np.argmax(power)] if np.sum(power) > 0 else 0.0
        feat["spectral_entropy"] = spectral_entropy(power)
    else:
        feat["dominant_freq"] = 0.0
        feat["spectral_entropy"] = 0.0

    # Time stationary (fraction of time angular velocity is below threshold)
    stationary_thresh = 0.1  # rad/s
    feat["time_stationary"] = np.sum(ang_vel < stationary_thresh) / len(ang_vel)

    return feat


def extract_cross_muscle_features(envelopes, filtered_emgs):
    """Extract cross-muscle features.

    Args:
        envelopes: dict muscle_name -> envelope array (window)
        filtered_emgs: dict muscle_name -> filtered array (window)

    Returns:
        dict of feature_name -> value (14 features)
    """
    feat = {}

    # Co-contraction index for antagonist pairs
    pairs_cocontract = [("Biceps", "Triceps"), ("Gastrocnemious", "Rectus")]
    for m1, m2 in pairs_cocontract:
        e1 = envelopes[m1]
        e2 = envelopes[m2]
        # Co-contraction: overlap of activation
        min_activation = np.minimum(np.abs(e1), np.abs(e2))
        max_activation = np.maximum(np.abs(e1), np.abs(e2))
        denom = np.sum(max_activation) + 1e-12
        cci = np.sum(min_activation) / denom
        feat[f"cocontraction_{m1}_{m2}"] = cci

    # All muscle pairs for correlation and time lag
    muscle_pairs = []
    for i in range(len(MUSCLES)):
        for j in range(i+1, len(MUSCLES)):
            muscle_pairs.append((MUSCLES[i], MUSCLES[j]))

    for m1, m2 in muscle_pairs:
        e1 = envelopes[m1]
        e2 = envelopes[m2]

        # Pearson correlation
        if np.std(e1) < 1e-12 or np.std(e2) < 1e-12:
            feat[f"corr_{m1}_{m2}"] = 0.0
        else:
            feat[f"corr_{m1}_{m2}"] = np.corrcoef(e1, e2)[0, 1]

        # Time lag of peak activation
        peak1 = np.argmax(np.abs(e1))
        peak2 = np.argmax(np.abs(e2))
        feat[f"peak_lag_{m1}_{m2}"] = (peak1 - peak2) / SAMPLING_RATE

    return feat


def extract_window_features(file_data, window_start, window_size):
    """Extract all 302 features from one window.

    Args:
        file_data: processed file data dict
        window_start: start sample index
        window_size: window length in samples

    Returns:
        dict of feature_name -> value
    """
    end = window_start + window_size
    all_features = {}

    envelopes = {}
    filtered_emgs = {}

    for m in MUSCLES:
        # Extract window slices
        filtered_w = file_data["filtered_emg"][m][window_start:end]
        rectified_w = file_data["rectified_emg"][m][window_start:end]
        envelope_w = file_data["envelope_emg"][m][window_start:end]
        q_rel_w = file_data["quaternions"][m][window_start:end]

        envelopes[m] = envelope_w
        filtered_emgs[m] = filtered_w

        # EMG features (34 per muscle)
        emg_feat = extract_emg_features(filtered_w, rectified_w, envelope_w)
        for k, v in emg_feat.items():
            all_features[f"{m}_emg_{k}"] = v

        # Quaternion features (38 per muscle)
        q_feat = extract_quaternion_features(q_rel_w)
        for k, v in q_feat.items():
            all_features[f"{m}_quat_{k}"] = v

    # Cross-muscle features (14)
    cross_feat = extract_cross_muscle_features(envelopes, filtered_emgs)
    all_features.update(cross_feat)

    return all_features


# ============================================================================
# NMF MUSCLE SYNERGY EXTRACTION
# ============================================================================

NMF_N_COMPONENTS = 3
NMF_MAX_ITER = 200
EMG_CHANNEL_INDICES = [0, 5, 10, 15]  # EMG envelope indices in 20-channel windows

IMAGE_SIZE = 64
IMAGE_WINDOW_CONFIGS = ["3s", "5s"]


def extract_synergy_features(emg_4ch, n_components=NMF_N_COMPONENTS):
    """Extract NMF muscle synergy features from a single window.

    Args:
        emg_4ch: (window_size, 4) EMG envelope array

    Returns:
        dict of feature_name -> float value (35 features)
    """
    features = {}

    # Shift to non-negative
    X = emg_4ch - emg_4ch.min() + 1e-8

    try:
        model = NMF(n_components=n_components, init="nndsvda",
                     max_iter=NMF_MAX_ITER, random_state=42)
        W = model.fit_transform(X)  # (window_size, n_components)
        H = model.components_        # (n_components, 4)

        # H matrix — synergy weights (12 features)
        muscle_names = ["biceps", "triceps", "gastro", "rectus"]
        for c in range(n_components):
            for mi, mn in enumerate(muscle_names):
                features[f"synergy{c}_{mn}_weight"] = float(H[c, mi])

        # W matrix — activation stats (15 features)
        for c in range(n_components):
            col = W[:, c]
            features[f"synergy{c}_act_mean"] = float(col.mean())
            features[f"synergy{c}_act_std"] = float(col.std())
            features[f"synergy{c}_act_max"] = float(col.max())
            # Time to peak (fraction of window)
            features[f"synergy{c}_act_peak_time"] = float(np.argmax(col) / max(len(col) - 1, 1))
            # Duration above half-max (fraction of window)
            half_max = col.max() / 2.0
            features[f"synergy{c}_act_duration"] = float((col > half_max).sum() / len(col))

        # VAF — Variance Accounted For (1 feature)
        X_hat = W @ H
        ss_total = np.sum(X ** 2)
        ss_residual = np.sum((X - X_hat) ** 2)
        vaf = 1.0 - ss_residual / max(ss_total, 1e-10)
        features["synergy_vaf_total"] = float(vaf)

        # Per-component VAF (3 features)
        for c in range(n_components):
            X_c = np.outer(W[:, c], H[c, :])
            vaf_c = np.sum(X_c ** 2) / max(ss_total, 1e-10)
            features[f"synergy{c}_vaf"] = float(vaf_c)

        # Synergy dominance (1 feature)
        component_vafs = [features[f"synergy{c}_vaf"] for c in range(n_components)]
        features["synergy_dominance"] = float(max(component_vafs) / max(sum(component_vafs), 1e-10))

        # Pairwise activation overlap — correlation between W columns (3 features)
        for i in range(n_components):
            for j in range(i + 1, n_components):
                corr = np.corrcoef(W[:, i], W[:, j])[0, 1]
                features[f"synergy_overlap_{i}_{j}"] = float(corr) if np.isfinite(corr) else 0.0

    except Exception:
        # NMF failed — fill with zeros
        n_feat = 12 + 15 + 1 + n_components + 1 + n_components * (n_components - 1) // 2
        muscle_names = ["biceps", "triceps", "gastro", "rectus"]
        for c in range(n_components):
            for mn in muscle_names:
                features[f"synergy{c}_{mn}_weight"] = 0.0
            for suffix in ["act_mean", "act_std", "act_max", "act_peak_time", "act_duration"]:
                features[f"synergy{c}_{suffix}"] = 0.0
            features[f"synergy{c}_vaf"] = 0.0
        features["synergy_vaf_total"] = 0.0
        features["synergy_dominance"] = 0.0
        for i in range(n_components):
            for j in range(i + 1, n_components):
                features[f"synergy_overlap_{i}_{j}"] = 0.0

    return features


# ============================================================================
# RP / GASF / GADF IMAGE TRANSFORMS
# ============================================================================

def compute_image_transforms(all_windows, image_size=IMAGE_SIZE):
    """Compute RP + GASF + GADF images from windowed EMG data.

    Args:
        all_windows: list of (window_size, 20) arrays

    Returns:
        images: (N, 12, image_size, image_size) float16 array
                12 channels = 4 muscles × 3 transforms (RP, GASF, GADF)
    """
    N = len(all_windows)
    if N == 0:
        return np.zeros((0, 12, image_size, image_size), dtype=np.float16)

    window_size = all_windows[0].shape[0]

    # Extract and downsample EMG channels
    # Shape: (N, 4, image_size) after downsampling
    emg_downsampled = np.zeros((N, 4, image_size), dtype=np.float32)
    for i, w in enumerate(all_windows):
        for mi, ch_idx in enumerate(EMG_CHANNEL_INDICES):
            emg_downsampled[i, mi] = resample(w[:, ch_idx], image_size)

    # Initialize transforms
    rp = RecurrencePlot(threshold="point", percentage=10)
    gasf = GramianAngularField(method="summation", image_size=image_size)
    gadf = GramianAngularField(method="difference", image_size=image_size)

    # Process per muscle, batch all N windows at once
    images = np.zeros((N, 12, image_size, image_size), dtype=np.float16)

    CHUNK = 500  # process in chunks to avoid memory issues
    for mi in range(4):
        muscle_data = emg_downsampled[:, mi, :]  # (N, image_size)

        for start in range(0, N, CHUNK):
            end = min(start + CHUNK, N)
            chunk = muscle_data[start:end]

            rp_img = rp.fit_transform(chunk)      # (chunk, image_size, image_size)
            gasf_img = gasf.fit_transform(chunk)
            gadf_img = gadf.fit_transform(chunk)

            ch_base = mi * 3
            images[start:end, ch_base + 0] = rp_img.astype(np.float16)
            images[start:end, ch_base + 1] = gasf_img.astype(np.float16)
            images[start:end, ch_base + 2] = gadf_img.astype(np.float16)

    return images


# ============================================================================
# STEP 4: SAVE OUTPUTS
# ============================================================================

def save_outputs(windowed_data, feature_data, synergy_data):
    """Save windowed time series, feature matrices, synergy features, and images."""
    os.makedirs(OUT_DIR, exist_ok=True)

    for config_name in WINDOW_CONFIGS:
        wd = windowed_data[config_name]

        # Windowed time series
        windowed_path = os.path.join(OUT_DIR, f"windowed_{config_name}.pkl")
        windowed_payload = {
            "data": np.array(wd["windows"]),
            "exercise_labels": np.array(wd["exercise_labels"]),
            "quality_labels": wd["quality_labels_df"],
            "participant_ids": np.array(wd["participant_ids"]),
            "metadata": {
                "window_size": WINDOW_CONFIGS[config_name]["size"],
                "stride": WINDOW_CONFIGS[config_name]["stride"],
                "sampling_rate": SAMPLING_RATE,
                "channels": [f"{m}_envelope" for m in MUSCLES] +
                           [f"{m}_Q{i}" for m in MUSCLES for i in range(1, 5)],
                "n_channels": 20,
                "edge_discard": EDGE_DISCARD,
            }
        }
        with open(windowed_path, "wb") as f:
            pickle.dump(windowed_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved {windowed_path}: {windowed_payload['data'].shape}")

        # Feature matrix
        fd = feature_data[config_name]
        features_path = os.path.join(OUT_DIR, f"features_{config_name}.pkl")
        features_df = pd.DataFrame(fd["features"])

        # Replace NaN/inf in features
        nan_count = features_df.isna().sum().sum()
        inf_count = np.isinf(features_df.values).sum()
        features_df = features_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        features_payload = {
            "features": features_df,
            "exercise_labels": np.array(fd["exercise_labels"]),
            "quality_labels": fd["quality_labels_df"],
            "participant_ids": np.array(fd["participant_ids"]),
            "metadata": {
                "n_features": len(features_df.columns),
                "feature_names": list(features_df.columns),
                "window_size": WINDOW_CONFIGS[config_name]["size"],
                "stride": WINDOW_CONFIGS[config_name]["stride"],
                "sampling_rate": SAMPLING_RATE,
                "nan_replaced": int(nan_count),
                "inf_replaced": int(inf_count),
            }
        }
        with open(features_path, "wb") as f:
            pickle.dump(features_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved {features_path}: {features_df.shape}, "
              f"NaN replaced: {nan_count}, Inf replaced: {inf_count}")

        # Synergy features
        sd = synergy_data[config_name]
        synergy_path = os.path.join(OUT_DIR, f"synergy_{config_name}.pkl")
        synergy_df = pd.DataFrame(sd["features"])
        synergy_df = synergy_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        synergy_payload = {
            "features": synergy_df,
            "exercise_labels": np.array(sd["exercise_labels"]),
            "quality_labels": sd["quality_labels_df"],
            "participant_ids": np.array(sd["participant_ids"]),
            "metadata": {
                "n_features": len(synergy_df.columns),
                "feature_names": list(synergy_df.columns),
                "n_components": NMF_N_COMPONENTS,
                "window_size": WINDOW_CONFIGS[config_name]["size"],
            }
        }
        with open(synergy_path, "wb") as f:
            pickle.dump(synergy_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved {synergy_path}: {synergy_df.shape}")

        # RP/GASF/GADF images (only for selected window configs)
        if config_name in IMAGE_WINDOW_CONFIGS:
            print(f"  Computing RP/GASF/GADF images for {config_name}...")
            t_img = time.time()
            images = compute_image_transforms(wd["windows"], IMAGE_SIZE)
            img_path = os.path.join(OUT_DIR, f"images_{config_name}.pkl")
            img_payload = {
                "data": images,
                "exercise_labels": np.array(wd["exercise_labels"]),
                "quality_labels": wd["quality_labels_df"],
                "participant_ids": np.array(wd["participant_ids"]),
                "metadata": {
                    "image_size": IMAGE_SIZE,
                    "channels": ["RP", "GASF", "GADF"],
                    "muscles": MUSCLES,
                    "n_muscles": 4,
                    "n_image_channels": 12,
                    "dtype": str(images.dtype),
                    "window_size": WINDOW_CONFIGS[config_name]["size"],
                }
            }
            with open(img_path, "wb") as f:
                pickle.dump(img_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"  Saved {img_path}: {images.shape} ({images.nbytes / 1e6:.1f} MB, {time.time() - t_img:.1f}s)")


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_pipeline():
    """Run the full preprocessing pipeline."""
    t_start = time.time()

    # Step 0: Exploration
    explore_dataset()

    # Initialize storage for all window configs
    windowed_data = {}
    feature_data = {}
    synergy_data = {}
    for config_name in WINDOW_CONFIGS:
        windowed_data[config_name] = {
            "windows": [],
            "exercise_labels": [],
            "quality_labels": [],
            "participant_ids": [],
            "quality_labels_df": None,
        }
        feature_data[config_name] = {
            "features": [],
            "exercise_labels": [],
            "quality_labels": [],
            "participant_ids": [],
            "quality_labels_df": None,
        }
        synergy_data[config_name] = {
            "features": [],
            "exercise_labels": [],
            "quality_labels": [],
            "participant_ids": [],
            "quality_labels_df": None,
        }

    # Process each participant
    print("\n" + "=" * 60)
    print("STEPS 1-3: Signal Preprocessing, Segmentation, Feature Extraction")
    print("=" * 60)

    for pid in ALL_PARTICIPANTS:
        t_p = time.time()
        p_dir = os.path.join(RAW_DIR, str(pid))
        ex_dir = os.path.join(p_dir, "exercises")
        sig_dir = os.path.join(p_dir, "exercises_signals")

        if not os.path.isdir(ex_dir) or not os.path.isdir(sig_dir):
            print(f"  P{pid}: SKIPPING (missing directories)")
            continue

        # Match files and filter to selected exercises
        label_files = sorted([f for f in os.listdir(ex_dir) if f.endswith(".csv")])
        signal_files = sorted([f for f in os.listdir(sig_dir) if f.endswith(".csv")])
        matches, _, _ = match_files(label_files, signal_files)

        # Filter to selected exercises only
        selected_set = set(SELECTED_EXERCISES)
        matches = [(lf, sf) for lf, sf in matches
                   if sf.replace(".csv", "") in selected_set]

        if not matches:
            print(f"  P{pid}: SKIPPING (no matched files)")
            continue

        # Step 1: Preprocess signals
        processed_files, zscore_stats = preprocess_participant_files(pid, matches)

        # Steps 2 & 3: Window and extract features for each file
        for fd in processed_files:
            exercise_name = fd["exercise"]
            labels_df = fd["labels"]

            # Quality label: last column is "overall quality"
            if "overall quality" in labels_df.columns:
                quality_score = int(labels_df["overall quality"].iloc[0])
            else:
                quality_score = -1

            # Get full quality label row as dict
            quality_row = labels_df.iloc[0].to_dict()

            for config_name, config in WINDOW_CONFIGS.items():
                window_size = config["size"]
                stride = config["stride"]
                n_samples = fd["n_samples"]

                # Calculate window indices
                n_windows_total = (n_samples - window_size) // stride + 1
                if n_windows_total <= 2 * EDGE_DISCARD:
                    continue

                start_w = EDGE_DISCARD
                end_w = n_windows_total - EDGE_DISCARD

                for w_idx in range(start_w, end_w):
                    w_start = w_idx * stride
                    w_end = w_start + window_size

                    if w_end > n_samples:
                        break

                    # Build 20-channel window for windowed data
                    channels = []
                    for m in MUSCLES:
                        channels.append(fd["envelope_emg"][m][w_start:w_end])
                        for qi in range(4):
                            channels.append(fd["quaternions"][m][w_start:w_end, qi])
                    window_array = np.column_stack(channels)

                    merged_label = LABEL_MERGE.get(exercise_name, exercise_name)

                    windowed_data[config_name]["windows"].append(window_array)
                    windowed_data[config_name]["exercise_labels"].append(merged_label)
                    windowed_data[config_name]["quality_labels"].append(quality_row)
                    windowed_data[config_name]["participant_ids"].append(pid)

                    # Extract features
                    features = extract_window_features(fd, w_start, window_size)
                    feature_data[config_name]["features"].append(features)
                    feature_data[config_name]["exercise_labels"].append(merged_label)
                    feature_data[config_name]["quality_labels"].append(quality_row)
                    feature_data[config_name]["participant_ids"].append(pid)

                    # Extract NMF synergy features from 4 EMG channels
                    emg_4ch = window_array[:, EMG_CHANNEL_INDICES]  # (window_size, 4)
                    syn_feat = extract_synergy_features(emg_4ch)
                    synergy_data[config_name]["features"].append(syn_feat)
                    synergy_data[config_name]["exercise_labels"].append(merged_label)
                    synergy_data[config_name]["quality_labels"].append(quality_row)
                    synergy_data[config_name]["participant_ids"].append(pid)

        elapsed = time.time() - t_p
        # Count windows per config for this participant
        w_counts = []
        for cn in WINDOW_CONFIGS:
            n = len(windowed_data[cn]["participant_ids"])
            w_counts.append(f"{cn}={n}")
        print(f"  P{pid}: {len(matches)} files, {elapsed:.1f}s | cumulative windows: {', '.join(w_counts)}")

    # Convert quality labels to DataFrames
    for config_name in WINDOW_CONFIGS:
        windowed_data[config_name]["quality_labels_df"] = pd.DataFrame(
            windowed_data[config_name]["quality_labels"]
        )
        feature_data[config_name]["quality_labels_df"] = pd.DataFrame(
            feature_data[config_name]["quality_labels"]
        )
        synergy_data[config_name]["quality_labels_df"] = pd.DataFrame(
            synergy_data[config_name]["quality_labels"]
        )

    # Step 4: Save outputs
    print("\n" + "=" * 60)
    print("STEP 4: Saving Outputs")
    print("=" * 60)
    save_outputs(windowed_data, feature_data, synergy_data)

    t_total = time.time() - t_start
    print(f"\nPipeline completed in {t_total:.1f}s")

    # Summary
    print("\nSummary:")
    for config_name in WINDOW_CONFIGS:
        n_windows = len(windowed_data[config_name]["windows"])
        n_features = len(feature_data[config_name]["features"][0]) if feature_data[config_name]["features"] else 0
        print(f"  {config_name}: {n_windows} windows, {n_features} features each")


if __name__ == "__main__":
    run_pipeline()
