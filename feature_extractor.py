from pathlib import Path

import numpy as np
import librosa
from scipy.signal import hilbert, find_peaks
from scipy.interpolate import UnivariateSpline


TARGET_SR = 22050
HOP_LENGTH = 512

SUPPORTED_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


BASIC_FEATURES = [
    "rms_mean",
    "rms_peak_to_mean",
    "spectral_bandwidth_mean",
"attack_time",
    "zcr_mean",

]

MFCC_FEATURES = [
    f"mfcc_{i}_mean"
    for i in range(1, 14)
]

FINAL_FEATURES = BASIC_FEATURES + MFCC_FEATURES

POLY_FEATURES = [
    "poly_coef_0",
    "poly_coef_1",
    "poly_coef_2",
    "poly_coef_3",
    "poly_r2",
]


def extract_active_segment(y, threshold=0.03):
    """wave_scopy: возвращает сигнал с первого отсчёта, где |y| > threshold."""
    active_indices = np.where(np.abs(y) > threshold)[0]
    if len(active_indices) == 0:
        return y
    return y[active_indices[0]:]


def envelope_hilbert(signal):
    """Огибающая через преобразование Гильберта."""
    return np.abs(hilbert(signal))


def adaptive_envelope(signal, sample_rate):
    """Огибающая с адаптивным окном через find_peaks."""
    peaks, _ = find_peaks(signal, height=0, distance=sample_rate // 100)
    if len(peaks) < 10:
        return envelope_hilbert(signal)
    try:
        upper_spline = UnivariateSpline(peaks, signal[peaks], s=len(peaks) * 0.05)
        neg_peaks, _ = find_peaks(-signal, height=0, distance=sample_rate // 100)
        lower_spline = UnivariateSpline(neg_peaks, signal[neg_peaks], s=len(neg_peaks) * 0.05)
        upper = upper_spline(np.arange(len(signal)))
        lower = lower_spline(np.arange(len(signal)))
        return np.maximum(upper, np.abs(lower))
    except Exception:
        return envelope_hilbert(signal)


def fit_polynomial_to_envelope(envelope, degree=3, n_points=50):
    """Кубическая аппроксимация огибающей. Возвращает (coeffs, mse, r2, poly)."""
    if len(envelope) == 0:
        zero = np.zeros(degree + 1)
        return zero, 0.0, 0.0, np.poly1d(zero)
    step = max(1, len(envelope) // n_points)
    indices = np.arange(0, len(envelope), step)
    y_sparse = envelope[indices]
    x_norm = indices / len(envelope)
    coeffs = np.polyfit(x_norm, y_sparse, degree)
    poly = np.poly1d(coeffs)
    y_pred = poly(x_norm)
    mse = float(np.mean((y_sparse - y_pred) ** 2))
    ss_tot = np.sum((y_sparse - np.mean(y_sparse)) ** 2)
    r2 = float(1 - np.sum((y_sparse - y_pred) ** 2) / ss_tot) if ss_tot != 0 else 0.0
    return coeffs, mse, r2, poly


def calculate_active_duration(rms, sr, hop_length, threshold_ratio=0.2):
    if len(rms) == 0:
        return 0.0

    max_rms = np.max(rms)

    if max_rms == 0:
        return 0.0

    threshold = max_rms * threshold_ratio
    active_frames = rms > threshold

    active_duration = np.sum(active_frames) * hop_length / sr

    return float(active_duration)


def calculate_attack_time(rms, sr, hop_length, threshold_ratio=0.1):
    if len(rms) == 0:
        return 0.0

    max_rms = np.max(rms)

    if max_rms == 0:
        return 0.0

    threshold = max_rms * threshold_ratio
    active_indices = np.where(rms > threshold)[0]

    if len(active_indices) == 0:
        return 0.0

    start_index = active_indices[0]
    peak_index = int(np.argmax(rms))

    attack_frames = max(peak_index - start_index, 0)
    attack_time = attack_frames * hop_length / sr

    return float(attack_time)


def extract_features_from_audio(file_path):
    file_path = Path(file_path)

    y, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)

    if y is None or len(y) == 0:
        raise ValueError("Аудиофайл пустой или не прочитался")

    y = librosa.util.normalize(y)

    features = {}

    rms = librosa.feature.rms(
        y=y,
        hop_length=HOP_LENGTH
    )[0]

    rms_mean = float(np.mean(rms))
    rms_max = float(np.max(rms))

    features["rms_mean"] = rms_mean
    features["active_duration"] = calculate_active_duration(rms, sr, HOP_LENGTH)
    features["rms_peak_to_mean"] = rms_max / rms_mean if rms_mean != 0 else 0.0
    features["attack_time"] = calculate_attack_time(rms, sr, HOP_LENGTH)

    zcr = librosa.feature.zero_crossing_rate(
        y,
        hop_length=HOP_LENGTH
    )[0]

    features["zcr_mean"] = float(np.mean(zcr))

    spectral_centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr,
        hop_length=HOP_LENGTH
    )[0]

    features["spectral_centroid_mean"] = float(np.mean(spectral_centroid))

    spectral_bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr,
        hop_length=HOP_LENGTH
    )[0]

    features["spectral_bandwidth_mean"] = float(np.mean(spectral_bandwidth))

    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr,
        hop_length=HOP_LENGTH
    )[0]

    features["spectral_rolloff_mean"] = float(np.mean(spectral_rolloff))

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13,
        hop_length=HOP_LENGTH
    )

    for i in range(13):
        features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfcc[i]))

    # --- Сигнатура: polynomial envelope (wave_scopy → Гильберт → полином) ---
    y_active = extract_active_segment(y, threshold=0.03)
    env_h = envelope_hilbert(y_active)
    coeffs, mse, r2, _ = fit_polynomial_to_envelope(env_h, degree=3, n_points=50)
    for i, c in enumerate(coeffs):
        features[f"poly_coef_{i}"] = float(c)
    features["poly_r2"] = r2

    return features