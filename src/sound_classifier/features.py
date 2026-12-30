import numpy as np
def extract_features(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if x.size == 0:
        return np.zeros(6, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    crest_factor = float(peak / rms) if rms > 0 else 0.0
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x))))) if x.size > 1 else 0.0
    fft_mag = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
    spec_sum = float(np.sum(fft_mag))
    centroid = float(np.sum(freqs * fft_mag) / spec_sum) if spec_sum > 0 else 0.0
    low_band = float(np.sum(fft_mag[freqs < 1000.0]) / spec_sum) if spec_sum > 0 else 0.0
    high_band = float(np.sum(fft_mag[freqs >= 4000.0]) / spec_sum) if spec_sum > 0 else 0.0
    return np.array([rms, peak, crest_factor, zcr, centroid, low_band + high_band], dtype=np.float64)
