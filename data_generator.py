import numpy as np
import pandas as pd

FEATURES = ['temperature', 'pressure', 'vibration']

def generate(n=2000, seed=42, anomaly_rate=0.05):
    rng = np.random.default_rng(seed)
    values = rng.normal([65, 5, 0.4], [2, 0.2, 0.05], (n, 3))
    labels = np.zeros(n, dtype=int)
    indices = rng.choice(n, int(n * anomaly_rate), replace=False)
    labels[indices] = 1
    channels = rng.integers(0, 3, len(indices))
    values[indices, channels] += rng.choice([-1, 1], len(indices)) * np.array([15, 1.5, 0.35])[channels]
    df = pd.DataFrame(values, columns=FEATURES)
    df.insert(0, 'timestamp', pd.date_range('2026-01-01', periods=n, freq='min'))
    df['is_anomaly'] = labels
    return df
