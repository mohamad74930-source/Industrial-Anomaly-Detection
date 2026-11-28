# Industrial Anomaly Detection

An early-stage Python prototype for detecting unusual industrial sensor readings using Isolation Forest. It is intended as a secondary advisory monitoring system, not a safety controller.

## Features
- Reproducible synthetic temperature, pressure and vibration data.
- Independent normal training data and labeled synthetic evaluation data.
- Anomaly scores, simulated console alerts, classification metrics and plots.

## Quick start
Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python main.py
python -m pytest -q
```

Results appear in `outputs/`: predictions.csv, metrics.txt and anomalies.png. Red markers indicate flagged timestamps, not necessarily the sensor responsible.

## Limitations
This prototype uses synthetic data only. It has not been validated on industrial equipment. The anomaly threshold is illustrative, and the model does not yet capture temporal dependencies or distinguish sensor faults from process faults. Console alerts are simulated. No production integration or safety guarantees are provided.

## Roadmap
- Obtain authorized historical data and sensor metadata.
- Validate timestamps, missing readings and maintenance labels.
- Add temporal features and compare baseline models.
- Evaluate using chronological splits, false-alarm rates and detection delay.
- Calibrate thresholds with domain experts.

Do not publish confidential factory data or credentials. No adoption or production performance is claimed.
