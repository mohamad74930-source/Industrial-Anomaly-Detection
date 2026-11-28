from data_generator import generate, FEATURES
from anomaly_detection import AnomalyDetector

def test_generator():
    df = generate(n=100, anomaly_rate=0.05)
    assert len(df) == 100
    assert df.is_anomaly.sum() == 5
    assert not df[FEATURES].isna().any().any()

def test_detector():
    model = AnomalyDetector(contamination=0.01).fit(generate(anomaly_rate=0))
    test = generate(n=100, seed=9)
    predictions = model.predict(test)
    assert len(predictions) == 100
    assert set(predictions).issubset({0, 1})
    extreme = test.iloc[:1].copy()
    extreme[FEATURES] = [200, 30, 10]
    assert model.predict(extreme)[0] == 1
