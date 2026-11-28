from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from data_generator import FEATURES

class AnomalyDetector:
    def __init__(self, contamination=0.05):
        self.model = make_pipeline(SimpleImputer(strategy='median'), IsolationForest(n_estimators=150, contamination=contamination, random_state=42))

    def fit(self, data):
        self.model.fit(data[FEATURES])
        return self

    def predict(self, data):
        return (self.model.predict(data[FEATURES]) == -1).astype(int)

    def score(self, data):
        return -self.model.decision_function(data[FEATURES])
