from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from data_generator import generate, FEATURES
from anomaly_detection import AnomalyDetector


def main():
    output = Path('outputs')
    output.mkdir(exist_ok=True)
    train = generate(n=2000, seed=42, anomaly_rate=0)
    test = generate(n=1000, seed=43)
    detector = AnomalyDetector(contamination=0.01).fit(train)
    test['predicted_anomaly'] = detector.predict(test)
    test['anomaly_score'] = detector.score(test)
    report = classification_report(test['is_anomaly'], test['predicted_anomaly'], zero_division=0)
    report += '\nConfusion matrix:\n' + str(confusion_matrix(test['is_anomaly'], test['predicted_anomaly']))
    print(report)
    (output / 'metrics.txt').write_text(report)
    test.to_csv(output / 'predictions.csv', index=False)
    flagged = test[test['predicted_anomaly'] == 1]
    for _, row in flagged.head(10).iterrows():
        print(f"ALERT: {row['timestamp']} | score={row['anomaly_score']:.3f}")
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ax, feature in zip(axes, FEATURES):
        ax.plot(test['timestamp'], test[feature], linewidth=0.7, label='Reading')
        ax.scatter(flagged['timestamp'], flagged[feature], color='red', s=12, label='Flagged timestamp')
        ax.set_ylabel(feature)
        ax.legend(loc='upper right')
    fig.suptitle('Synthetic industrial sensor anomaly detection')
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output / 'anomalies.png', dpi=150)
    plt.close(fig)

if __name__ == '__main__':
    main()
