"""
Visualization Module for Football Table Anomaly Detection
Includes ground truth comparison and detailed performance plots
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import pandas as pd

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

def plot_training_history(history, save_path=None):
    """Plot training and validation loss"""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(history['loss'], label='Training Loss', linewidth=2)
    ax.plot(history['val_loss'], label='Validation Loss', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (MSE)')
    ax.set_title('LSTM Autoencoder Training History (Football Table Data)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    else:
        plt.show()

    plt.close()

def plot_error_distributions_with_labels(train_errors, val_errors, test_errors, y_test, threshold, save_path=None):
    """Plot error distributions with ground truth separation"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Test errors split by ground truth
    test_errors_normal = test_errors[y_test == 0]
    test_errors_anomaly = test_errors[y_test == 1]

    # Plot 1: All distributions
    ax = axes[0, 0]
    ax.hist(train_errors, bins=50, alpha=0.6, label=f'Train (n={len(train_errors):,})', density=True)
    ax.hist(val_errors, bins=50, alpha=0.6, label=f'Val (n={len(val_errors):,})', density=True)
    ax.hist(test_errors, bins=50, alpha=0.6, label=f'Test (n={len(test_errors):,})', density=True)
    ax.axvline(threshold, color='r', linestyle='--', linewidth=2, label=f'Threshold ({threshold:.4f})')
    ax.set_xlabel('Reconstruction Error')
    ax.set_ylabel('Density')
    ax.set_title('Reconstruction Error Distributions')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Test errors by ground truth
    ax = axes[0, 1]
    ax.hist(test_errors_normal, bins=50, alpha=0.7, label=f'Normal (n={len(test_errors_normal):,})', color='green', density=True)
    ax.hist(test_errors_anomaly, bins=50, alpha=0.7, label=f'Anomaly (n={len(test_errors_anomaly):,})', color='red', density=True)
    ax.axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold')
    ax.set_xlabel('Reconstruction Error')
    ax.set_ylabel('Density')
    ax.set_title('Test Errors: Normal vs Anomaly (Ground Truth)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Boxplot comparison
    ax = axes[1, 0]
    data_to_plot = [train_errors, val_errors, test_errors_normal, test_errors_anomaly]
    labels = ['Train\n(Normal)', 'Val\n(Normal)', 'Test\n(Normal)', 'Test\n(Anomaly)']
    bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], ['blue', 'blue', 'green', 'red']):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.axhline(threshold, color='black', linestyle='--', linewidth=2, label='Threshold')
    ax.set_ylabel('Reconstruction Error')
    ax.set_title('Error Distribution Comparison (Boxplot)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Plot 4: Statistics summary
    ax = axes[1, 1]
    ax.axis('off')

    stats_text = f"""
    Error Statistics:

    Train (Normal):
      Mean: {train_errors.mean():.6f}
      Std: {train_errors.std():.6f}
      Max: {train_errors.max():.6f}

    Val (Normal):
      Mean: {val_errors.mean():.6f}
      Std: {val_errors.std():.6f}
      Max: {val_errors.max():.6f}

    Test Normal:
      Mean: {test_errors_normal.mean():.6f}
      Std: {test_errors_normal.std():.6f}
      Max: {test_errors_normal.max():.6f}

    Test Anomaly:
      Mean: {test_errors_anomaly.mean():.6f}
      Std: {test_errors_anomaly.std():.6f}
      Max: {test_errors_anomaly.max():.6f}

    Threshold: {threshold:.6f}
    """

    ax.text(0.1, 0.9, stats_text, fontsize=10, verticalalignment='top', family='monospace')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    else:
        plt.show()

    plt.close()

def plot_confusion_heatmap(y_true, y_pred, save_path=None):
    """Plot confusion matrix as heatmap"""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'],
                ax=ax)

    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix - Football Table Anomaly Detection')

    # Add text annotations
    total = cm.sum()
    accuracy = (cm[0,0] + cm[1,1]) / total
    ax.text(0.5, -0.15, f'Accuracy: {accuracy:.4f} ({(cm[0,0] + cm[1,1])} / {total})',
            ha='center', transform=ax.transAxes, fontsize=12)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    else:
        plt.show()

    plt.close()

def plot_roc_and_pr_curves(y_true, test_errors, save_path=None):
    """Plot ROC and Precision-Recall curves"""
    # ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y_true, test_errors)
    roc_auc = auc(fpr, tpr)

    # PR curve
    precision, recall, pr_thresholds = precision_recall_curve(y_true, test_errors)
    pr_auc = auc(recall, precision)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ROC curve
    ax = axes[0]
    ax.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # PR curve
    ax = axes[1]
    ax.plot(recall, precision, linewidth=2, label=f'PR (AUC = {pr_auc:.4f})')
    ax.axhline(y_true.mean(), color='k', linestyle='--', linewidth=1, label=f'Random ({y_true.mean():.4f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    else:
        plt.show()

    plt.close()

def plot_detection_timeline(df_original, y_true, y_pred, test_errors, window_size, stride, save_path=None):
    """Plot time series with detected and actual anomalies"""
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    # Expand window-level predictions back to original time series
    n_orig = len(df_original)
    pred_timeline = np.zeros(n_orig)
    error_timeline = np.full(n_orig, np.nan)

    for i in range(len(y_pred)):
        start_idx = i * stride
        end_idx = min(start_idx + window_size, n_orig)
        if y_pred[i] == 1:
            pred_timeline[start_idx:end_idx] = 1
        error_timeline[start_idx:end_idx] = np.maximum(
            error_timeline[start_idx:end_idx],
            test_errors[i]
        )

    time_axis = np.arange(len(df_original))

    # Plot 1: Magnitude with ground truth
    ax = axes[0]
    ax.plot(time_axis, df_original['magnitude'], linewidth=0.5, alpha=0.7, label='Magnitude')
    anomaly_mask = df_original['anomaly'] == 1
    ax.scatter(time_axis[anomaly_mask], df_original['magnitude'][anomaly_mask],
               c='red', s=1, alpha=0.3, label='Ground Truth Anomaly')
    ax.set_ylabel('Magnitude')
    ax.set_title('Football Table Sensor Data (Top Sensor) - Ground Truth Anomalies')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Magnitude with detections
    ax = axes[1]
    ax.plot(time_axis, df_original['magnitude'], linewidth=0.5, alpha=0.7, label='Magnitude')
    detected_mask = pred_timeline == 1
    ax.scatter(time_axis[detected_mask], df_original['magnitude'][detected_mask],
               c='orange', s=1, alpha=0.3, label='Detected Anomaly')
    ax.set_ylabel('Magnitude')
    ax.set_title('Football Table Sensor Data (Top Sensor) - Detected Anomalies')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Reconstruction error timeline
    ax = axes[2]
    ax.plot(time_axis, error_timeline, linewidth=0.5, alpha=0.7, label='Reconstruction Error', color='purple')
    ax.axhline(test_errors.mean(), color='green', linestyle='--', linewidth=1, alpha=0.5, label='Mean Error')
    ax.scatter(time_axis[anomaly_mask], error_timeline[anomaly_mask],
               c='red', s=1, alpha=0.3, label='Ground Truth Anomaly')
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Reconstruction Error')
    ax.set_title('Reconstruction Error Timeline')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    else:
        plt.show()

    plt.close()

def plot_performance_summary(metrics_path, save_path=None):
    """Plot performance metrics summary"""
    import json

    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Performance metrics
    ax = axes[0]
    metric_names = ['Precision', 'Recall', 'F1 Score']
    metric_values = [metrics['precision'], metrics['recall'], metrics['f1_score']]
    colors = ['#3498db', '#e74c3c', '#2ecc71']

    bars = ax.bar(metric_names, metric_values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Metrics')
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{value:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # Plot 2: Dataset summary
    ax = axes[1]
    ax.axis('off')

    summary_text = f"""
    Dataset Summary:

    Training Samples: {metrics['train_samples']:,}
    Validation Samples: {metrics['val_samples']:,}
    Test Samples: {metrics['test_samples']:,}
    Test Anomalies: {metrics['test_anomalies']:,} ({metrics['test_anomalies']/metrics['test_samples']*100:.2f}%)

    Training Time: {metrics['train_time_sec']:.1f}s ({metrics['train_time_sec']/60:.2f} min)
    Final Train Loss: {metrics['final_train_loss']:.6f}
    Final Val Loss: {metrics['final_val_loss']:.6f}

    Threshold: {metrics['threshold']:.6f}

    Performance:
      Precision: {metrics['precision']:.4f}
      Recall: {metrics['recall']:.4f}
      F1 Score: {metrics['f1_score']:.4f}
    """

    ax.text(0.1, 0.9, summary_text, fontsize=11, verticalalignment='top',
            family='monospace', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    else:
        plt.show()

    plt.close()

def generate_football_visualizations(history, ae, X_train, X_val, X_test, y_test, y_pred,
                                     test_errors, threshold, df_original, window_size, stride,
                                     output_dir="outputs_football"):
    """Generate all football-specific visualizations"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n[Generating Visualizations]")

    # 1. Training history
    plot_training_history(history.history, save_path=output_path / "01_training_history.png")

    # 2. Error distributions with labels
    from detector import reconstruction_errors
    train_errors = reconstruction_errors(ae, X_train, agg_time="mean", batch_size=256)
    val_errors = reconstruction_errors(ae, X_val, agg_time="mean", batch_size=256)

    plot_error_distributions_with_labels(
        train_errors, val_errors, test_errors, y_test, threshold,
        save_path=output_path / "02_error_distributions.png"
    )

    # 3. Confusion matrix
    plot_confusion_heatmap(y_test, y_pred, save_path=output_path / "03_confusion_matrix.png")

    # 4. ROC and PR curves
    plot_roc_and_pr_curves(y_test, test_errors, save_path=output_path / "04_roc_pr_curves.png")

    # 5. Detection timeline
    plot_detection_timeline(
        df_original, y_test, y_pred, test_errors, window_size, stride,
        save_path=output_path / "05_detection_timeline.png"
    )

    # 6. Performance summary
    metrics_path = Path("artifacts_football") / "metrics_football.json"
    if metrics_path.exists():
        plot_performance_summary(metrics_path, save_path=output_path / "06_performance_summary.png")

    print(f"\n[OK] All visualizations saved to {output_path}")
