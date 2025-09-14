"""
Evaluation metrics and analysis tools for Sign Language Digit Recognition
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_recall_fscore_support, roc_curve, auc,
    roc_auc_score, precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from tensorflow.keras.models import Model
import itertools
from pathlib import Path
import json

class ModelEvaluator:
    """
    Comprehensive evaluation class for sign language recognition models
    """
    
    def __init__(self, class_names=None):
        """
        Initialize the evaluator
        
        Args:
            class_names: List of class names (default: digits 0-9)
        """
        self.class_names = class_names or [str(i) for i in range(10)]
        self.num_classes = len(self.class_names)
        self.results = {}
        
    def evaluate_model(self, model, X_test, y_test, batch_size=32):
        """
        Comprehensive evaluation of a trained model
        
        Args:
            model: Trained keras model
            X_test: Test features
            y_test: Test labels (one-hot encoded)
            batch_size: Batch size for prediction
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        print("Evaluating model...")
        
        # Make predictions
        y_pred_proba = model.predict(X_test, batch_size=batch_size, verbose=1)
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(y_test, axis=1)
        
        # Calculate basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Classification report
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None
        )
        
        # Macro and weighted averages
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro'
        )
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # ROC AUC (multiclass)
        try:
            roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='macro')
        except ValueError:
            roc_auc = None
            
        # Store results
        results = {
            'accuracy': accuracy,
            'precision_per_class': precision.tolist(),
            'recall_per_class': recall.tolist(),
            'f1_per_class': f1.tolist(),
            'support_per_class': support.tolist(),
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'confusion_matrix': cm.tolist(),
            'roc_auc_macro': roc_auc,
            'y_true': y_true.tolist(),
            'y_pred': y_pred.tolist(),
            'y_pred_proba': y_pred_proba.tolist()
        }
        
        print(f"Evaluation completed. Accuracy: {accuracy:.4f}")
        return results
    
    def plot_confusion_matrix(self, results, save_path=None, normalize=False):
        """
        Plot confusion matrix
        """
        cm = np.array(results['confusion_matrix'])
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            title = 'Normalized Confusion Matrix'
            fmt = '.2f'
        else:
            title = 'Confusion Matrix'
            fmt = 'd'
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title(title)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_classification_report(self, results, save_path=None):
        """
        Plot classification report as heatmap
        """
        precision = results['precision_per_class']
        recall = results['recall_per_class']
        f1 = results['f1_per_class']
        support = results['support_per_class']
        
        # Create dataframe
        metrics_df = pd.DataFrame({
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Support': support
        }, index=self.class_names)
        
        # Plot heatmap (excluding support for better visualization)
        plt.figure(figsize=(8, 10))
        sns.heatmap(metrics_df[['Precision', 'Recall', 'F1-Score']], 
                   annot=True, fmt='.3f', cmap='RdYlBu_r',
                   cbar_kws={'label': 'Score'})
        plt.title('Classification Report per Class')
        plt.xlabel('Metrics')
        plt.ylabel('Classes')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Classification report plot saved to {save_path}")
        
        plt.show()
        
        return metrics_df
    
    def plot_roc_curves(self, results, save_path=None):
        """
        Plot ROC curves for each class (one-vs-rest)
        """
        y_test_bin = label_binarize(results['y_true'], classes=list(range(self.num_classes)))
        y_pred_proba = np.array(results['y_pred_proba'])
        
        plt.figure(figsize=(12, 10))
        
        # Plot ROC curve for each class
        for i in range(self.num_classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, linewidth=2, 
                    label=f'Class {self.class_names[i]} (AUC = {roc_auc:.3f})')
        
        # Plot diagonal line
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curves')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")
        
        plt.show()
    
    def plot_precision_recall_curves(self, results, save_path=None):
        """
        Plot Precision-Recall curves for each class
        """
        y_test_bin = label_binarize(results['y_true'], classes=list(range(self.num_classes)))
        y_pred_proba = np.array(results['y_pred_proba'])
        
        plt.figure(figsize=(12, 10))
        
        # Plot PR curve for each class
        for i in range(self.num_classes):
            precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_pred_proba[:, i])
            avg_precision = average_precision_score(y_test_bin[:, i], y_pred_proba[:, i])
            
            plt.plot(recall, precision, linewidth=2,
                    label=f'Class {self.class_names[i]} (AP = {avg_precision:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Precision-Recall curves saved to {save_path}")
        
        plt.show()
    
    def plot_training_history(self, history, save_path=None):
        """
        Plot training and validation metrics over epochs
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
        if 'val_accuracy' in history.history:
            axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Training Loss', linewidth=2)
        if 'val_loss' in history.history:
            axes[0, 1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # Learning Rate (if available)
        if 'lr' in history.history:
            axes[1, 0].plot(history.history['lr'], label='Learning Rate', linewidth=2, color='orange')
            axes[1, 0].set_title('Learning Rate Schedule')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].legend()
            axes[1, 0].grid(alpha=0.3)
            axes[1, 0].set_yscale('log')
        
        # Training time per epoch (if available)
        if len(history.history['loss']) > 0:
            epochs = range(1, len(history.history['loss']) + 1)
            axes[1, 1].plot(epochs, [1] * len(epochs), label='Relative Training Time', linewidth=2, color='green')
            axes[1, 1].set_title('Training Progress')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Relative Time')
            axes[1, 1].legend()
            axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def plot_prediction_samples(self, model, X_test, y_test, num_samples=20, save_path=None):
        """
        Plot sample predictions with true and predicted labels
        """
        # Make predictions
        y_pred_proba = model.predict(X_test[:num_samples])
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(y_test[:num_samples], axis=1)
        
        # Plot samples
        cols = 5
        rows = (num_samples + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(num_samples):
            row = i // cols
            col = i % cols
            
            # Display image
            img = X_test[i].reshape(64, 64)
            axes[row, col].imshow(img, cmap='gray')
            
            # Set title with prediction info
            confidence = y_pred_proba[i].max()
            correct = y_true[i] == y_pred[i]
            color = 'green' if correct else 'red'
            
            title = f'True: {self.class_names[y_true[i]]}\nPred: {self.class_names[y_pred[i]]}\nConf: {confidence:.3f}'
            axes[row, col].set_title(title, color=color, fontsize=10)
            axes[row, col].axis('off')
        
        # Hide empty subplots
        for i in range(num_samples, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].axis('off')
        
        plt.suptitle('Sample Predictions', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Prediction samples saved to {save_path}")
        
        plt.show()
    
    def compare_models(self, model_results, metric='accuracy', save_path=None):
        """
        Compare multiple models based on specified metric
        """
        model_names = list(model_results.keys())
        scores = [model_results[name][metric] for name in model_names]
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(model_names, scores, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.title(f'Model Comparison - {metric.capitalize()}')
        plt.xlabel('Models')
        plt.ylabel(metric.capitalize())
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        plt.ylim(0, max(scores) * 1.1)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Model comparison plot saved to {save_path}")
        
        plt.tight_layout()
        plt.show()
    
    def generate_evaluation_report(self, results, model_name, save_path=None):
        """
        Generate comprehensive evaluation report
        """
        report = {
            'model_name': model_name,
            'overall_metrics': {
                'accuracy': results['accuracy'],
                'precision_macro': results['precision_macro'],
                'recall_macro': results['recall_macro'],
                'f1_macro': results['f1_macro'],
                'precision_weighted': results['precision_weighted'],
                'recall_weighted': results['recall_weighted'],
                'f1_weighted': results['f1_weighted'],
                'roc_auc_macro': results['roc_auc_macro']
            },
            'per_class_metrics': {}
        }
        
        # Per-class metrics
        for i, class_name in enumerate(self.class_names):
            report['per_class_metrics'][class_name] = {
                'precision': results['precision_per_class'][i],
                'recall': results['recall_per_class'][i],
                'f1_score': results['f1_per_class'][i],
                'support': results['support_per_class'][i]
            }
        
        # Print report
        print(f"\nEVALUATION REPORT: {model_name}")
        print("=" * 50)
        print(f"Overall Accuracy: {results['accuracy']:.4f}")
        print(f"Macro Avg Precision: {results['precision_macro']:.4f}")
        print(f"Macro Avg Recall: {results['recall_macro']:.4f}")
        print(f"Macro Avg F1-Score: {results['f1_macro']:.4f}")
        if results['roc_auc_macro']:
            print(f"ROC AUC (Macro): {results['roc_auc_macro']:.4f}")
        
        print("\nPer-Class Performance:")
        print("-" * 30)
        for i, class_name in enumerate(self.class_names):
            print(f"Class {class_name}: P={results['precision_per_class'][i]:.3f}, "
                  f"R={results['recall_per_class'][i]:.3f}, "
                  f"F1={results['f1_per_class'][i]:.3f}, "
                  f"Support={results['support_per_class'][i]}")
        
        # Save report
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"\nDetailed report saved to {save_path}")
        
        return report

# Example usage
if __name__ == "__main__":
    # This would typically be used with actual model results
    # Here's a demonstration with dummy data
    
    evaluator = ModelEvaluator()
    
    # Simulate some results
    np.random.seed(42)
    dummy_results = {
        'accuracy': 0.95,
        'precision_per_class': np.random.uniform(0.85, 0.98, 10).tolist(),
        'recall_per_class': np.random.uniform(0.85, 0.98, 10).tolist(),
        'f1_per_class': np.random.uniform(0.85, 0.98, 10).tolist(),
        'support_per_class': [100] * 10,
        'precision_macro': 0.93,
        'recall_macro': 0.93,
        'f1_macro': 0.93,
        'precision_weighted': 0.95,
        'recall_weighted': 0.95,
        'f1_weighted': 0.95,
        'confusion_matrix': np.random.randint(0, 20, (10, 10)).tolist(),
        'roc_auc_macro': 0.98,
        'y_true': np.random.randint(0, 10, 1000).tolist(),
        'y_pred': np.random.randint(0, 10, 1000).tolist(),
        'y_pred_proba': np.random.rand(1000, 10).tolist()
    }
    
    print("Testing evaluation metrics with dummy data...")
    report = evaluator.generate_evaluation_report(dummy_results, "Test Model")
    
    print("Evaluation metrics testing completed!")
