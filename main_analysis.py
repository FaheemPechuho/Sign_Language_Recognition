"""
Main Analysis Script for Sign Language Digit Recognition
This script runs comprehensive analysis including:
- Data loading and preprocessing
- Hyperparameter analysis
- Model training and evaluation
- Visualization and reporting
"""
import os
import sys
import warnings
import argparse
from pathlib import Path
import json
import time
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.utils import plot_model

# Import our custom modules
from data_loader import SignLanguageDataLoader
from cnn_models import CNNModelBuilder, HyperparameterConfig
from evaluation_metrics import ModelEvaluator
from hyperparameter_analysis import HyperparameterAnalyzer
from visualization import SignLanguageVisualizer

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class SignLanguageAnalysis:
    """
    Main analysis class for comprehensive sign language recognition study
    """
    
    def __init__(self, data_dir='data', results_dir='results', use_sample_data=False):
        """
        Initialize the analysis system
        
        Args:
            data_dir: Directory for dataset
            results_dir: Directory for saving results
            use_sample_data: Whether to use synthetic sample data for testing
        """
        self.data_dir = Path(data_dir)
        self.results_dir = Path(results_dir)
        self.use_sample_data = use_sample_data
        
        # Create directories
        self.data_dir.mkdir(exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
        (self.results_dir / 'models').mkdir(exist_ok=True)
        (self.results_dir / 'plots').mkdir(exist_ok=True)
        
        # Initialize components
        self.data_loader = None
        self.model_builder = None
        self.evaluator = None
        self.analyzer = None
        self.visualizer = None
        
        # Results storage
        self.experiment_results = []
        self.best_model = None
        self.analysis_report = {}
        
        print(f"Sign Language Analysis initialized")
        print(f"Data directory: {self.data_dir}")
        print(f"Results directory: {self.results_dir}")
    
    def setup_components(self):
        """
        Initialize all analysis components
        """
        print("Setting up analysis components...")
        
        # Data loader
        self.data_loader = SignLanguageDataLoader(
            data_dir=str(self.data_dir),
            image_size=(64, 64)
        )
        
        # Model builder
        self.model_builder = CNNModelBuilder()
        
        # Evaluator
        self.evaluator = ModelEvaluator()
        
        # Analyzer
        self.analyzer = HyperparameterAnalyzer(
            data_loader=self.data_loader,
            results_dir=str(self.results_dir)
        )
        
        # Visualizer
        self.visualizer = SignLanguageVisualizer(
            save_dir=str(self.results_dir / 'plots')
        )
        
        print("Components setup completed!")
    
    def load_and_preprocess_data(self):
        """
        Load and preprocess the dataset
        """
        print("\n" + "="*60)
        print("DATA LOADING AND PREPROCESSING")
        print("="*60)
        
        # Load data
        success = self.data_loader.load_or_create_data(use_sample=self.use_sample_data)
        
        if not success:
            raise Exception("Failed to load data")
        
        # Create dataset overview visualization
        print("Creating dataset visualizations...")
        self.visualizer.plot_dataset_overview(
            self.data_loader,
            save_path=str(self.results_dir / 'plots' / 'dataset_overview.png')
        )
        
        # Show sample variations for first few classes
        for digit in range(min(3, 10)):
            self.visualizer.plot_image_variations(
                self.data_loader,
                digit_class=digit,
                num_samples=16,
                save_path=str(self.results_dir / 'plots' / f'digit_{digit}_variations.png')
            )
        
        # Pixel intensity analysis
        self.visualizer.plot_pixel_intensity_analysis(
            self.data_loader,
            save_path=str(self.results_dir / 'plots' / 'pixel_intensity_analysis.png')
        )
        
        print("Data loading and visualization completed!")
        
        # Store dataset statistics
        self.analysis_report['dataset'] = {
            'train_samples': len(self.data_loader.X_train),
            'validation_samples': len(self.data_loader.X_val),
            'test_samples': len(self.data_loader.X_test),
            'image_shape': self.data_loader.X_train.shape[1:],
            'num_classes': 10,
            'class_distribution': self.data_loader.get_class_distribution().to_dict()
        }
    
    def run_baseline_experiment(self):
        """
        Run a baseline experiment with default parameters
        """
        print("\n" + "="*60)
        print("BASELINE EXPERIMENT")
        print("="*60)
        
        baseline_config = {
            'architecture': 'basic',
            'batch_size': 32,
            'learning_rate': 0.001,
            'dropout_rate': 0.5,
            'l2_reg': 1e-4,
            'optimizer': 'adam',
            'epochs': 30,
            'patience': 10
        }
        
        print("Running baseline experiment with default parameters:")
        for key, value in baseline_config.items():
            print(f"  {key}: {value}")
        
        # Run experiment
        baseline_result = self.analyzer.run_single_experiment(
            baseline_config, 
            "baseline_model"
        )
        
        if 'error' not in baseline_result:
            self.experiment_results.append(baseline_result)
            
            # Detailed evaluation
            print("\nPerforming detailed baseline evaluation...")
            
            # Load the best model
            model_path = str(self.results_dir / "baseline_model_best_model.h5")
            if os.path.exists(model_path):
                baseline_model = tf.keras.models.load_model(model_path)
                
                # Generate detailed visualizations
                self.evaluator.plot_confusion_matrix(
                    baseline_result['results'],
                    save_path=str(self.results_dir / 'plots' / 'baseline_confusion_matrix.png')
                )
                
                self.evaluator.plot_classification_report(
                    baseline_result['results'],
                    save_path=str(self.results_dir / 'plots' / 'baseline_classification_report.png')
                )
                
                self.evaluator.plot_roc_curves(
                    baseline_result['results'],
                    save_path=str(self.results_dir / 'plots' / 'baseline_roc_curves.png')
                )
                
                self.evaluator.plot_training_history(
                    type('History', (), {'history': baseline_result['history']})(),
                    save_path=str(self.results_dir / 'plots' / 'baseline_training_history.png')
                )
                
                # Sample predictions
                self.evaluator.plot_prediction_samples(
                    baseline_model,
                    self.data_loader.X_test,
                    self.data_loader.y_test,
                    num_samples=20,
                    save_path=str(self.results_dir / 'plots' / 'baseline_predictions.png')
                )
                
                # Feature map visualization
                sample_image = self.data_loader.X_test[0]
                self.visualizer.visualize_feature_maps(
                    baseline_model,
                    sample_image,
                    save_path=str(self.results_dir / 'plots' / 'baseline_feature_maps.png')
                )
            
            print("Baseline experiment completed successfully!")
        else:
            print(f"Baseline experiment failed: {baseline_result['error']}")
    
    def run_hyperparameter_analysis(self, quick_mode=False):
        """
        Run comprehensive hyperparameter analysis
        
        Args:
            quick_mode: If True, run reduced set of experiments for faster execution
        """
        print("\n" + "="*60)
        print("HYPERPARAMETER ANALYSIS")
        print("="*60)
        
        if quick_mode:
            print("Running in quick mode (reduced experiment set)")
            
            # Quick analysis - fewer experiments per category
            quick_configs = [
                {'batch_size': 32, 'learning_rate': 0.001, 'dropout_rate': 0.5, 
                 'l2_reg': 1e-4, 'architecture': 'basic', 'optimizer': 'adam',
                 'epochs': 20, 'patience': 8, 'name': 'quick_baseline'},
                
                {'batch_size': 64, 'learning_rate': 0.001, 'dropout_rate': 0.5, 
                 'l2_reg': 1e-4, 'architecture': 'basic', 'optimizer': 'adam',
                 'epochs': 20, 'patience': 8, 'name': 'quick_batch_64'},
                
                {'batch_size': 32, 'learning_rate': 0.01, 'dropout_rate': 0.5, 
                 'l2_reg': 1e-4, 'architecture': 'basic', 'optimizer': 'adam',
                 'epochs': 20, 'patience': 8, 'name': 'quick_lr_001'},
                
                {'batch_size': 32, 'learning_rate': 0.001, 'dropout_rate': 0.3, 
                 'l2_reg': 1e-4, 'architecture': 'basic', 'optimizer': 'adam',
                 'epochs': 20, 'patience': 8, 'name': 'quick_dropout_03'},
                
                {'batch_size': 32, 'learning_rate': 0.001, 'dropout_rate': 0.5, 
                 'l2_reg': 1e-4, 'architecture': 'advanced', 'optimizer': 'adam',
                 'epochs': 20, 'patience': 8, 'name': 'quick_advanced'},
            ]
            
            for config in quick_configs:
                result = self.analyzer.run_single_experiment(config, config['name'])
                if 'error' not in result:
                    self.experiment_results.append(result)
        else:
            # Full hyperparameter analysis
            print("Running comprehensive hyperparameter analysis...")
            self.analyzer.run_comprehensive_analysis()
            self.experiment_results.extend(self.analyzer.experiment_results)
        
        print(f"Hyperparameter analysis completed with {len(self.experiment_results)} experiments")
    
    def analyze_results(self):
        """
        Analyze and visualize all experimental results
        """
        print("\n" + "="*60)
        print("RESULTS ANALYSIS")
        print("="*60)
        
        if not self.experiment_results:
            print("No experiment results to analyze")
            return
        
        # Filter successful experiments
        successful_experiments = [exp for exp in self.experiment_results if 'error' not in exp]
        
        print(f"Analyzing {len(successful_experiments)} successful experiments...")
        
        # Find best models
        best_accuracy = max(successful_experiments, key=lambda x: x['results']['accuracy'])
        best_f1 = max(successful_experiments, key=lambda x: x['results']['f1_macro'])
        best_efficiency = max(successful_experiments, 
                            key=lambda x: x['results']['accuracy'] / (x['training_time'] / 60))
        
        self.analysis_report['best_models'] = {
            'accuracy': {
                'name': best_accuracy['experiment_name'],
                'accuracy': best_accuracy['results']['accuracy'],
                'config': best_accuracy['config']
            },
            'f1_score': {
                'name': best_f1['experiment_name'],
                'f1_score': best_f1['results']['f1_macro'],
                'config': best_f1['config']
            },
            'efficiency': {
                'name': best_efficiency['experiment_name'],
                'efficiency': best_efficiency['results']['accuracy'] / (best_efficiency['training_time'] / 60),
                'config': best_efficiency['config']
            }
        }
        
        print(f"Best accuracy: {best_accuracy['experiment_name']} ({best_accuracy['results']['accuracy']:.4f})")
        print(f"Best F1-score: {best_f1['experiment_name']} ({best_f1['results']['f1_macro']:.4f})")
        print(f"Most efficient: {best_efficiency['experiment_name']} "
              f"({best_efficiency['results']['accuracy'] / (best_efficiency['training_time'] / 60):.4f} acc/min)")
        
        # Generate comparison visualizations
        print("Creating comparison visualizations...")
        
        # Model comparison
        self.visualizer.plot_model_comparison(
            self.experiment_results,
            save_path=str(self.results_dir / 'plots' / 'model_comparison.png')
        )
        
        # Learning curves comparison
        self.visualizer.plot_learning_curves_comparison(
            self.experiment_results,
            save_path=str(self.results_dir / 'plots' / 'learning_curves_comparison.png')
        )
        
        # Confusion matrix comparison
        self.visualizer.plot_confusion_matrix_comparison(
            self.experiment_results,
            save_path=str(self.results_dir / 'plots' / 'confusion_matrices_comparison.png')
        )
        
        # Hyperparameter-specific analyses
        hyperparams = ['batch_size', 'learning_rate', 'dropout_rate', 'architecture']
        
        for param in hyperparams:
            self.analyzer.plot_hyperparameter_comparison(
                param,
                save_path=str(self.results_dir / 'plots' / f'{param}_comparison.png')
            )
        
        # Overall experiment summary
        self.analyzer.plot_all_experiments_summary(
            save_path=str(self.results_dir / 'plots' / 'all_experiments_summary.png')
        )
        
        # Interactive dashboard
        try:
            self.visualizer.create_interactive_dashboard(
                self.experiment_results,
                save_path=str(self.results_dir / 'plots' / 'interactive_dashboard.html')
            )
        except Exception as e:
            print(f"Could not create interactive dashboard: {e}")
        
        # Calculate statistics
        accuracies = [exp['results']['accuracy'] for exp in successful_experiments]
        f1_scores = [exp['results']['f1_macro'] for exp in successful_experiments]
        training_times = [exp['training_time'] / 60 for exp in successful_experiments]
        
        self.analysis_report['statistics'] = {
            'accuracy': {
                'mean': np.mean(accuracies),
                'std': np.std(accuracies),
                'min': np.min(accuracies),
                'max': np.max(accuracies)
            },
            'f1_score': {
                'mean': np.mean(f1_scores),
                'std': np.std(f1_scores),
                'min': np.min(f1_scores),
                'max': np.max(f1_scores)
            },
            'training_time': {
                'mean': np.mean(training_times),
                'std': np.std(training_times),
                'min': np.min(training_times),
                'max': np.max(training_times)
            }
        }
        
        print("Results analysis completed!")
    
    def generate_final_report(self):
        """
        Generate comprehensive final report
        """
        print("\n" + "="*60)
        print("FINAL REPORT GENERATION")
        print("="*60)
        
        # Save analysis report
        report_file = self.results_dir / f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_file, 'w') as f:
            json.dump(self.analysis_report, f, indent=2, default=str)
        
        # Generate summary statistics
        summary_file = self.results_dir / f"summary_statistics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        with open(summary_file, 'w') as f:
            f.write("SIGN LANGUAGE DIGIT RECOGNITION - ANALYSIS SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            
            # Dataset summary
            if 'dataset' in self.analysis_report:
                f.write("DATASET SUMMARY:\n")
                f.write("-" * 20 + "\n")
                dataset_info = self.analysis_report['dataset']
                f.write(f"Training samples: {dataset_info['train_samples']}\n")
                f.write(f"Validation samples: {dataset_info['validation_samples']}\n")
                f.write(f"Test samples: {dataset_info['test_samples']}\n")
                f.write(f"Image shape: {dataset_info['image_shape']}\n")
                f.write(f"Number of classes: {dataset_info['num_classes']}\n\n")
            
            # Experiment summary
            f.write("EXPERIMENT SUMMARY:\n")
            f.write("-" * 20 + "\n")
            successful_experiments = [exp for exp in self.experiment_results if 'error' not in exp]
            f.write(f"Total experiments: {len(self.experiment_results)}\n")
            f.write(f"Successful experiments: {len(successful_experiments)}\n")
            
            if 'statistics' in self.analysis_report:
                stats = self.analysis_report['statistics']
                f.write(f"\nACCURACY STATISTICS:\n")
                f.write(f"Mean: {stats['accuracy']['mean']:.4f} ± {stats['accuracy']['std']:.4f}\n")
                f.write(f"Range: {stats['accuracy']['min']:.4f} - {stats['accuracy']['max']:.4f}\n")
                
                f.write(f"\nF1-SCORE STATISTICS:\n")
                f.write(f"Mean: {stats['f1_score']['mean']:.4f} ± {stats['f1_score']['std']:.4f}\n")
                f.write(f"Range: {stats['f1_score']['min']:.4f} - {stats['f1_score']['max']:.4f}\n")
                
                f.write(f"\nTRAINING TIME STATISTICS:\n")
                f.write(f"Mean: {stats['training_time']['mean']:.2f} ± {stats['training_time']['std']:.2f} minutes\n")
                f.write(f"Range: {stats['training_time']['min']:.2f} - {stats['training_time']['max']:.2f} minutes\n")
            
            # Best models
            if 'best_models' in self.analysis_report:
                f.write(f"\nBEST MODELS:\n")
                f.write("-" * 15 + "\n")
                best_models = self.analysis_report['best_models']
                
                f.write(f"Best Accuracy: {best_models['accuracy']['name']} ")
                f.write(f"({best_models['accuracy']['accuracy']:.4f})\n")
                
                f.write(f"Best F1-Score: {best_models['f1_score']['name']} ")
                f.write(f"({best_models['f1_score']['f1_score']:.4f})\n")
                
                f.write(f"Most Efficient: {best_models['efficiency']['name']} ")
                f.write(f"({best_models['efficiency']['efficiency']:.4f} acc/min)\n")
        
        # Create experiment results CSV
        if self.experiment_results:
            results_data = []
            for exp in self.experiment_results:
                if 'error' not in exp:
                    row = {
                        'experiment_name': exp['experiment_name'],
                        'architecture': exp['config']['architecture'],
                        'batch_size': exp['config']['batch_size'],
                        'learning_rate': exp['config']['learning_rate'],
                        'dropout_rate': exp['config']['dropout_rate'],
                        'l2_reg': exp['config']['l2_reg'],
                        'optimizer': exp['config']['optimizer'],
                        'epochs': exp['config']['epochs'],
                        'patience': exp['config']['patience'],
                        'test_accuracy': exp['results']['accuracy'],
                        'f1_macro': exp['results']['f1_macro'],
                        'precision_macro': exp['results']['precision_macro'],
                        'recall_macro': exp['results']['recall_macro'],
                        'roc_auc': exp['results'].get('roc_auc_macro', 'N/A'),
                        'training_time_min': exp['training_time'] / 60,
                        'total_epochs_trained': exp['total_epochs'],
                        'best_val_accuracy': exp['best_val_accuracy'],
                        'final_train_accuracy': exp['final_train_accuracy'],
                        'final_val_accuracy': exp['final_val_accuracy']
                    }
                    results_data.append(row)
            
            results_df = pd.DataFrame(results_data)
            csv_file = self.results_dir / f"detailed_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            results_df.to_csv(csv_file, index=False)
            
            print(f"Detailed results saved to: {csv_file}")
        
        print(f"Analysis report saved to: {report_file}")
        print(f"Summary statistics saved to: {summary_file}")
        print("Final report generation completed!")
    
    def run_complete_analysis(self, quick_mode=False):
        """
        Run the complete analysis pipeline
        
        Args:
            quick_mode: If True, run faster analysis with fewer experiments
        """
        start_time = time.time()
        
        print("🚀 STARTING COMPLETE SIGN LANGUAGE RECOGNITION ANALYSIS")
        print("=" * 80)
        
        try:
            # Setup
            self.setup_components()
            
            # Data loading and preprocessing
            self.load_and_preprocess_data()
            
            # Baseline experiment
            self.run_baseline_experiment()
            
            # Hyperparameter analysis
            self.run_hyperparameter_analysis(quick_mode=quick_mode)
            
            # Results analysis
            self.analyze_results()
            
            # Final report
            self.generate_final_report()
            
            total_time = (time.time() - start_time) / 60
            
            print("\n" + "="*80)
            print("🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
            print("="*80)
            print(f"Total analysis time: {total_time:.2f} minutes")
            print(f"Results saved in: {self.results_dir}")
            print(f"Total experiments conducted: {len(self.experiment_results)}")
            
            successful_experiments = [exp for exp in self.experiment_results if 'error' not in exp]
            if successful_experiments:
                best_acc = max(exp['results']['accuracy'] for exp in successful_experiments)
                print(f"Best accuracy achieved: {best_acc:.4f}")
            
            print("\nGenerated files:")
            print("- Dataset visualizations and analysis plots")
            print("- Model comparison and hyperparameter analysis")
            print("- Detailed experiment results (CSV)")
            print("- Comprehensive analysis report (JSON)")
            print("- Summary statistics (TXT)")
            print("- Interactive dashboard (HTML)")
            
        except Exception as e:
            print(f"❌ Analysis failed with error: {str(e)}")
            import traceback
            traceback.print_exc()
            raise e

def main():
    """
    Main function with command line argument parsing
    """
    parser = argparse.ArgumentParser(description='Sign Language Digit Recognition Analysis')
    parser.add_argument('--data_dir', type=str, default='data', 
                       help='Directory for dataset storage')
    parser.add_argument('--results_dir', type=str, default='results', 
                       help='Directory for results storage')
    parser.add_argument('--use_sample_data', action='store_true', 
                       help='Use synthetic sample data for testing')
    parser.add_argument('--quick_mode', action='store_true', 
                       help='Run quick analysis with fewer experiments')
    
    args = parser.parse_args()
    
    # Set up GPU configuration
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"🎯 Found {len(gpus)} GPU(s) - Memory growth enabled")
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
    else:
        print("🖥️ No GPUs found - Running on CPU")
    
    # Initialize and run analysis
    analysis = SignLanguageAnalysis(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        use_sample_data=args.use_sample_data
    )
    
    # Run complete analysis
    analysis.run_complete_analysis(quick_mode=args.quick_mode)

if __name__ == "__main__":
    main()
