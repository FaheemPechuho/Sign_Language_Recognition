#!/usr/bin/env python3
"""
System Test Script for Sign Language Digit Recognition
Tests all components and verifies system integrity
"""

import sys
import os
from pathlib import Path
import importlib.util
import warnings
warnings.filterwarnings('ignore')

class SystemTester:
    """
    Comprehensive system testing class
    """
    
    def __init__(self):
        self.test_results = {}
        self.required_files = [
            'requirements.txt',
            'data_loader.py',
            'cnn_models.py',
            'evaluation_metrics.py',
            'hyperparameter_analysis.py',
            'visualization.py',
            'main_analysis.py',
            'report_generator.py',
            'run_analysis.py',
            'demo.py',
            'README.md'
        ]
        
        self.required_modules = [
            ('tensorflow', '2.10.0'),
            ('numpy', '1.20.0'),
            ('pandas', '1.3.0'),
            ('matplotlib', '3.5.0'),
            ('seaborn', '0.11.0'),
            ('scikit-learn', '1.0.0'),
            ('opencv-python', '4.5.0'),
            ('Pillow', '8.0.0')
        ]
    
    def test_file_structure(self):
        """
        Test if all required files exist
        """
        print("📁 Testing file structure...")
        missing_files = []
        
        for file_name in self.required_files:
            if not Path(file_name).exists():
                missing_files.append(file_name)
        
        if missing_files:
            self.test_results['file_structure'] = {
                'status': 'FAIL',
                'missing_files': missing_files
            }
            print(f"   ❌ Missing files: {', '.join(missing_files)}")
            return False
        else:
            self.test_results['file_structure'] = {'status': 'PASS'}
            print(f"   ✅ All {len(self.required_files)} required files found")
            return True
    
    def test_dependencies(self):
        """
        Test if all required dependencies are installed
        """
        print("📦 Testing dependencies...")
        missing_modules = []
        version_issues = []
        
        for module_name, min_version in self.required_modules:
            try:
                if module_name == 'opencv-python':
                    import cv2
                    installed_version = cv2.__version__
                elif module_name == 'Pillow':
                    from PIL import Image
                    installed_version = Image.__version__ if hasattr(Image, '__version__') else "unknown"
                else:
                    module = importlib.import_module(module_name.replace('-', '_'))
                    installed_version = module.__version__
                
                print(f"   ✅ {module_name}: {installed_version}")
                
            except ImportError:
                missing_modules.append(module_name)
                print(f"   ❌ {module_name}: NOT INSTALLED")
            except Exception as e:
                print(f"   ⚠️ {module_name}: {e}")
        
        success = len(missing_modules) == 0
        self.test_results['dependencies'] = {
            'status': 'PASS' if success else 'FAIL',
            'missing_modules': missing_modules
        }
        
        if missing_modules:
            print(f"   ❌ Missing modules: {', '.join(missing_modules)}")
            print("   💡 Install with: pip install -r requirements.txt")
        
        return success
    
    def test_module_imports(self):
        """
        Test if all custom modules can be imported
        """
        print("🔧 Testing module imports...")
        modules_to_test = [
            'data_loader',
            'cnn_models',
            'evaluation_metrics',
            'hyperparameter_analysis',
            'visualization'
        ]
        
        failed_imports = []
        
        for module_name in modules_to_test:
            try:
                spec = importlib.util.spec_from_file_location(module_name, f"{module_name}.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                print(f"   ✅ {module_name}")
            except Exception as e:
                failed_imports.append((module_name, str(e)))
                print(f"   ❌ {module_name}: {e}")
        
        success = len(failed_imports) == 0
        self.test_results['module_imports'] = {
            'status': 'PASS' if success else 'FAIL',
            'failed_imports': failed_imports
        }
        
        return success
    
    def test_basic_functionality(self):
        """
        Test basic functionality of each component
        """
        print("⚙️ Testing basic functionality...")
        
        try:
            # Test data loader
            from data_loader import SignLanguageDataLoader
            loader = SignLanguageDataLoader(data_dir='test_data')
            X, y = loader.create_sample_dataset(num_samples_per_class=10)
            assert X.shape[0] == 100, "Sample data generation failed"
            print("   ✅ Data loader")
            
            # Test model builder
            from cnn_models import CNNModelBuilder
            builder = CNNModelBuilder()
            model = builder.get_model('basic')
            assert model is not None, "Model building failed"
            print("   ✅ CNN model builder")
            
            # Test evaluator
            from evaluation_metrics import ModelEvaluator
            evaluator = ModelEvaluator()
            dummy_results = {
                'accuracy': 0.95,
                'precision_per_class': [0.9] * 10,
                'recall_per_class': [0.9] * 10,
                'f1_per_class': [0.9] * 10,
                'support_per_class': [10] * 10,
                'confusion_matrix': [[10] * 10] * 10,
                'precision_macro': 0.9,
                'recall_macro': 0.9,
                'f1_macro': 0.9,
                'precision_weighted': 0.95,
                'recall_weighted': 0.95,
                'f1_weighted': 0.95,
                'roc_auc_macro': 0.98,
                'y_true': list(range(100)),
                'y_pred': list(range(100)),
                'y_pred_proba': [[0.1] * 10] * 100
            }
            report = evaluator.generate_evaluation_report(dummy_results, "test_model")
            assert report is not None, "Evaluation failed"
            print("   ✅ Model evaluator")
            
            # Test visualizer
            from visualization import SignLanguageVisualizer
            visualizer = SignLanguageVisualizer()
            print("   ✅ Visualization tools")
            
            self.test_results['basic_functionality'] = {'status': 'PASS'}
            return True
            
        except Exception as e:
            self.test_results['basic_functionality'] = {
                'status': 'FAIL',
                'error': str(e)
            }
            print(f"   ❌ Basic functionality test failed: {e}")
            return False
    
    def test_gpu_availability(self):
        """
        Test GPU availability and configuration
        """
        print("🎯 Testing GPU availability...")
        
        try:
            import tensorflow as tf
            
            # Check physical devices
            gpus = tf.config.experimental.list_physical_devices('GPU')
            
            if gpus:
                print(f"   ✅ Found {len(gpus)} GPU(s):")
                for i, gpu in enumerate(gpus):
                    print(f"      GPU {i}: {gpu.name}")
                
                # Test memory growth configuration
                try:
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    print("   ✅ GPU memory growth enabled")
                except RuntimeError as e:
                    print(f"   ⚠️ GPU memory configuration issue: {e}")
                
                self.test_results['gpu'] = {
                    'status': 'PASS',
                    'gpu_count': len(gpus),
                    'gpu_names': [gpu.name for gpu in gpus]
                }
            else:
                print("   💻 No GPUs found - will run on CPU")
                self.test_results['gpu'] = {
                    'status': 'CPU_ONLY',
                    'gpu_count': 0
                }
            
            return True
            
        except Exception as e:
            print(f"   ❌ GPU test failed: {e}")
            self.test_results['gpu'] = {
                'status': 'ERROR',
                'error': str(e)
            }
            return False
    
    def test_sample_workflow(self):
        """
        Test a complete sample workflow
        """
        print("🚀 Testing sample workflow...")
        
        try:
            # Import required modules
            from data_loader import SignLanguageDataLoader
            from cnn_models import CNNModelBuilder
            from evaluation_metrics import ModelEvaluator
            
            # Create sample data
            loader = SignLanguageDataLoader(data_dir='test_workflow')
            X, y = loader.create_sample_dataset(num_samples_per_class=50)
            loader.preprocess_data(X, y, validation_split=0.2, test_split=0.2)
            
            print("   ✅ Data preparation")
            
            # Build and compile model
            builder = CNNModelBuilder()
            model = builder.get_model('basic', dropout_rate=0.3)
            model = builder.compile_model(model, learning_rate=0.01)
            
            print("   ✅ Model building")
            
            # Quick training (1 epoch)
            history = model.fit(
                loader.X_train[:100],  # Reduced data for speed
                loader.y_train[:100],
                batch_size=32,
                epochs=1,
                validation_data=(loader.X_val[:50], loader.y_val[:50]),
                verbose=0
            )
            
            print("   ✅ Model training")
            
            # Evaluation
            evaluator = ModelEvaluator()
            results = evaluator.evaluate_model(
                model, loader.X_test[:50], loader.y_test[:50]
            )
            
            print("   ✅ Model evaluation")
            print(f"      Sample accuracy: {results['accuracy']:.4f}")
            
            # Cleanup
            import shutil
            if Path('test_workflow').exists():
                shutil.rmtree('test_workflow')
            
            self.test_results['sample_workflow'] = {
                'status': 'PASS',
                'sample_accuracy': results['accuracy']
            }
            
            return True
            
        except Exception as e:
            print(f"   ❌ Sample workflow failed: {e}")
            self.test_results['sample_workflow'] = {
                'status': 'FAIL',
                'error': str(e)
            }
            return False
    
    def generate_test_report(self):
        """
        Generate comprehensive test report
        """
        print("\n" + "="*60)
        print("SYSTEM TEST REPORT")
        print("="*60)
        
        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results.values() 
                          if result['status'] == 'PASS')
        
        print(f"Overall Status: {passed_tests}/{total_tests} tests passed")
        
        for test_name, result in self.test_results.items():
            status_icon = "✅" if result['status'] == 'PASS' else "❌" if result['status'] == 'FAIL' else "⚠️"
            print(f"{status_icon} {test_name.replace('_', ' ').title()}: {result['status']}")
            
            if result['status'] == 'FAIL' and 'error' in result:
                print(f"   Error: {result['error']}")
            elif result['status'] == 'FAIL' and 'missing_files' in result:
                print(f"   Missing files: {', '.join(result['missing_files'])}")
            elif result['status'] == 'FAIL' and 'missing_modules' in result:
                print(f"   Missing modules: {', '.join(result['missing_modules'])}")
        
        print("\n" + "="*60)
        
        if passed_tests == total_tests:
            print("🎉 ALL TESTS PASSED - System is ready for use!")
            print("\nNext steps:")
            print("1. Run demo: python demo.py")
            print("2. Run quick analysis: python run_analysis.py")
            print("3. Run complete analysis: python main_analysis.py")
        elif passed_tests >= total_tests * 0.8:
            print("✅ MOST TESTS PASSED - System should work with minor issues")
            print("Check the failed tests above for specific issues")
        else:
            print("❌ MULTIPLE TEST FAILURES - System needs attention")
            print("Please resolve the issues above before proceeding")
        
        return passed_tests / total_tests
    
    def run_all_tests(self):
        """
        Run all system tests
        """
        print("🔍 SIGN LANGUAGE RECOGNITION - SYSTEM TEST")
        print("="*60)
        print("Testing system integrity and functionality...")
        
        tests = [
            self.test_file_structure,
            self.test_dependencies,
            self.test_module_imports,
            self.test_basic_functionality,
            self.test_gpu_availability,
            self.test_sample_workflow
        ]
        
        for test_func in tests:
            try:
                test_func()
            except Exception as e:
                print(f"   ❌ Test {test_func.__name__} crashed: {e}")
                self.test_results[test_func.__name__] = {
                    'status': 'CRASH',
                    'error': str(e)
                }
            print()  # Add spacing between tests
        
        # Generate final report
        success_rate = self.generate_test_report()
        
        return success_rate

def main():
    """
    Main test function
    """
    tester = SystemTester()
    success_rate = tester.run_all_tests()
    
    # Exit code based on success rate
    if success_rate >= 0.8:
        sys.exit(0)  # Success
    else:
        sys.exit(1)  # Failure

if __name__ == "__main__":
    main()
