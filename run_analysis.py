#!/usr/bin/env python3
"""
Simple script to run the sign language recognition analysis
This provides an easy interface for running different types of analysis
"""

import sys
import os
from pathlib import Path

def main():
    """
    Simple interface for running analysis with different configurations
    """
    print("🎯 Sign Language Digit Recognition Analysis")
    print("=" * 50)
    
    print("\nSelect analysis type:")
    print("1. Quick Test (Sample data, fast)")
    print("2. Quick Analysis (Real data, reduced experiments)")
    print("3. Complete Analysis (Real data, full experiments)")
    print("4. Custom (specify your own parameters)")
    print("5. Help & Information")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-5): ").strip()
            
            if choice == "1":
                # Quick test with sample data
                print("\n🚀 Running Quick Test...")
                print("- Using synthetic sample data")
                print("- Reduced experiment set")
                print("- Estimated time: 5-10 minutes")
                
                os.system("python main_analysis.py --use_sample_data --quick_mode")
                break
                
            elif choice == "2":
                # Quick analysis with real data
                print("\n🚀 Running Quick Analysis...")
                print("- Using real dataset (will download if needed)")
                print("- Reduced experiment set")
                print("- Estimated time: 30-60 minutes")
                
                os.system("python main_analysis.py --quick_mode")
                break
                
            elif choice == "3":
                # Complete analysis
                print("\n🚀 Running Complete Analysis...")
                print("- Using real dataset")
                print("- Full experiment set")
                print("- Estimated time: 2-4 hours")
                
                confirm = input("This will take a long time. Continue? (y/N): ").strip().lower()
                if confirm in ['y', 'yes']:
                    os.system("python main_analysis.py")
                else:
                    print("Analysis cancelled.")
                break
                
            elif choice == "4":
                # Custom parameters
                print("\n🔧 Custom Analysis Configuration")
                
                data_dir = input("Data directory (default: data): ").strip() or "data"
                results_dir = input("Results directory (default: results): ").strip() or "results"
                
                use_sample = input("Use sample data? (y/N): ").strip().lower()
                use_sample_flag = "--use_sample_data" if use_sample in ['y', 'yes'] else ""
                
                quick_mode = input("Quick mode? (y/N): ").strip().lower()
                quick_flag = "--quick_mode" if quick_mode in ['y', 'yes'] else ""
                
                cmd = f"python main_analysis.py --data_dir {data_dir} --results_dir {results_dir} {use_sample_flag} {quick_flag}"
                
                print(f"\n🚀 Running: {cmd}")
                os.system(cmd)
                break
                
            elif choice == "5":
                # Help and information
                print("\n📚 Help & Information")
                print("-" * 30)
                print("\nAnalysis Types:")
                print("• Quick Test: Uses synthetic data, perfect for testing the system")
                print("• Quick Analysis: Real data, fewer experiments, good balance")
                print("• Complete Analysis: Full analysis, all experiments, most comprehensive")
                print("\nGenerated Files:")
                print("• results/plots/ - All visualizations and charts")
                print("• results/models/ - Trained model files")
                print("• results/*.csv - Detailed experimental results")
                print("• results/*.json - Structured analysis reports")
                print("• results/*.txt - Human-readable summaries")
                
                print("\nSystem Requirements:")
                print("• Python 3.7+")
                print("• TensorFlow 2.x")
                print("• 4GB+ RAM (8GB+ recommended)")
                print("• GPU optional but recommended")
                
                print("\nFor more details, see README.md")
                continue
                
            else:
                print("❌ Invalid choice. Please enter 1-5.")
                continue
                
        except KeyboardInterrupt:
            print("\n\n👋 Analysis cancelled by user.")
            sys.exit(0)
        except Exception as e:
            print(f"\n❌ Error: {e}")
            sys.exit(1)
    
    print("\n✅ Analysis command executed!")
    print("📁 Check the 'results' directory for outputs")
    print("📊 Open 'interactive_dashboard.html' for interactive results")

if __name__ == "__main__":
    # Check if main_analysis.py exists
    if not Path("main_analysis.py").exists():
        print("❌ Error: main_analysis.py not found!")
        print("Make sure you're running this from the project directory.")
        sys.exit(1)
    
    main()
