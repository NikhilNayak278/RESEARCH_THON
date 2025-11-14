""""
main_runner.py
Master script to run all steps automatically
"""

import subprocess
import sys
import os

def run_script(script_name, step_number):
    """Run a Python script and handle errors"""
    print("\n" + "=" * 80)
    print(f"STEP {step_number}: Running {script_name}...")
    print("=" * 80)

    try:
        result = subprocess.run([sys.executable, script_name], check=True, capture_output=False)
        if result.returncode == 0:
            print(f"\n✅ {script_name} completed successfully!")
            return True
        else:
            print(f"\n❌ {script_name} failed with return code {result.returncode}")
            return False
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error running {script_name}: {e}")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        return False

def main():
    print("\n" + "🚀" * 40)
    print("🛡️  RADIATION SHIELD OPTIMIZER - MASTER RUNNER 🛡️ ")
    print("🚀" * 40)

    # Check if dataset exists
    if not os.path.exists('sample_space_shields.csv'):
        print("\n❌ ERROR: sample_space_shields.csv not found!")
        print("   Make sure the CSV file is in the project directory.")
        return

    print(f"\n✅ Found dataset: sample_space_shields.csv")

    # Define all steps
    steps = [
        ('1_load_and_explore.py', 'Data Exploration'),
        ('2_preprocessing.py', 'Data Preprocessing'),
        ('3_train_neural_network.py', 'Neural Network Training'),
        ('4_genetic_algorithm_optimization.py', 'Genetic Algorithm Optimization'),
        ('5_visualize_results.py', 'Results Visualization'),
    ]

    completed_steps = []

    for step_num, (script, description) in enumerate(steps, 1):
        if not os.path.exists(script):
            print(f"\n❌ ERROR: {script} not found!")
            print(f"   Make sure all Python files are in the project directory.")
            break

        success = run_script(script, step_num)

        if success:
            completed_steps.append((step_num, description))
        else:
            print(f"\n⚠️  Stopping at step {step_num} due to error.")
            break

    # Summary
    print("\n" + "=" * 80)
    print("EXECUTION SUMMARY")
    print("=" * 80)

    if len(completed_steps) == len(steps):
        print(f"\n✅ ALL STEPS COMPLETED SUCCESSFULLY!")
        print(f"\nCompleted steps:")
        for step_num, desc in completed_steps:
            print(f"  {step_num}. {desc} ✅")

        print(f"\nNext steps:")
        print(f"  - Review the generated PNG files for visualizations")
        print(f"  - Read FINAL_REPORT.txt for detailed results")
        print(f"  - (Optional) Run Streamlit dashboard: streamlit run 6_streamlit_dashboard.py")

    else:
        print(f"\n⚠️  Completed {len(completed_steps)}/{len(steps)} steps")
        print(f"\nCompleted:")
        for step_num, desc in completed_steps:
            print(f"  {step_num}. {desc} ✅")

        print(f"\nFailed at:")
        for step_num, desc in steps[len(completed_steps):]:
            print(f"  {step_num}. {desc} ❌")

    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
