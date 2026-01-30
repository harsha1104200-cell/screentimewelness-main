import subprocess
import os
import sys

def run_script(script_path):
    """
    Runs a python script using the current python interpreter
    """
    print("\n==================================================")
    print(f"▶ Running: {os.path.basename(script_path)}")
    print("==================================================")

    try:
        subprocess.run([sys.executable, script_path], check=True)
        print(f"✅ Finished: {os.path.basename(script_path)}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running {script_path}")
        print(f"Exit code: {e.returncode}")
        sys.exit(1)

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(base_dir, "src")

    scripts = [
        "augment_dataset.py",
        "01_load_data.py",
        "02_process_data.py",
        "perform_eda.py",
        "03_baseline_models.py",
        "04_advanced_models.py",
        "05_hyperparameter_tuning.py",
        "06_final_model_selection.py",
        "07_statistical_validation.py",
        "09_model_interpretation.py"  # user input + output
    ]

    print("\n🚀 Starting Screen Time Wellness Full Pipeline...\n")

    for script in scripts:
        script_path = os.path.join(src_dir, script)

        if not os.path.exists(script_path):
            print(f"❌ Script not found: {script}")
            sys.exit(1)

        run_script(script_path)

    print("\n==================================================")
    print("🎉 SCREEN TIME WELLNESS PROGRAM COMPLETED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    main()
