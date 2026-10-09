"""Single-command reproducibility script retraining from scratch and regenerating all reports."""
import sys
import subprocess
from pathlib import Path

def main():
    print("=" * 70)
    print("REPRODUCE: Retraining all models from scratch & regenerating reports")
    print("=" * 70)
    
    # 1. Regenerate data
    print("\n[Step 1/3] Generating datasets and benchmarks...")
    subprocess.run([sys.executable, "-m", "src.data_generator"], check=True)
    
    # 2. Audio assets
    print("\n[Step 2/3] Verifying and generating audio assets...")
    subprocess.run([sys.executable, "-m", "src.generate_audio"], check=True)
    
    # 3. Master Experiment Runner
    print("\n[Step 3/3] Running master experiment suite across 3 seeds...")
    subprocess.run([sys.executable, "-m", "src.experiments.runner"], check=True)

    print("\n" + "=" * 70)
    print("REPRODUCIBILITY RUN COMPLETED SUCCESSFULLY!")
    print("All artifacts written to reports/ and logged to MLflow.")
    print("=" * 70)

if __name__ == "__main__":
    main()
