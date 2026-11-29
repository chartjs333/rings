"""Run the standard EEG workflow using the 28-column CUDA engine."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eeg"))
from run_eeg import main

if __name__ == "__main__":
    main(HERE / "engine.py")
