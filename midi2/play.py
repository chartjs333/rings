"""Open a MIDI voice batch in the shared 3D FlyWire player."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"eeg2"))
    runpy.run_path(str(Path(__file__).resolve().parents[1]/"eeg2/play.py"), run_name="__main__")
