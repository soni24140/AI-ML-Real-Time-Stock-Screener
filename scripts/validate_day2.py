"""Start day-two inference; app.py rejects validation without a saved model."""
import os
import subprocess
import sys
os.environ["RUN_PHASE"] = "VALIDATE"
subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], check=True)
