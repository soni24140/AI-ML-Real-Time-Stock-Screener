"""Start the dashboard in strict day-one collection mode."""
import os
import subprocess
import sys
os.environ["RUN_PHASE"] = "COLLECT"
subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], check=True)
