import webview
import subprocess
import sys
import time
import threading

def start_streamlit():
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true"])

# Start Streamlit di background thread
thread = threading.Thread(target=start_streamlit, daemon=True)
thread.start()

time.sleep(5)

webview.create_window("Ransomware Detection & Mitigation System", "http://localhost:8501", width=1200, height=800)
webview.start()