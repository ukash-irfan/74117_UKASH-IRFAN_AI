import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="CAR MECHANICS", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "server.py")
URL = "http://127.0.0.1:5000/"


def is_port_open(host="127.0.0.1", port=5000):
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def ensure_server_running():
    if is_port_open():
        return
    env = os.environ.copy()
    env["BROWSER"] = "none"
    subprocess.Popen(
        [sys.executable, SERVER_SCRIPT],
        cwd=BASE_DIR,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(30):
        if is_port_open():
            break
        time.sleep(0.2)


ensure_server_running()

try:
    with urllib.request.urlopen(URL, timeout=5) as resp:
        html_doc = resp.read().decode("utf-8")
except Exception as exc:
    st.error(f"Could not load CAR MECHANICS interface: {exc}")
    st.stop()

# Route fetch calls through a tiny local bridge or render directly
components.html(html_doc, height=960, scrolling=True)
