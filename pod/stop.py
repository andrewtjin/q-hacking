import json
import os
import time
import urllib.request

url = f"https://api.runpod.io/v2/pods/{os.environ['RUNPOD_POD_ID']}/action"
headers = {"Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}", "Content-Type": "application/json"}
# The container restarts if its command exits, so this asks until the stop kills it.
while True:
    try:
        request = urllib.request.Request(url, json.dumps({"action": "stop"}).encode(), headers, method="POST")
        print("stop asked:", urllib.request.urlopen(request, timeout=30).status, flush=True)
    except Exception as e:
        print("stop failed:", type(e).__name__, str(e)[:200], flush=True)
    time.sleep(30)
