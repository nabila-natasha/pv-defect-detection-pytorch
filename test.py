"""Send a few sample cells to a running service.

    python test.py                          # http://localhost:8080
    python test.py http://<other-host>      # e.g. a Lambda Function URL
Needs the dataset: bash download_data.sh
"""
import sys
import requests

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080").rstrip("/")
DATA = "elpv-dataset/src/elpv_dataset/data/images"
# cells 1 and 5 are labelled defective (1.0), cell 4 is functional (0.0) in labels.csv
for name in ["cell0001.png", "cell0004.png", "cell0005.png"]:
    with open(f"{DATA}/{name}", "rb") as f:
        r = requests.post(f"{URL}/predict", files={"file": (name, f, "image/png")}, timeout=60)
    print(name, r.status_code, r.json())
print("health:", requests.get(f"{URL}/health", timeout=30).json())
