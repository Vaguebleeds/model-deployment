"""
test_api.py

Simple smoke-test script for the deployed Titanic prediction API.
Works against either the local Flask dev server or the Dockerized version,
since both expose the same endpoints on port 5000.

Run with:
    python test_api.py [--host http://127.0.0.1:5000]
"""

import argparse
import json

import requests


def run_tests(host):
    print(f"Testing API at {host}\n")

    print("1) GET /health")
    r = requests.get(f"{host}/health")
    print(f"   status={r.status_code}  body={r.json()}\n")
    assert r.status_code == 200

    print("2) GET /info")
    r = requests.get(f"{host}/info")
    print(f"   status={r.status_code}  body={json.dumps(r.json())}\n")
    assert r.status_code == 200

    print("3) POST /predict (single passenger)")
    payload = {
        "Title_Mr": 1, "Sex": 0, "Title_Mrs": 0, "Title_Miss": 0,
        "Pclass_3": 1, "HasCabin": 0, "Fare": -0.5, "FareGroup_VeryHigh": 0,
    }
    r = requests.post(f"{host}/predict", json=payload)
    print(f"   status={r.status_code}  body={r.json()}\n")
    assert r.status_code == 200

    print("4) POST /predict (batch of 2 passengers)")
    payload = [
        {"Title_Mr": 0, "Sex": 1, "Title_Mrs": 1, "Title_Miss": 0,
         "Pclass_3": 0, "HasCabin": 1, "Fare": 1.2, "FareGroup_VeryHigh": 1},
        {"Title_Mr": 1, "Sex": 0, "Title_Mrs": 0, "Title_Miss": 0,
         "Pclass_3": 1, "HasCabin": 0, "Fare": -0.6, "FareGroup_VeryHigh": 0},
    ]
    r = requests.post(f"{host}/predict", json=payload)
    print(f"   status={r.status_code}  body={r.json()}\n")
    assert r.status_code == 200

    print("5) POST /predict (missing fields -> expect 400)")
    r = requests.post(f"{host}/predict", json={"Sex": 1})
    print(f"   status={r.status_code}  body={r.json()}\n")
    assert r.status_code == 400

    print("All tests passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:5000")
    args = parser.parse_args()
    run_tests(args.host)
