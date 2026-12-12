import argparse
import json
from urllib.request import urlopen


def get_json(url):
    with urlopen(url, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {url}")

        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")

    health = get_json(base + "/health")

    if health.get("status") != "ok":
        raise RuntimeError("Health check failed")

    print("PASS: /health")

    schema = get_json(base + "/openapi.json")
    paths = schema.get("paths", {})

    for path in ("/health", "/sessions", "/sessions/{id}/steps"):
        if path not in paths:
            raise RuntimeError(f"Missing API: {path}")

        print(f"PASS: API route {path}")

    sessions = get_json(base + "/sessions")

    if not isinstance(sessions, list):
        raise RuntimeError("Invalid sessions response")

    print("PASS: Session read")
    print("HTTP SMOKE TEST PASS")
    print("WebSocket inference requires separate replay test")


if __name__ == "__main__":
    main()
