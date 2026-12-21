"""Check the release sources or emit a Docker Compose override on stdout."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VLLM = "/usr/local/lib/python3.14/dist-packages/vllm/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify Python files only")
    parser.add_argument("--service", default="deepseek-v4.1-flash-tp4")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_text())
    mounts = []
    for path, entry in manifest["files"].items():
        source = ROOT / entry["source"]
        if path.endswith(".py"):
            if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
                raise SystemExit(f"Source does not match release: {source}")
        elif args.check:
            continue
        elif not source.is_file() or source.stat().st_size == 0:
            raise SystemExit(f"Missing extension {source}. Run make first.")
        mounts.append({
            "type": "bind", "source": str(source), "target": VLLM + path,
            "read_only": True, "bind": {"create_host_path": False},
        })
    if not args.check:
        service = {
            "image": "ghcr.io/canoziia/vllm-sm80@" + manifest["image"],
            "pull_policy": "never",
            "environment": manifest["env"], "volumes": mounts,
        }
        print(json.dumps({"services": {args.service: service}}, indent=2))


if __name__ == "__main__":
    main()
