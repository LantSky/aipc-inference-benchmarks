import argparse
import fnmatch
import hashlib
import json
import subprocess
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("revision")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--include", action="append", required=True)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--modelscope")
    parser.add_argument("--pinned-manifest", type=Path)
    parser.add_argument("--modelscope-pinned-revision")
    args = parser.parse_args()
    if args.modelscope_pinned_revision and not (args.modelscope and args.pinned_manifest):
        parser.error("--modelscope-pinned-revision requires --modelscope and --pinned-manifest")

    endpoint = args.endpoint.rstrip("/")
    revision = urllib.parse.quote(args.revision, safe="")
    if args.pinned_manifest:
        pinned = json.loads(args.pinned_manifest.read_text(encoding="utf-8"))
        if pinned["repo"] != args.repo:
            raise ValueError("Pinned manifest repository does not match the requested repository")
        manifest = {"sha": pinned["revision"], "siblings": pinned["files"]}
    else:
        api = f"{endpoint}/api/models/{args.repo}/revision/{revision}?blobs=true"
        with urllib.request.urlopen(api, timeout=35) as response:
            manifest = json.load(response)
    if manifest["sha"] != args.revision:
        raise RuntimeError(f"Unexpected repository revision {manifest['sha']}")
    model_scope_files = {}
    if args.modelscope_pinned_revision:
        model_scope_files = {
            item["rfilename"]: {"Sha256": item["lfs"]["sha256"], "Revision": args.modelscope_pinned_revision}
            for item in manifest["siblings"] if item.get("lfs", {}).get("sha256")
        }
    elif args.modelscope:
        model_scope_api = (
            f"https://www.modelscope.cn/api/v1/models/{args.modelscope}"
            "/repo/files?Revision=master&Recursive=true"
        )
        with urllib.request.urlopen(model_scope_api, timeout=35) as response:
            model_scope_files = {item["Path"]: item for item in json.load(response)["Data"]["Files"]}
    files = [
        item for item in manifest["siblings"]
        if any(fnmatch.fnmatchcase(item["rfilename"], pattern) for pattern in args.include)
    ]
    if not files:
        raise RuntimeError("No model files match the requested patterns")

    def fetch(item):
        name = item["rfilename"]
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"Unexpected model filename {name}")
        file = args.destination.joinpath(*relative.parts)
        file.parent.mkdir(parents=True, exist_ok=True)
        partial = file.with_suffix(file.suffix + ".part")
        size = item.get("size")
        digest = (item.get("lfs") or {}).get("sha256")
        if file.is_file() and size is not None and file.stat().st_size == size:
            if digest is None:
                return
            with file.open("rb") as downloaded:
                if hashlib.file_digest(downloaded, "sha256").hexdigest() == digest:
                    return
            raise RuntimeError(f"Existing file failed checksum: {file}")

        aria_control = partial.with_name(partial.name + ".aria2")
        if aria_control.exists() or not partial.is_file() or partial.stat().st_size != size:
            url = f"{endpoint}/{args.repo}/resolve/{revision}/{urllib.parse.quote(name)}"
            model_scope_file = model_scope_files.get(name)
            if digest and model_scope_file and model_scope_file["Sha256"] == digest:
                version = model_scope_file["Revision"]
                url = (f"https://www.modelscope.cn/models/{args.modelscope}"
                       f"/resolve/{version}/{urllib.parse.quote(name)}")
            if digest and size and size >= 64 * 1024 ** 2:
                subprocess.run([
                    "aria2c", "--continue=true", "--file-allocation=none",
                    "--max-connection-per-server=8", "--split=8", "--min-split-size=8M",
                    "--max-tries=5", "--retry-wait=3", "--connect-timeout=12", "--timeout=45",
                    "--summary-interval=15", "--console-log-level=warn", "--download-result=hide",
                    "--auto-file-renaming=false", "--dir", str(partial.parent),
                    "--out", partial.name, url,
                ], check=True)
            else:
                subprocess.run([
                    "curl", "--fail", "--location", "--silent", "--show-error",
                    "--retry", "3", "--retry-delay", "2", "--connect-timeout", "12",
                    "--speed-time", "45", "--speed-limit", "16384",
                    "--continue-at", "-", "--output", str(partial), url,
                ], check=True)
        if size is not None and partial.stat().st_size != size:
            raise RuntimeError(f"Wrong size for {name}: {partial.stat().st_size} != {size}")
        if digest:
            with partial.open("rb") as downloaded:
                if hashlib.file_digest(downloaded, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"Wrong SHA-256 for {name}")
        partial.replace(file)
        print(f"{name}: {file.stat().st_size} bytes verified", flush=True)

    print(f"{args.repo}@{args.revision}: {len(files)} files", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(fetch, files))
    (args.destination / "benchmark-download.json").write_text(
        json.dumps({"source": endpoint, "repo": args.repo, "revision": args.revision, "modelscope": args.modelscope, "files": files}, indent=2),
        encoding="utf-8",
    )
    print("Download complete", flush=True)


if __name__ == "__main__":
    main()
