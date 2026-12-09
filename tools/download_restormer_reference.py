"""Download the author's frozen Restormer GoPro reference with source and hashes."""

import argparse, json, hashlib, urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = a.output
    r.mkdir(parents=True, exist_ok=True)
    if (r / "provenance.json").exists():
        meta = json.loads((r / "provenance.json").read_text())
        if all(
            (r / k).exists() and hashlib.sha256((r / k).read_bytes()).hexdigest() == v
            for k, v in meta["sha256"].items()
        ):
            print("Verified cached Restormer files")
            return

    def get(url):
        return urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "KG-TSRDeblur-reproduction"}),
            timeout=60,
        )

    commit = json.load(get("https://api.github.com/repos/swz30/Restormer/commits/main"))["sha"]
    release = json.load(get("https://api.github.com/repos/swz30/Restormer/releases/tags/v1.0"))
    asset = next(x for x in release["assets"] if x["name"] == "motion_deblurring.pth")
    files = [
        (
            "restormer_arch.py",
            f"https://raw.githubusercontent.com/swz30/Restormer/{commit}/basicsr/models/archs/restormer_arch.py",
        ),
        ("LICENSE.md", f"https://raw.githubusercontent.com/swz30/Restormer/{commit}/LICENSE.md"),
        ("motion_deblurring.pth", asset["browser_download_url"]),
    ]
    for name, url in files:
        temp = r / (name + ".part")
        with get(url) as response, temp.open("wb") as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                out.write(block)
        if name == "motion_deblurring.pth" and temp.stat().st_size != asset["size"]:
            raise ValueError("Incomplete weight download")
        temp.replace(r / name)
    meta = dict(
        repository="https://github.com/swz30/Restormer",
        commit=commit,
        release="v1.0",
        weight_url=asset["browser_download_url"],
        training_domain="Official GoPro model, zero-shot transfer reference; different training data",
        sha256={name: hashlib.sha256((r / name).read_bytes()).hexdigest() for name, _ in files},
    )
    (r / "provenance.json").write_text(json.dumps(meta, indent=2))
    print(r)


if __name__ == "__main__":
    main()
