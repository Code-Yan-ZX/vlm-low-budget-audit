"""Verify publisher LFS bytes when the Hugging Face CDN exposes an Xet ETag."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from urllib.parse import urlsplit

import requests

from scripts.rres_repair.common import save, verify_freeze
from scripts.rres_roi_readout import read_the_object_field_stage as stage


DEFAULT = stage.DEFAULT.with_name(stage.DEFAULT.name + "_v2")


def download(photo):
    for attempt in range(1, 3):
        try:
            url = photo["source_url"]
            with requests.get(url, headers={"Accept-Encoding": "identity"}, stream=True, timeout=25) as response:
                destination = urlsplit(response.url)
                origin = response.history[0]
                linked = origin.headers.get("X-Linked-ETag", "").strip('"')
                length = int(origin.headers.get("X-Linked-Size", "0"))
                cdn_length = int(response.headers.get("Content-Length", "0"))
                kind = response.headers.get("Content-Type", "").split(";")[0]
                if (origin.url != url or origin.headers.get("X-Repo-Commit") != stage.REVISION
                        or not 0 < length == cdn_length <= stage.CAP_BYTES
                        or origin.status_code != 302 or response.status_code != 200
                        or destination.scheme != "https" or not destination.hostname.endswith(".hf.co")
                        or response.headers.get("Content-Encoding", "identity") != "identity"
                        or kind not in ("image/jpeg", "application/octet-stream")):
                    raise ValueError("Publisher revision, CDN status, or bounded original length differs")
                payload = response.raw.read(length + 1)
                if len(payload) != length or not payload.startswith(b"\xff\xd8\xff") or sha256(payload).hexdigest() != linked:
                    raise ValueError("The JPEG payload does not match the author-linked LFS SHA-256")
                return payload, {"source_url": url, "served_host": destination.hostname, "attempts": attempt,
                    "publisher_content_sha256": linked, "publisher_repo_commit": stage.REVISION,
                    "publisher_x_linked_etag": origin.headers.get("X-Linked-ETag"), "publisher_x_linked_size": length,
                    "cdn_content_length": cdn_length, "cdn_content_type": kind, "cdn_etag": response.headers.get("ETag"),
                    "encoded_bytes": len(payload)}
        except (IndexError, OSError, ValueError) as error:
            if attempt == 2:
                return None, {"source_url": photo["source_url"], "attempts": attempt,
                    "reason": f"{type(error).__name__}: {error}"}


def prepare(out):
    stage.download = download
    stage.prepare(out)
    supporting = out / "publisher_lfs_runtime"
    supporting.mkdir()
    copied = []
    for origin in (Path(stage.__file__), Path(__file__)):
        copied.append(Path(copy2(origin, supporting / origin.name)))
    save(supporting / "freeze.json", {
        "files": [stage.entry(path) for path in (out / "freeze.json", *copied)],
        "previous_cdn_etag_attempt_freeze_sha256": verify_freeze(stage.DEFAULT),
        "separate_holdout_header_only_probes": 1,
        "holdout_body_requests": 0,
    })
    print("LFS runtime freeze " + verify_freeze(supporting), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    prepare(parser.parse_args().out.resolve())
