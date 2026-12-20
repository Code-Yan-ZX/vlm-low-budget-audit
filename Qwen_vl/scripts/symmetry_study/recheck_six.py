"""Repeat all scoring in a temporary tree. Keep original files, publish corrected summary."""

import sys
from pathlib import Path
import tempfile
import shutil
from score_six import score
from study import load, digest, save


def recheck(out):
    before = load(out / "summary.json")
    for k, h in before["sha256"].items():
        assert digest(out / k) == h
    with tempfile.TemporaryDirectory() as temp:
        run = Path(temp)
        for f in (
            "panel.json",
            "snapshot",
            "freeze.json",
            "predictions.jsonl",
            "choices.jsonl",
            "runtime.json",
        ):
            (run / f).symlink_to(out / f)
        score(run)
        after = load(run / "summary.json")
        for k, h in before["sha256"].items():
            if k != "score_six.py":
                assert after["sha256"][k] == h
        assert (
            after["contrasts"] == before["contrasts"]
            and after["arms"] == before["arms"]
        )
        for k, v in before["detail"].items():
            if k != "coverage":
                assert after["detail"][k] == v
        cases = load(out / "cases.json")
        for end, label in (("f", "first"), ("l", "last")):
            rows = [r for r in cases if r["edit"] == end]
            c = after["detail"]["coverage"][label]
            assert len(rows) == 512
            assert c["same"] == sum(r["own"] == r["other"] for r in rows)
            for k in ("own", "other"):
                assert c[k + "_C"] == sum("C" in r[k] for r in rows)
            for k in ("strict", "both"):
                assert (
                    c["any_" + k]
                    == before["detail"]["coverage"][label]["any_" + k]
                    == sum(any(g[k] for g in r["pairs"].values()) for r in rows)
                )
        print("checked", after["detail"]["coverage"])
        folder = out / "regrade_v2"
        if folder.exists():
            assert load(folder / "summary.json") == after
            assert digest(folder / "score_six.py") == after["sha256"]["score_six.py"]
            return
        folder.mkdir()
        for f in ("score_six.py", "summary.json"):
            shutil.copyfile(run / f, folder / f)
        save(
            folder / "provenance.json",
            dict(
                original=digest(out / "summary.json"),
                corrected=digest(folder / "summary.json"),
                root_for_shared_files="..",
                changes=[
                    "detail.coverage.{first,last}.{same,own_C,other_C}",
                    "sha256.score_six.py",
                ],
            ),
        )


if __name__ == "__main__":
    recheck(Path(sys.argv[1]).resolve())
