"""Materialize a bounded native MTVQA source audit before any low-grid reader runs."""

from argparse import ArgumentParser
from ast import literal_eval
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import re
from pathlib import Path
from time import perf_counter
import unicodedata

from PIL import Image, ImageDraw, ImageOps
import pyarrow.parquet as pq
import requests

from scripts.rres_field_readout.reader import Reader, ocr_assets
from scripts.rres_keep_where.data import NearIndex, visual_identity


REPO = "ByteDance/MTVQA"
REVISION = "7cdca63ec6cd71cdd0b52f79fc3176bb9ce36a9c"
SOURCES = (
    (0, 5, "FR", 336398768, "5cfbb8df0cd49373196e01eeef74ecc2704f8df1f94e7e834500b6eeb34f3d2c"),
    (1, 2, "IT", 317022327, "43489994e340c3921f0120120367bf33042a44fdd4ce9198e34a8aa5875ca40f"),
)
SALT = "mtvqa-test-native-latin-factoid-v1"
LIMIT_PER_LANGUAGE = 24
BYTE_CAP_PER_SHARD = 55_000_000
MIN_WORD_CONFIDENCE = 55
LITERAL = re.compile(r"[a-z0-9À-ÖØ-öø-ÿ][a-z0-9À-ÖØ-öø-ÿ'’.,%& /-]{1,27}", re.I)
PROMPTS = {
    "FR": (
        r"\b(?:texte|mot|lettres?|numéro|adresse|nom|titre|prix|marque)\b|"
        r"\b(?:écri\w+|lis\w*|lire|inscri\w+|indiqu\w+|affich\w+|imprim\w+)\b",
        r"\b(?:couleur|type|combien|pourquoi|signifie|langue|nombre\s+de|calcule\w*|matériau|différence)\b",
    ),
    "IT": (
        r"\b(?:testo|parol[ae]|letter[ae]|numero|indirizzo|nome|titolo|prezzo|marca|"
        r"scritto|scritta|scritti|scritte|legge|leggere|indic\w+|stamp\w+)\b",
        r"\b(?:colore|colori|tipo|quanti|quante|perché|significa|lingua|numero\s+di|calcol\w*|materiale|differenza)\b",
    ),
}
OUT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout/cpu_mtvqa_source_viability_20261203"


def digest(data):
    return sha256(data).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().strip().split())


class NativeParquet:
    """Serve only requested Parquet byte ranges and keep a receipt for every range."""

    mode = "rb"
    closed = False

    def __init__(self, index, size, lfs):
        self.path = f"data/test-{index:05d}-of-00003.parquet"
        self.url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{self.path}"
        self.size, self.lfs, self.position = size, lfs, 0
        self.ranges = []
        self.cache = {}
        self.transferred = 0
        self.session = requests.Session()

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, size=-1):
        start = self.position
        size = min(size, self.size - start) if size >= 0 else self.size - start
        if size == 0:
            return b""
        if size < 0 or start < 0:
            raise ValueError(f"Invalid range {start}/{size}")
        end = start + size - 1
        self.position = end + 1
        if (start, end) in self.cache:
            return self.cache[start, end]
        if self.transferred + size > BYTE_CAP_PER_SHARD:
            raise ValueError(f"Pinned column range on {self.path} exceeds the transfer cap")
        request_range = f"bytes={start}-{end}"
        query = {"download": "true", "rres_mtvqa_range_v1": f"{start}-{end}"}
        with self.session.get(self.url, params=query, headers={"Range": request_range}, stream=True,
                              timeout=(10, 45)) as response:
            if (response.status_code != 206
                    or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}"):
                raise ValueError(f"Unexpected range result {response.status_code} for {self.path} {request_range}")
            link = response.history[0].headers if response.history else response.headers
            if (link.get("x-repo-commit") != REVISION
                    or link.get("x-linked-etag", "").strip('"') != self.lfs):
                raise ValueError(f"Missing published revision or LFS digest for {self.path}")
            payload = response.raw.read(size + 1)
        if len(payload) != size:
            raise ValueError(f"Truncated {self.path} {request_range}")
        self.transferred += size
        self.ranges.append({"start": start, "end": end, "bytes": size, "sha256": digest(payload)})
        if size < 1_000_000:
            self.cache[start, end] = payload
        return payload


def shortlist(source):
    index, group, language, size, lfs = source
    remote = NativeParquet(index, size, lfs)
    parquet = pq.ParquetFile(remote)
    meta = parquet.read_row_group(group, columns=["id", "qa_pairs", "lang"], use_threads=False).to_pylist()
    image_col = parquet.metadata.row_group(group).column(0)
    matches = []
    include, exclude = PROMPTS[language]
    for offset, row in enumerate(meta):
        if row["lang"] != language:
            continue
        for index, pair in enumerate(literal_eval(row["qa_pairs"])):
            question, answer = pair["question"], pair["answer"]
            gold = normalized(answer)
            if (LITERAL.fullmatch(gold) and len(gold.split()) <= 3
                    and gold not in {"oui", "non", "no", "sì", "si", "français", "italiano"}
                    and re.search(include, normalized(question))
                    and not re.search(exclude, normalized(question))):
                identity = row["id"]
                matches.append({"id": f"{identity}:{index}", "parent": f"MTVQA:TEST:{identity}",
                                "source_image_id": identity, "offset": offset, "question": question,
                                "gold": answer, "site": language, "annotation_index": index})
    matches.sort(key=lambda row: digest(f"{SALT}/{row['id']}".encode()))
    parents = list(dict.fromkeys(row["parent"] for row in matches))[:LIMIT_PER_LANGUAGE]
    selected = [row for row in matches if row["parent"] in parents]
    metadata = {"path": remote.path, "lfs_sha256": remote.lfs, "parquet_bytes": remote.size,
                "group": group, "language": language, "group_rows": len(meta),
                "language_rows": sum(row["lang"] == language for row in meta),
                "group_language_counts": dict(Counter(row["lang"] for row in meta)),
                "image_column_compressed_bytes": image_col.total_compressed_size,
                "metadata_ranges": list(remote.ranges), "eligible_qa": len(matches),
                "eligible_parents": len({row['parent'] for row in matches}), "selected": selected}
    return remote, parquet, metadata


def materialize(prepared):
    remote, parquet, metadata = prepared
    values = parquet.read_row_group(metadata["group"], columns=["image", "id"], use_threads=False).to_pylist()
    payloads = {}
    for candidate in metadata["selected"]:
        row = values[candidate["offset"]]
        if row["id"] != candidate["source_image_id"] or not row["image"]["bytes"]:
            raise ValueError(f"Published image/annotation identity mismatch on {candidate['id']}")
        payloads[candidate["parent"]] = (row["image"]["bytes"], row["image"]["path"])
    metadata["all_ranges"] = remote.ranges
    metadata["transferred_bytes"] = remote.transferred
    remote.session.close()
    return payloads


def matches_for_gold(words, gold):
    grouped = defaultdict(list)
    for word in words:
        grouped[word["line"]].append(word)
    length = len(gold.split())
    results = []
    for line in grouped.values():
        line.sort(key=lambda word: word["box"][0])
        for start in range(len(line) - length + 1):
            span = line[start:start + length]
            transcription = normalized(" ".join(word["text"] for word in span))
            if transcription != gold:
                continue
            boxes = [word["box"] for word in span]
            results.append({"confidence": min(word["confidence"] for word in span),
                            "bbox_xyxy": [min(box[0] for box in boxes), min(box[1] for box in boxes),
                                          max(box[2] for box in boxes), max(box[3] for box in boxes)]})
    return results


def contact_sheet(out, candidates):
    for i in range(0, len(candidates), 6):
        group = candidates[i:i + 6]
        canvas = Image.new("RGB", (1440, 370 * ((len(group) + 2) // 3)), "white")
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(group):
            x, y = (j % 3) * 480, (j // 3) * 370
            with Image.open(row["image_path"]) as source:
                view = ImageOps.contain(source.convert("RGB"), (465, 285), Image.Resampling.LANCZOS)
                scale_x, scale_y = view.width / source.width, view.height / source.height
                a, b, c, d = row["bbox_xyxy"]
                target = (round(a * scale_x) - 2, round(b * scale_y) - 2,
                          round(c * scale_x) + 2, round(d * scale_y) + 2)
                ImageDraw.Draw(view).rectangle(target, outline="#fa245d", width=2)
                canvas.paste(view, (x + 6, y + 65))
            annotation = f"{row['id']}  {row['question']}"
            safe_text = annotation.encode("latin-1", errors="replace").decode("latin-1")
            for line in range(0, min(len(safe_text), 144), 64):
                draw.text((x + 6, y + 6 + line // 64 * 14), safe_text[line:line + 64], fill="black")
        canvas.save(out / f"review_{i // 6:02d}.png")


def run(out):
    out.mkdir(exist_ok=False)
    (out / "native").mkdir()
    source_snapshot = out / Path(__file__).name
    source_snapshot.write_bytes(Path(__file__).read_bytes())
    with ThreadPoolExecutor(max_workers=2) as executor:
        prepared = list(executor.map(shortlist, SOURCES))
        protocols = [item[2] for item in prepared]
        print("Metadata shortlist", [(row["language"], row["eligible_parents"], len(row["selected"]))
                                    for row in protocols], flush=True)
        write(out / "protocol_and_shortlist.json", {"repo": REPO, "revision": REVISION, "salt": SALT,
              "license": "CC-BY-NC-4.0", "cohort_rule": "Test fixed groups; choose up to 24 parents per language by metadata hash before fetching image column.",
              "source_locator": "Tesseract English 4.1.1 at full native grayscale and PSM 11. Source-only, before any A/B/C render or scores.",
              "images": "Exact embedded author-release image bytes; original camera masters are not published.",
              "ambiguity": "No author boxes or source domain class; candidate boxes need independent human semantic review.",
              "sources": protocols})
        payloads = {key: value for batch in executor.map(materialize, prepared) for key, value in batch.items()}
    print("Native bytes bound to metadata", len(payloads), flush=True)
    from scripts.rres_roi_readout.source_lowfail_infovqa_budget96_intake import old_identities
    _, history, history_pins, history_receipt = old_identities()
    within = NearIndex()
    evidence, provisional, dispositions = [], [], Counter()
    chosen_parents = set()
    with Reader() as reader:
        if reader.version != "4.1.1":
            raise ValueError(f"Unexpected source locator version {reader.version}")
        for source in protocols:
            for candidate in source["selected"]:
                parent = candidate["parent"]
                if parent in chosen_parents:
                    continue
                if parent not in payloads:
                    raise ValueError(f"Missing exact bytes for {parent}")
                payload, embedded_path = payloads[parent]
                identity = visual_identity(payload)
                if not any(row["parent"] == parent for row in evidence):
                    exposure = history.reason(parent, identity) or history.near.match(identity["dhash64"], identity["image_size"])
                    duplicate = within.match(identity["dhash64"], identity["image_size"])
                    reason = "historical_match" if exposure else "within_mtvqa_match" if duplicate else None
                    words = []
                    latency = None
                    if reason is None:
                        within.add(identity["dhash64"], identity["image_size"], parent)
                        start = perf_counter()
                        with Image.open(BytesIO(payload)) as image:
                            if image.getexif().get(274, 1) != 1:
                                reason = "native_exif_orientation_requires_registration"
                            elif max(image.size) > 6000:
                                reason = "native_source_exceeds_bounded_cpu_limit"
                            else:
                                words = reader._recognize(image.convert("L"), 11)
                        latency = (perf_counter() - start) * 1000
                    evidence.append({"parent": parent, "identity": identity, "embedded_image_path": embedded_path,
                                     "historical_match": exposure, "within_match": duplicate, "exclusion": reason,
                                     "ocr_ms": latency, "words": words})
                source_info = next(item for item in evidence if item["parent"] == parent)
                if source_info["exclusion"]:
                    dispositions[source_info["exclusion"]] += 1
                    continue
                spans = matches_for_gold(source_info["words"], normalized(candidate["gold"]))
                if len(spans) != 1 or spans[0]["confidence"] < MIN_WORD_CONFIDENCE:
                    dispositions["no_unique_source_ocr_span"] += 1
                    continue
                source_path = out / "native" / f"{candidate['source_image_id']}{identity['suffix']}"
                source_path.write_bytes(payload)
                row = {**candidate, "dataset": "MTVQA", "image_path": str(source_path.resolve()),
                       "image_sha256": identity["image_sha256"], "source_rgb_sha256": identity["pixel_sha256"],
                       "source_wh": identity["image_size"], "source_format": identity["image_format"],
                       "origin_parquet": source["path"], "origin_group": source["group"],
                       "template_id": None, "bbox_xyxy": spans[0]["bbox_xyxy"],
                       "source_ocr_confidence": spans[0]["confidence"], "status": "requires_blind_review"}
                provisional.append(row)
                chosen_parents.add(parent)
                dispositions["provisional"] += 1
    write(out / "provisional.json", {"rows": provisional})
    write(out / "source_readings.json", evidence)
    contact_sheet(out, provisional)
    write(out / "report.json", {"source_retrieval": protocols, "source_hist_sha256": {
        str(path): digest(path.read_bytes()) for path in sorted(history_pins)},
        "history_receipt": history_receipt, "source_locator_asset_sha256": {
            str(path): digest(path.read_bytes()) for path in ocr_assets()},
        "native_bound_parents": len(payloads), "decoded_max_axis_pixels": max(
            (max(item["identity"]["image_size"]) for item in evidence), default=None),
        "dispositions_per_qa": dict(dispositions), "provisional_by_language": dict(Counter(
            row["site"] for row in provisional)), "provisional_parents": len(provisional),
        "status": "native evidence packed; blinded semantic review pending"})
    files = [path for path in out.rglob("*") if path.is_file()]
    write(out / "freeze.json", {"sha256": {str(path.relative_to(out)): digest(path.read_bytes())
                                         for path in sorted(files)}})
    print("Locator provisional parents", len(provisional), dict(dispositions), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.out.resolve())
