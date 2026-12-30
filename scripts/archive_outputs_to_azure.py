"""Create-only private output archive. Purge only from a completed read-back receipt."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from azure.core import MatchConditions
from azure.core.exceptions import ResourceExistsError
from azure.identity import AzureCliCredential
from azure.storage.blob import ContainerClient

from src.artifacts.azure_workflow import check_private_container

ROOT = Path("outputs")
ACCOUNT = "https://tactiqaistorage.blob.core.windows.net"
CONTAINER = "tactiq-artifacts"
PREFIX = "project-archive/"
STATE = ROOT / ".verified-archive"
LONG = "tottenham_arsenal_long"


def offline_replay(rel):
    # Every replay uses a hard link to the same clean MP4. Only the
    # generated metadata and analysis pages take additional disk space.
    return (
        len(rel.parts) == 5
        and rel.parts[:3] == ("t1", "library", LONG)
        and rel.parts[3]
        in {
            "temporal_test",
            "flight_test",
            "pixel_test",
            "transfer_test",
            "fusion_previous_clean",
        }
        and (
            rel.name in {"index.json", "ready.json", "sightings.json"}
            or rel.suffix == ".gz"
            and rel.stem.isdecimal()
        )
    )


def eligible(rel):
    if (
        not rel.parts
        or rel.is_absolute()
        or ".." in rel.parts
        or rel.name.endswith((".tmp", ".partial"))
    ):
        return False
    top = rel.parts[0]
    if top == "t1":
        if len(rel.parts) < 3:
            return False
        if rel.parts[1] == "library":
            if rel.parts[2] == LONG:
                if offline_replay(rel):
                    return True
                return len(rel.parts) == 4 and rel.name in (
                    "detections.json",
                    "tracks.json",
                    "video.mp4",
                    "tracking.mp4",
                )
            return (
                rel.parts[2].startswith(LONG + "_")
                and rel.parts[2][len(LONG) + 1 :].isdigit()
            )
        return rel.parts[1].startswith("before-")
    if top == "full_cv":
        return rel.as_posix() == f"full_cv/{LONG}/{LONG}.mp4"
    return top not in (
        STATE.name,
        "azure_output_archive_manifest.json",
        "world_model",
        "m23",
        "m24",
        "m25",
    )


def preserve(rel):
    # Leave live serving and review inputs, registries and audit receipts available.
    first = rel.parts[0]
    return (
        len(rel.parts) == 1
        and rel.suffix != ".mp4"
        or first
        in {
            "m19",
            "m20",
            "m27",
            "m28",
            "m31",
            "m33",
            "m34",
            "models",
            "assistant_m18",
            "azure_video_uploads",
            "youtube",
            "azure_runtime_cache",
        }
        or (
            first.startswith("analytics_")
            and first.endswith("_tactics")
            and "_half_" not in first
        )
        or any(part in ("human_review", "labels", "annotations") for part in rel.parts)
        or rel.as_posix().startswith(
            (
                "m21/analysis_final_v1/",
                "m22/analysis_review_v1/",
                "m22/pretrained/",
                "m32/",
                "ml/ball_m16/",
            )
        )
    )


def sha(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def local(rel):
    path = ROOT / rel
    if (
        not eligible(rel)
        or ROOT.is_symlink()
        or path.resolve() != ROOT.resolve() / rel
        or not path.is_file()
    ):
        raise ValueError(f"Unsafe archive entry {rel}")
    return path


def fingerprint(rel):
    p = local(rel)
    stat = p.stat()
    with p.open("rb") as f:
        digest = sha(f)
    if stat.st_mtime_ns != p.stat().st_mtime_ns:
        raise ValueError(f"Changed during scan {rel}")
    return {"path": rel.as_posix(), "bytes": stat.st_size, "sha256": digest}


def atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def upload(client, name, stream):
    try:
        client.upload_blob(name, stream, overwrite=False, max_concurrency=3)
    except ResourceExistsError:
        pass
    return client.get_blob_client(name).get_blob_properties().etag


def same_version(current, expected):
    # Azure list_blobs returns a bare ETag. get_blob_properties returns
    # the same HTTP entity tag surrounded by one pair of double quotes.
    def unquote(tag):
        if not isinstance(tag, str):
            return None
        if tag.startswith('"') and tag.endswith('"'):
            tag = tag[1:-1]
        return tag if tag and '"' not in tag and not tag.startswith("W/") else None

    version = unquote(current)
    return version is not None and version == unquote(expected)


def download(client, name, etag):
    return client.download_blob(
        name,
        etag=etag,
        match_condition=MatchConditions.IfNotModified,
        max_concurrency=3,
    )


def verify_pack(stream, group):
    with ZipFile(stream) as z:
        if z.namelist() != [x["path"] for x in group]:
            raise ValueError("Archive membership mismatch")
        for entry in group:
            with z.open(entry["path"]) as f:
                if sha(f) != entry["sha256"]:
                    raise ValueError(f"Verification failed {entry['path']}")


def pack(client, group, inventory):
    key = hashlib.sha256(encode(group)).hexdigest()
    name = PREFIX + "packs/" + key + ".zip"
    etag = inventory.get(name)
    if not etag:
        with TemporaryFile() as stream:
            with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=1) as z:
                for e in group:
                    z.write(local(Path(e["path"])), e["path"])
            stream.seek(0)
            etag = upload(client, name, stream)
    with TemporaryFile() as stream:
        download(client, name, etag).readinto(stream)
        verify_pack(stream, group)
    return {"blob": name, "etag": etag, "files": group}


def verify_single(client, entry, etag):
    name = PREFIX + "outputs/" + entry["path"]
    h = hashlib.sha256()
    for block in download(client, name, etag).chunks():
        h.update(block)
    if h.hexdigest() == entry["sha256"]:
        return {"blob": name, "etag": etag, "files": [entry]}
    return None


def archive(client, inventory, replays=False):
    paths = [
        p.relative_to(ROOT)
        for p in sorted(ROOT.rglob("*"))
        if p.is_file()
        and not p.is_symlink()
        and eligible(p.relative_to(ROOT))
        and offline_replay(p.relative_to(ROOT)) == replays
    ]
    print("Scanning", len(paths), flush=True)
    with ThreadPoolExecutor(4) as pool:
        entries = list(pool.map(fingerprint, paths))
    print("Inventory", len(entries), sum(e["bytes"] for e in entries), flush=True)
    prior = {}
    log = STATE / ("replays.jsonl" if replays else "verified.jsonl")
    if log.exists():
        for line in log.read_bytes().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if same_version(inventory.get(record["blob"]), record["etag"]):
                for e in record["files"]:
                    prior[e["path"]] = (record, e)
    pending = {e["path"]: e for e in entries}
    records = {}

    def accept(record):
        if record["blob"] in records:
            return
        for e in record["files"]:
            if pending[e["path"]] != e:
                raise ValueError("Archive snapshot changed")
            del pending[e["path"]]
        records[record["blob"]] = record

    for record, _ in prior.values():
        if record["blob"] not in records and all(
            pending.get(e["path"]) == e for e in record["files"]
        ):
            accept(record)
    groups = []
    group = []
    size = 0
    singles = []
    for e in pending.values():
        name = PREFIX + "outputs/" + e["path"]
        if name in inventory:
            singles.append((e, inventory[name]))
            continue
        if group and (size + e["bytes"] > 96 * 1024**2 or len(group) >= 1500):
            groups.append(group)
            group = []
            size = 0
        group.append(e)
        size += e["bytes"]
    if group:
        groups.append(group)
    print(
        "Previously verified",
        len(entries) - len(pending),
        "individual blobs",
        len(singles),
        "packs",
        len(groups),
        flush=True,
    )
    with (
        log.open("ab") as out,
        ThreadPoolExecutor(8) as readers,
        ThreadPoolExecutor(3) as writers,
    ):
        out.write(b"\n")
        jobs = {readers.submit(verify_single, client, e, t): e for e, t in singles}
        jobs.update({writers.submit(pack, client, g, inventory): None for g in groups})
        for i, future in enumerate(as_completed(jobs), 1):
            record = future.result()
            if not record:
                record = pack(client, [jobs[future]], inventory)
            accept(record)
            out.write(encode(record) + b"\n")
            out.flush()
            if i % 200 == 0 or len(record["files"]) > 100:
                print(
                    "Verified",
                    len(entries) - len(pending),
                    "of",
                    len(entries),
                    flush=True,
                )
    if pending or not records:
        raise ValueError("Incomplete snapshot")
    data = encode(
        {
            "schema": 2,
            "count": len(entries),
            "bytes": sum(e["bytes"] for e in entries),
            "objects": list(records.values()),
        }
    )
    key = hashlib.sha256(data).hexdigest()
    name = PREFIX + "manifests/" + key + ".json"
    etag = inventory.get(name) or upload(client, name, data)
    if download(client, name, etag).readall() != data:
        raise ValueError("Manifest mismatch")
    atomic(STATE / (key + ".json"), data)
    print("Verified manifest", key, len(entries), flush=True)


def receipt(client, key, inventory):
    if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
        raise ValueError("Invalid manifest ID")
    name = PREFIX + "manifests/" + key + ".json"
    data = download(client, name, inventory[name]).readall()
    if hashlib.sha256(data).hexdigest() != key:
        raise ValueError("Invalid manifest")
    payload = json.loads(data)
    if payload["schema"] != 2 or payload["count"] != sum(
        len(r["files"]) for r in payload["objects"]
    ):
        raise ValueError("Incomplete manifest")
    for r in payload["objects"]:
        if not same_version(inventory.get(r["blob"]), r["etag"]):
            raise ValueError("Archive object changed")
        if not r["blob"].startswith((PREFIX + "packs/", PREFIX + "outputs/")):
            raise ValueError("Unexpected archive location")
    entries = [e for r in payload["objects"] for e in r["files"]]
    if (
        sum(e["bytes"] for e in entries) != payload["bytes"]
        or len({e["path"] for e in entries}) != payload["count"]
        or any(not eligible(Path(e["path"])) for e in entries)
    ):
        raise ValueError("Invalid file inventory")
    return payload


def purge(client, key, inventory):
    payload = receipt(client, key, inventory)
    if (STATE / (key + ".json")).read_bytes() != encode(payload):
        raise ValueError("Missing local verification")
    count = total = retained = 0
    with (STATE / (key + ".removed")).open("a") as log:
        for record in payload["objects"]:
            for entry in record["files"]:
                rel = Path(entry["path"])
                if preserve(rel):
                    retained += 1
                    continue
                if not (ROOT / rel).exists():
                    continue
                path = local(rel)
                before = path.stat()
                if fingerprint(rel) != entry:
                    raise ValueError(f"Changed since archive {rel}")
                after = path.stat()
                if (before.st_ino, before.st_mtime_ns) != (
                    after.st_ino,
                    after.st_mtime_ns,
                ):
                    raise ValueError("File changed")
                path.unlink()
                log.write(json.dumps(entry["path"]) + "\n")
                count += 1
                total += entry["bytes"]
    print("Removed", count, total, "retained", retained)


def restore(client, payload, prefix):
    for r in payload["objects"]:
        chosen = [
            e
            for e in r["files"]
            if (e["path"] == prefix or e["path"].startswith(prefix.rstrip("/") + "/"))
            and not (ROOT / e["path"]).exists()
        ]
        if not chosen:
            continue
        with ExitStack() as stack:
            stream = stack.enter_context(TemporaryFile())
            download(client, r["blob"], r["etag"]).readinto(stream)
            stream.seek(0)
            zipped = (
                stack.enter_context(ZipFile(stream))
                if r["blob"].startswith(PREFIX + "packs/")
                else None
            )
            for e in chosen:
                p = ROOT / e["path"]
                if (
                    not eligible(Path(e["path"]))
                    or p.resolve() != ROOT.resolve() / e["path"]
                ):
                    raise ValueError("Unsafe path")
                p.parent.mkdir(exist_ok=True, parents=True)
                with NamedTemporaryFile(dir=p.parent) as temp:
                    if zipped:
                        with zipped.open(e["path"]) as src:
                            copyfileobj(src, temp, 1024**2)
                    else:
                        copyfileobj(stream, temp, 1024**2)
                    temp.flush()
                    os.fsync(temp.fileno())
                    if temp.tell() != e["bytes"]:
                        raise ValueError("Restore length mismatch")
                    temp.seek(0)
                    if sha(temp) != e["sha256"]:
                        raise ValueError("Restore mismatch")
                    os.link(temp.name, p)
                print("Restored", e["path"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", action="store_true")
    mode.add_argument("--archive-replays", action="store_true")
    mode.add_argument("--purge", metavar="VERIFIED_ID")
    mode.add_argument("--restore", nargs=2, metavar=("ID", "PATH"))
    args = parser.parse_args()
    if ROOT.is_symlink() or STATE.is_symlink():
        raise ValueError("Unsafe root")
    STATE.mkdir(exist_ok=True)
    with (
        AzureCliCredential() as cred,
        ContainerClient(
            ACCOUNT,
            CONTAINER,
            credential=cred,
            max_single_get_size=4194304,
            max_single_put_size=4194304,
        ) as client,
    ):
        check_private_container(client)
        inventory = {b.name: b.etag for b in client.list_blobs(name_starts_with=PREFIX)}
        if args.archive or args.archive_replays:
            archive(client, inventory, args.archive_replays)
        if args.purge:
            purge(client, args.purge, inventory)
        if args.restore:
            restore(
                client, receipt(client, args.restore[0], inventory), args.restore[1]
            )
