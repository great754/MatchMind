import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from scripts import archive_outputs_to_azure as archive


class MemoryClient:
    def __init__(self):
        self.blobs = {}
        self.uploads = 0

    def upload_blob(self, name, stream, **kwargs):
        assert kwargs["overwrite"] is False and name not in self.blobs
        self.blobs[name] = stream if isinstance(stream, bytes) else stream.read()
        self.uploads += 1

    def get_blob_client(self, name):
        self.etag = hashlib.sha256(self.blobs[name]).hexdigest()
        return self

    def get_blob_properties(self):
        return self

    def download_blob(self, name, **kwargs):
        assert self.inventory()[name] == kwargs["etag"]
        data = self.blobs[name]

        class Response:
            def readall(self):
                return data

            def readinto(self, stream):
                return stream.write(data)

            def chunks(self):
                yield data

        return Response()

    def inventory(self):
        return {k: hashlib.sha256(v).hexdigest() for k, v in self.blobs.items()}


class ArchiveTest(unittest.TestCase):
    def test_azure_listing_and_header_versions(self):
        self.assertTrue(archive.same_version("0x8DF", '"0x8DF"'))
        self.assertTrue(archive.same_version('"0x8DF"', "0x8DF"))
        for tag in (None, "", "0x8df", '""0x8DF""', 'W/"0x8DF"', '"0x8DE"'):
            self.assertFalse(archive.same_version(tag, '"0x8DF"'))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        state = self.root / ".verified-archive"
        state.mkdir()
        self.enterContext(patch.multiple(archive, ROOT=self.root, STATE=state))
        self.client = MemoryClient()
        self.file = self.root / "ml" / "old" / "example.bin"
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b"data")
        self.keep = self.root / "m31" / "review.json"
        self.keep.parent.mkdir()
        self.keep.write_bytes(b"review")

    def snapshot(self):
        archive.archive(self.client, self.client.inventory())
        return next(archive.STATE.glob("*.json")).stem

    def test_roundtrip_resume_and_create_only_restore(self):
        key = self.snapshot()
        self.snapshot()
        self.assertEqual(self.client.uploads, 2)
        inventory = self.client.inventory()
        payload = archive.receipt(self.client, key, inventory)
        archive.purge(self.client, key, inventory)
        self.assertTrue(self.keep.exists())
        self.assertFalse(self.file.exists())
        archive.restore(self.client, payload, "ml")
        self.assertEqual(self.file.read_bytes(), b"data")
        self.file.write_bytes(b"later")
        archive.restore(self.client, payload, "ml")
        self.assertEqual(self.file.read_bytes(), b"later")

    def test_changed_remote_or_local_blocks_removal(self):
        key = self.snapshot()
        inventory = self.client.inventory()
        blob = next(k for k in inventory if "/packs/" in k)
        with self.assertRaises(ValueError):
            archive.purge(self.client, key, {**inventory, blob: "changed"})
        self.assertTrue(self.file.exists())
        self.file.write_bytes(b"edit")
        with self.assertRaises(ValueError):
            archive.purge(self.client, key, inventory)
        self.assertEqual(self.file.read_bytes(), b"edit")

    def test_bad_pack_or_restore_is_never_published(self):
        entry = archive.fingerprint(self.file.relative_to(self.root))
        buf = io.BytesIO()
        with ZipFile(buf, "w") as z:
            z.writestr(entry["path"], b"diff")
        with self.assertRaises(ValueError):
            archive.verify_pack(buf, [entry])
        name = archive.PREFIX + "packs/bad.zip"
        self.client.blobs[name] = buf.getvalue()
        self.file.unlink()
        packet = {"blob": name, "etag": self.client.inventory()[name], "files": [entry]}
        with self.assertRaises(ValueError):
            archive.restore(self.client, {"objects": [packet]}, "ml")
        self.assertFalse(self.file.exists())

    def test_live_and_unsafe_inputs(self):
        for path in (
            "../x",
            "/x",
            "world_model/test",
            "m23/test",
            "t1/clean/source.mp4",
            f"t1/library/{archive.LONG}/fusion/0.gz",
            f"t1/library/{archive.LONG}_000000_hd/tracks.json",
        ):
            self.assertFalse(archive.eligible(Path(path)))
        for path in (
            "m31/examples",
            "ml/ball_m16/best.pt",
            "m32/model",
            "assistant_m18/identities",
        ):
            self.assertTrue(archive.preserve(Path(path)))
        link = self.root / "ml" / "alias"
        link.symlink_to(self.file)
        with self.assertRaises(ValueError):
            archive.local(link.relative_to(self.root))
