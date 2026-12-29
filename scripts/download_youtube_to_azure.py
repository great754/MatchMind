import os
import subprocess
from pathlib import Path

from azure.identity import ManagedIdentityCredential
from azure.storage.blob import BlobServiceClient

video_url = os.environ["VIDEO_URL"]
video_id = os.environ["VIDEO_ID"]

output_dir = Path("/tmp/youtube")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / f"{video_id}.mp4"

print("Downloading video in Azure...", flush=True)

subprocess.run(
    [
        "yt-dlp",
        "--no-playlist",
        "--format", "18",
        "--merge-output-format", "mp4",
        "--output", str(output_file),
        video_url,
    ],
    check=True,
)

if not output_file.exists():
    raise RuntimeError("Downloaded MP4 not found")

print(f"Downloaded {output_file.stat().st_size} bytes", flush=True)

credential = ManagedIdentityCredential(
    client_id=os.environ["AZURE_CLIENT_ID"]
)

service = BlobServiceClient(
    account_url=f"https://{os.environ['STORAGE_ACCOUNT']}.blob.core.windows.net",
    credential=credential,
)

blob_name = f"external_matches/{video_id}/full_match.mp4"

blob = service.get_blob_client(
    container=os.environ["BLOB_CONTAINER"],
    blob=blob_name,
)

print(f"Uploading to Azure: {blob_name}", flush=True)

with open(output_file, "rb") as file:
    blob.upload_blob(
        file,
        overwrite=False,
        max_concurrency=2,
        content_settings=__import__(
            "azure.storage.blob", fromlist=["ContentSettings"]
        ).ContentSettings(content_type="video/mp4"),
    )

expected = output_file.stat().st_size
actual = blob.get_blob_properties().size

if actual != expected:
    raise RuntimeError("Uploaded file size does not match")

print(f"UPLOAD VERIFIED: {actual} bytes", flush=True)
