import os
import requests

from azure.identity import ManagedIdentityCredential
from azure.storage.blob import BlobServiceClient, ContentSettings

url = os.environ["VIDEO_URL"]

credential = ManagedIdentityCredential(
    client_id=os.environ["AZURE_CLIENT_ID"]
)

service = BlobServiceClient(
    account_url=f"https://{os.environ['STORAGE_ACCOUNT']}.blob.core.windows.net",
    credential=credential,
)

blob = service.get_blob_client(
    container=os.environ["BLOB_CONTAINER"],
    blob="external_matches/vibuxer_z4ny0atm95s8/full_match.mp4",
)

print("Connecting to video source...", flush=True)

with requests.get(url, stream=True, timeout=(30, 180)) as response:
    response.raise_for_status()

    size = response.headers.get("Content-Length")
    if not size:
        raise RuntimeError("Source did not provide Content-Length")

    size = int(size)
    print(f"Source video size: {size} bytes", flush=True)

    response.raw.decode_content = True

    blob.upload_blob(
        response.raw,
        length=size,
        overwrite=False,
        max_concurrency=1,
        content_settings=ContentSettings(content_type="video/mp4"),
    )

actual = blob.get_blob_properties().size

if actual != size:
    raise RuntimeError(f"Size mismatch: {actual} != {size}")

print(f"UPLOAD VERIFIED: {actual} bytes", flush=True)
