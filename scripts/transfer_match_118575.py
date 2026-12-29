import os
import time
import requests

from azure.identity import ManagedIdentityCredential
from azure.storage.blob import BlobServiceClient
from huggingface_hub import HfApi, hf_hub_url

REPO = "atomscott/soccertrack-v2"

FILES = [
    "videos/118575/118575_panorama_1st_half.mp4",
    "videos/118575/118575_panorama_2nd_half.mp4",
    "gsr/118575/118575_1st.json",
    "gsr/118575/118575_2nd.json",
    "bas/118575/118575_12_class_events.json",
    "ball/118575_1st_ball.npz",
    "ball/118575_2nd_ball.npz",
]

token = os.environ["HF_TOKEN"]

credential = ManagedIdentityCredential(
    client_id=os.environ["AZURE_CLIENT_ID"]
)

service = BlobServiceClient(
    account_url=f"https://{os.environ['STORAGE_ACCOUNT']}.blob.core.windows.net",
    credential=credential,
)

container = service.get_container_client(os.environ["BLOB_CONTAINER"])

info = HfApi(token=token).repo_info(
    repo_id=REPO,
    repo_type="dataset",
    files_metadata=True,
)

sizes = {
    item.rfilename: item.size
    for item in info.siblings
}

for index, path in enumerate(FILES, 1):
    size = sizes[path]
    if size is None:
        raise RuntimeError(f"Missing source size: {path}")

    blob = container.get_blob_client(path)

    if blob.exists():
        existing = blob.get_blob_properties().size
        if existing == size:
            print(f"SKIP {path}: already uploaded", flush=True)
            continue
        raise RuntimeError(f"Existing blob has unexpected size: {path}")

    print(f"[{index}/{len(FILES)}] Uploading {path}", flush=True)

    url = hf_hub_url(REPO, path, repo_type="dataset")

    for attempt in range(1, 4):
        try:
            with requests.get(
                url,
                headers={"Authorization": f"Bearer {token}"},
                stream=True,
                timeout=(30, 180),
            ) as response:
                response.raise_for_status()
                response.raw.decode_content = True

                blob.upload_blob(
                    response.raw,
                    length=size,
                    overwrite=False,
                    max_concurrency=1,
                    connection_timeout=120,
                    read_timeout=180,
                )

            actual = blob.get_blob_properties().size
            if actual != size:
                raise RuntimeError(f"Size mismatch: {path}")

            print(f"VERIFIED {path}: {actual} bytes", flush=True)
            break

        except Exception as exc:
            print(f"Attempt {attempt} failed: {exc}", flush=True)
            if attempt == 3:
                raise
            time.sleep(10 * attempt)

print("TRANSFER COMPLETE: all seven files verified", flush=True)
