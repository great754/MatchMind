"""Migrate outputs/world_model through the existing Azure artifact connection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.artifacts.azure_workflow import check_private_container, client_from_environment


ROOT = Path('outputs/world_model')
PREFIX = 'world_model'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def files(root):
    return sorted(path for path in root.rglob('*') if path.is_file() and not path.name.endswith('.tmp'))


def upload_create_only(client, blob, path):
    expected = path.stat().st_size
    try:
        remote = client.get_blob_client(blob)
        props = remote.get_blob_properties()
        if props.size != expected:
            raise RuntimeError(f'remote size conflict: {blob}')
        return 'existing'
    except Exception as error:
        if getattr(error, 'status_code', None) != 404:
            raise
    with path.open('rb') as stream:
        client.upload_blob(name=blob, data=stream, overwrite=False, validate_content=True)
    return 'uploaded'


def verify_remote(client, blob, path):
    remote = client.get_blob_client(blob)
    props = remote.get_blob_properties()
    if props.size != path.stat().st_size:
        return False
    value = hashlib.sha256()
    for chunk in remote.download_blob(max_concurrency=2).chunks():
        value.update(chunk)
    return value.hexdigest() == digest(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--manifest', type=Path, default=Path('outputs/world_model_azure_migration_manifest.json'))
    parser.add_argument('--delete-verified', action='store_true')
    args = parser.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    root = args.root.resolve()
    if not root.is_dir():
        raise SystemExit(f'missing world-model root: {root}')
    client, credential = client_from_environment()
    migrated = []
    try:
        check_private_container(client)
        for path in files(root):
            relative = path.relative_to(root).as_posix()
            blob = f'{PREFIX}/{relative}'
            item = {'local_path': str(path), 'blob_path': blob, 'bytes': path.stat().st_size, 'sha256': digest(path)}
            item['upload'] = upload_create_only(client, blob, path)
            item['verified'] = verify_remote(client, blob, path)
            if not item['verified']:
                raise RuntimeError(f'checksum verification failed: {blob}')
            migrated.append(item)
            if args.delete_verified:
                path.unlink()
        payload = {'schema_version': 'world-model-azure-migration-v1', 'root': str(root), 'prefix': PREFIX,
                   'files': migrated, 'total_files': len(migrated), 'total_bytes': sum(item['bytes'] for item in migrated),
                   'verified_files': sum(item['verified'] for item in migrated), 'deleted_local_files': bool(args.delete_verified)}
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile('w', dir=args.manifest.parent, delete=False) as temp:
            json.dump(payload, temp, indent=2)
            temporary = Path(temp.name)
        temporary.replace(args.manifest)
        print(json.dumps({k: payload[k] for k in ('total_files', 'total_bytes', 'verified_files', 'deleted_local_files')}))
    finally:
        credential.close()


if __name__ == '__main__':
    main()
