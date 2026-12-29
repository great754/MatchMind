"""Register the long Azure recording in the local CV catalog as processing."""
from pathlib import Path
import json

source = json.loads(Path("configs/training/cv_m25_sources.json").read_text())["sources"]["tottenham_arsenal_long"]
path = Path("outputs/t1/library/index.json")
items = json.loads(path.read_text())
if not any(item["id"] == "tottenham_arsenal_long" for item in items):
    items.append({"id": "tottenham_arsenal_long", "group": "Full match", "width": source["width"], "height": source["height"], "fps": source["fps"], "frames": source["frames"], "sha256": source["sha256"]})
    path.write_text(json.dumps(items))
Path("outputs/t1/library/tottenham_arsenal_long").mkdir(exist_ok=True)
Path("outputs/t1/library/tottenham_arsenal_long/progress.json").write_text(json.dumps({"state": "processing", "recording_id": "tottenham_arsenal_long"}))
