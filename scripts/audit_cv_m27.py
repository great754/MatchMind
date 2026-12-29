"""Create ignored M27 human-label audit/export manifests; never train a model."""
import json
from pathlib import Path
from src.vision.dataset27 import assemble,audit,split_manifest


def run(root=Path('outputs/m27')):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);dataset=assemble();report=audit(dataset);split=split_manifest(dataset)
    export={'schema_version':'cv-m27-temporal-human-only-v1','rows':dataset['human_rows'],'unreviewed_recordings':dataset['unreviewed_recordings'],'unreviewed_m27_review_frames':dataset['unreviewed_m27_review_frames'],
            'policy':dataset['policy'],'split':split,'training_performed':False,'promotion':'forbidden'}
    (root/'audit_v1.json').write_text(json.dumps(report,indent=2)+'\n');(root/'temporal_human_only_v1.json').write_text(json.dumps(export,indent=2)+'\n');(root/'split_v1.json').write_text(json.dumps(split,indent=2)+'\n')
    return report,split


if __name__=='__main__':
    report,split=run();print(json.dumps({'audit':report,'split':split},indent=2))
