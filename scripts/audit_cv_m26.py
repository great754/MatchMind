"""Create a non-training M26 readiness report from completed human M25 reviews."""
import json
from pathlib import Path
from src.vision.temporal26.dataset import latest_human_rows, audit, split_by_match


def run(output=Path('outputs/m26/readiness.json')):
    rows=latest_human_rows(); result={'schema_version':'cv-m26-readiness-v1','human_label_audit':audit(rows),
        'training_status':'blocked_pending_cross_match_human_labels','promotion':'forbidden','serving_integration':'forbidden'}
    try:
        result['split']=split_by_match(rows)['metadata']; result['training_status']='eligible_for_experimental_match_split'
    except ValueError as error:
        result['blocker']=str(error)
    output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__ == '__main__': print(json.dumps(run(),indent=2))
