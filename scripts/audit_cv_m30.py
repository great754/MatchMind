"""M30 duplicate and temporal-leakage audit over every eligible human row."""
from __future__ import annotations
import json
from pathlib import Path
from scripts.train_cv_m29_preliminary import load_rows, split_rows


def run(output=Path('outputs/m30/data_audit_v1.json')):
    source,rows=load_rows();train,val,split=split_rows(rows); hashes=[row['image_sha256'] for row in rows]
    exact=len(hashes)-len(set(hashes)); source_frames=[(row['recording_id'],row['frame']) for row in rows]
    repeated_source_frames=len(source_frames)-len(set(source_frames))
    train_windows={(r['recording_id'],entry['frame']) for r in train for entry in r['temporal_context']};val_windows={(r['recording_id'],entry['frame']) for r in val for entry in r['temporal_context']}
    result={'schema_version':'cv-m30-data-audit-v1','eligible_human_rows':len(rows),'gemini_labels':0,'exact_duplicate_images':exact,'exact_duplicate_recording_frames':repeated_source_frames,
            'near_duplicate_policy':'Adjacent or same-source frames are retained only within one partition; validation uses complete clip IDs. No perceptual-image deduplication is asserted because visual similarity is not identity.',
            'train_rows':len(train),'validation_rows':len(val),'split':split,'shared_temporal_input_frames':len(train_windows&val_windows),
            'match_identity_audit':{'identified_original_match_groups':source.get('split',{}).get('identified_match_groups',[]),'status':'only Tottenham–Arsenal is independently identified; validation is preliminary clip-disjoint, not independent generalization'},
            'passed':exact==0 and repeated_source_frames==0 and not(train_windows&val_windows)}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':print(json.dumps(run(),indent=2))
