"""Portable manifest loading. No participant mapping or data are distributed."""
from pathlib import Path
import hashlib, json, re

def load_manifest(path, data_root):
    path=Path(path).resolve(); data_root=Path(data_root).resolve()
    obj=json.loads(path.read_text(encoding='utf-8-sig'))
    rows=obj if isinstance(obj,list) else obj['sessions']
    selected=[]; seen=set()
    for original in rows:
        if not original.get('include', True): continue
        row=dict(original)
        # Internal historical field names are retained for numerical parity.
        row['patient']=str(row.get('participant_id',row.get('patient','')))
        row['day']=int(row.get('session_id',row.get('day',0)))
        assert re.fullmatch(r'[A-Za-z0-9_-]+',row['patient']), 'Use a non-identifying participant code'
        assert row['day']>0, 'session_id must be a positive ordinal, not a name'
        key=(row['patient'],row['day']); assert key not in seen, 'Duplicate session'
        seen.add(key)
        for field in ('train_path','rehab_path'):
            p=Path(row[field]); p=p if p.is_absolute() else data_root/p
            row[field]=str(p.resolve())
        selected.append(row)
    assert selected, 'No included sessions'
    return selected

def row_hash(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
