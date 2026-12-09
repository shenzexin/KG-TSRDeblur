import hashlib
import json
from pathlib import Path


def test_released_checkpoints_match_recorded_hashes():
    root=Path(__file__).resolve().parents[1]/'weights'
    manifest=json.loads((root/'WEIGHTS.json').read_text())
    assert hashlib.sha256((root/'classes.json').read_bytes()).hexdigest()==manifest['classes_sha256']
    names=json.loads((root/'classes.json').read_text())
    assert len(names)==len(set(names))==20
    for record in manifest['weights'].values():
        path=root/record['path']
        assert path.parent==root
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
