"""Fetch the four pinned upstream files and validate their Git blob IDs and published tree."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import urllib.request
HERE = Path(__file__).resolve().parent
COMMIT = "8907e6671bfbfc92303b5f79c4b5e6ce47cdef57"

def one_weight(f):
    name=f['name']
    assert name in {f'v_48_{n}.pt' for n in ('002','010','020','030')}
    path=HERE/'weights'/name
    if path.exists():
        data=path.read_bytes()
    else:
        url=f'https://raw.githubusercontent.com/dauparas/ProteinMPNN/{COMMIT}/vanilla_model_weights/{name}'
        data=urllib.request.urlopen(url,timeout=60).read()
    assert len(data)==f['size']
    git_hash=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    assert git_hash==f['sha'],(name,git_hash,f['sha'])
    path.write_bytes(data)
    return dict(name=name,upstream_commit=COMMIT,git_blob_sha1=git_hash,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))

if __name__=='__main__':
    (HERE/'weights').mkdir(exist_ok=True)
    manifest=json.loads((HERE/'upstream_files.json').read_text())
    with ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(one_weight,manifest))
    (HERE/'checksums.json').write_text(json.dumps(rows,indent=2)+'\n')
