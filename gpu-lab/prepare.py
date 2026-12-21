"""Create the static browser payload from the frozen ModelForge export."""
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv)>1 else here.parent/'public'/'benchmark.json'
raw=source.read_bytes()
if hashlib.sha256(raw).hexdigest() != 'f199ad023c28d539e34e8a9f74c41fc00f18f40717147509160bd1cac6d5cca0':
    raise SystemExit('Unexpected input. Review the split before changing the pinned digest.')
data=json.loads(raw)
payload=bytes(v for row in data['vectors'] for v in row) + bytes(data['labels'])
for row in data['samples']:
    payload += bytes(row['pixels']+[row['actual'],row['predicted']])
assert len(payload)==1437*65+360*66
(here/'site'/'digits.bin').write_bytes(payload)
(here/'site'/'kernel.txt').write_bytes((here/'distances.cu').read_bytes())
