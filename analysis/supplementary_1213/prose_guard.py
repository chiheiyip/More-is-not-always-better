"""Tie a report's hand-written text to the tables it quotes."""
import hashlib
import json
import os
from pathlib import Path


def prose_checked(manifest,folder,names):
 """Stop a report whose text quotes numbers if its tables differ from those the text was checked against.

 The manifest beside the script holds the SHA-256 of each table. After reading the new tables and
 updating the prose, rerun with SUPP1213_RECORD_PROSE=1 to record them."""
 manifest=Path(manifest);now={n:hashlib.sha256((Path(folder)/n).read_bytes()).hexdigest() for n in names}
 if os.environ.get('SUPP1213_RECORD_PROSE')=='1':
  manifest.write_text(json.dumps(now,indent=1,sort_keys=True)+'\n',encoding='utf-8');return
 old=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {}
 changed=sorted(n for n in names if old.get(n)!=now[n])
 if changed:
  raise SystemExit(f"{manifest.stem}: the report text was checked against other versions of "+", ".join(changed)+
                   "; review the numbers in the prose, then rerun with SUPP1213_RECORD_PROSE=1")
