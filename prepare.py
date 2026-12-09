"""Prepare only two fixed tasks and/or the four tokenizer files. No model API calls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from core.data import prepare_data
from task import SPECS, load_task

TOKENIZER_REV = '6e218df9c23850fe143662112737b1fcb62ee880'


def tokenizer():
    directory = Path('work/qwen38-27b-tokenizer')
    expected = json.loads(Path('archive/config.json').read_text())['tokenizer_files']
    def hashes(path):
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.is_file()}
    directory.parent.mkdir(exist_ok=True)
    if not directory.exists():
        with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            stage = Path(tmp)/'tokenizer'; stage.mkdir()
            for name in expected:
                url = f'https://modelscope.cn/models/Qwen/Qwen3.8-27B/resolve/{TOKENIZER_REV}/{name}'
                with urlopen(url,timeout=90) as src, (stage/name).open('xb') as dst:
                    shutil.copyfileobj(src,dst)
            if hashes(stage)!=expected: raise ValueError('tokenizer download hash mismatch')
            stage.rename(directory)
    if hashes(directory)!=expected: raise ValueError('tokenizer file hash mismatch')
    print('verified:', directory)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('part',choices=['train','eval','tokenizer','all'])
    p.add_argument('--cache',type=Path,default=Path('work/cache'))
    a=p.parse_args()
    for split,spec in SPECS.items():
        if a.part in (split,'all'):
            prepare_data(a.cache,Path('work')/split,f'{spec.year}-08-01',f'{spec.year}-12-07',workers=4)
            load_task(split)
            print('verified:',split, spec.market_sha256)
    if a.part in ('tokenizer','all'): tokenizer()
