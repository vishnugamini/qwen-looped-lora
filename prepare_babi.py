"""Download existing bAbI QA3 and split by story, never by individual question."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile
import requests

URL = 'https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz'

def parse(text):
    rows, facts, story = [], [], -1
    for line in text.splitlines():
        number, content = line.split(' ', 1)
        if number == '1':
            facts = []
            story += 1
        if '\t' in content:
            question, answer, supporting = content.split('\t')
            rows.append(dict(story_id=story, context='\n'.join(facts),
                             question=question, answer=answer))
        else:
            facts.append(content)
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('data'))
    parser.add_argument('--archive', type=Path, default=Path('downloads/babi.tar.gz'))
    args = parser.parse_args()
    DATA = args.out
    if any((DATA / f'{name}.jsonl').exists() for name in ['train', 'valid', 'test']):
        parser.error('Output already contains a split. Choose a new directory.')
    DATA.mkdir(parents=True, exist_ok=True)
    archive = args.archive
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        archive.write_bytes(r.content)
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    expected = '84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c'
    if actual != expected:
        raise ValueError(f'Archive checksum mismatch: {actual}')
    with tarfile.open(fileobj=io.BytesIO(archive.read_bytes())) as tar:
        def read(split):
            member = next(m for m in tar.getmembers() if
                          m.name.endswith(f'/en-10k/qa3_three-supporting-facts_{split}.txt'))
            return parse(tar.extractfile(member).read().decode())
        train, test = read('train'), read('test')
    ids = sorted({x['story_id'] for x in train})
    random.Random(42).shuffle(ids)
    valid_ids = set(ids[:max(1, len(ids)//10)])
    splits = {'train':[x for x in train if x['story_id'] not in valid_ids],
              'valid':[x for x in train if x['story_id'] in valid_ids], 'test':test}
    for name, rows in splits.items():
        (DATA / f'{name}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    manifest = {'source': URL, 'dataset':'bAbI en-10k QA3', 'seed':42,
                'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
                'counts':{k:len(v) for k,v in splits.items()},
                'split_policy':'10% of official training stories reserved for validation; official test untouched',
                'files':{k:hashlib.sha256((DATA/f'{k}.jsonl').read_bytes()).hexdigest() for k in splits}}
    (DATA/'manifest.json').write_text(json.dumps(manifest, indent=2))
    assert not ({x['story_id'] for x in splits['train']} & valid_ids)
    print(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    main()
