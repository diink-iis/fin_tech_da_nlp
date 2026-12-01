"""Download official PDFs and build reproducible, page-grounded JSONL data."""
import argparse
import hashlib
import json
import re
import tempfile
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen

import fitz

ROOT = Path(__file__).resolve().parents[2]
NORMALIZATION = 'nfkc-lines-v1'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def normalize(text):
    # Keep line boundaries, including table rows; offsets refer to this text.
    text = unicodedata.normalize('NFKC', text).replace('\u00ad', '')
    return '\n'.join(re.sub(r'[^\S\n]+', ' ', line).strip()
                     for line in text.splitlines()).strip()


def download(source, folder):
    path = folder / (source['doc_id'] + '.pdf')
    if not path.exists():
        request = Request(source['source_url'], headers={'User-Agent': 'Academic-NTSB-Corpus/1.0'})
        with urlopen(request, timeout=90) as response:
            raw = response.read(100_000_001)
        if len(raw) > 100_000_000 or not raw.startswith(b'%PDF-'):
            raise ValueError(f'Invalid PDF: {source["doc_id"]}')
        with fitz.open(stream=raw, filetype='pdf') as doc:
            if not len(doc):
                raise ValueError('Empty PDF')
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(raw)
        tmp.replace(path)
    return path


def extract(path, source):
    raw = path.read_bytes()
    pages = []
    with fitz.open(stream=raw, filetype='pdf') as doc:
        labels = doc.get_page_labels()
        for index, page in enumerate(doc, 1):
            pages.append(dict(doc_id=source['doc_id'], pdf_page=index,
                              printed_page=page.get_label() or None if labels else None,
                              text=normalize(page.get_text('text', sort=True)),
                              extraction_method='pymupdf_sorted_text'))
    meta = dict(source, sha256=digest(raw), pdf_page_count=len(pages))
    return meta, pages


HEADING = re.compile(r'^(?:\d+(?:\.\d+){0,4}\.?\s+[A-Z][^.!?]{2,100}|Executive Summary|Factual Information|Analysis|Conclusions|Findings|Probable Cause|Recommendations|Appendix [A-Z].*)$', re.I)


def windows(text, start, end, size, overlap):
    while start < end:
        stop = min(end, start + size)
        if stop < end:
            boundary = text.rfind(' ', start + size // 2, stop)
            if boundary > start:
                stop = boundary
        if text[start:stop].strip():
            yield start, stop
        if stop == end:
            break
        start = max(start + 1, stop - overlap)


def make_chunks(pages, size=900, overlap=150, parent_size=3600):
    if not 0 <= overlap < size <= parent_size:
        raise ValueError('Expected 0 <= overlap < size <= parent_size')
    children, parents = [], []
    current = {}
    for page in pages:
        doc_id, number, text = page['doc_id'], page['pdf_page'], page['text']
        section = current.get(doc_id, 'Front matter / unclassified')
        boundaries = [(0, section)]
        for match in re.finditer(r'^.+$', text, re.M):
            line = match.group().strip()
            if HEADING.fullmatch(line) and not re.search(r'\.{3,}', line):
                boundaries.append((match.start(), line))
                section = line
        current[doc_id] = section
        boundaries = sorted(dict(boundaries).items())
        for j, (start, heading) in enumerate(boundaries):
            end = boundaries[j+1][0] if j+1 < len(boundaries) else len(text)
            for a, b in windows(text, start, end, parent_size, 0):
                parent_id = f'{doc_id}:p{number}:s{a}-{b}'
                def record(cid, pid, left, right):
                    return dict(chunk_id=cid, doc_id=doc_id, section_path=[heading],
                                parent_id=pid, text=text[left:right], spans=[dict(doc_id=doc_id,
                                pdf_page=number, start_char=left, end_char=right)])
                parents.append(record(parent_id, None, a, b))
                for left, right in windows(text, a, b, size, overlap):
                    children.append(record(f'{doc_id}:p{number}:c{left}-{right}', parent_id, left, right))
    return children, parents


def validate(pages, children, parents):
    lookup = {(p['doc_id'], p['pdf_page']): p['text'] for p in pages}
    assert len(lookup) == len(pages), 'Duplicate page'
    parent_map = {p['chunk_id']: p for p in parents}
    ids = set()
    for row in parents + children:
        assert row['chunk_id'] not in ids, 'Duplicate chunk ID'
        ids.add(row['chunk_id'])
        span = row['spans'][0]
        text = lookup[span['doc_id'], span['pdf_page']]
        a, b = span['start_char'], span['end_char']
        assert 0 <= a < b <= len(text) and text[a:b] == row['text']
        if row['parent_id']:
            parent = parent_map[row['parent_id']]['spans'][0]
            assert parent['doc_id'] == span['doc_id'] and parent['pdf_page'] == span['pdf_page']
            assert parent['start_char'] <= a < b <= parent['end_char']


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True)+'\n' for row in rows), encoding='utf-8')


def build(data, sources_path, size=900, overlap=150, parent_size=3600):
    sources = json.loads(sources_path.read_text(encoding='utf-8'))
    if not 6 <= len(sources) <= 8 or len({s['doc_id'] for s in sources}) != len(sources):
        raise ValueError('Expected 6–8 distinct documents')
    if len({s['report_number'] for s in sources}) != len(sources):
        raise ValueError('Duplicate report number')
    pdfs = data / 'pdfs'
    pdfs.mkdir(parents=True, exist_ok=True)
    docs, pages, audit = [], [], []
    for source in sources:
        meta, extracted = extract(download(source, pdfs), source)
        docs.append(meta)
        pages.extend(extracted)
        n = len(extracted)
        sample = sorted({1, 1+(n-1)//4, 1+(n-1)//2, 1+3*(n-1)//4, n})
        for number in sample:
            audit.append(dict(doc_id=source['doc_id'], pdf_page=number, source_url=source['source_url']+f'#page={number}', review_status='pending', notes=''))
        print(source['doc_id'], n, 'pages')
    if len({d['sha256'] for d in docs}) != len(docs) or len(pages) <= 500:
        raise ValueError('Duplicate PDF or corpus <=500 pages')
    for doc in docs:
        own = [p for p in pages if p['doc_id'] == doc['doc_id']]
        if sum(len(p['text']) >= 100 for p in own) / len(own) < .5:
            raise ValueError(f'Low text coverage: {doc["doc_id"]}')
    children, parents = make_chunks(pages, size, overlap, parent_size)
    validate(pages, children, parents)
    version = 'sha256:' + digest(json.dumps([NORMALIZATION, fitz.VersionBind, docs], sort_keys=True).encode())
    manifest = dict(corpus_version=version, normalization=NORMALIZATION, pymupdf=fitz.VersionBind,
                    documents=docs, chunking=dict(size=size, overlap=overlap, parent_size=parent_size),
                    statistics=dict(pages=len(pages), children=len(children), parents=len(parents),
                                    empty_pages=sum(not p['text'] for p in pages), short_pages=[{'doc_id':p['doc_id'],'pdf_page':p['pdf_page']} for p in pages if len(p['text'])<100]))
    with tempfile.TemporaryDirectory(dir=data) as temp:
        folder = Path(temp)
        for name, rows in [('pages',pages),('chunks',children),('parents',parents),('corpus_audit',audit)]:
            write_jsonl(folder / (name+'.jsonl'), rows)
        (folder/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        for file in sorted(folder.iterdir(), key=lambda f: f.name == 'manifest.json'):
            if file.name == 'corpus_audit.jsonl' and (data/file.name).exists():
                old_manifest = data/'manifest.json'
                if old_manifest.exists() and json.loads(old_manifest.read_text()).get('corpus_version') == version:
                    continue
            file.replace(data/file.name)
    print(json.dumps(manifest['statistics'] | {'corpus_version':version}, ensure_ascii=False))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--sources', type=Path, default=ROOT/'data/corpus_sources.json')
    parser.add_argument('--size', type=int, default=900)
    parser.add_argument('--overlap', type=int, default=150)
    parser.add_argument('--parent-size', type=int, default=3600)
    args = parser.parse_args()
    build(args.data, args.sources, args.size, args.overlap, args.parent_size)


if __name__ == '__main__':
    main()
