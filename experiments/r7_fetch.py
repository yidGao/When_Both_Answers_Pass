"""Fetch the public MultiNLI mismatched split, keeping only the five fields used here."""
import urllib.request,json,hashlib,time,concurrent.futures,sys
from pathlib import Path
from collections import Counter
base='https://datasets-server.huggingface.co/rows?dataset=nyu-mll%2Fmulti_nli&config=default&split=validation_mismatched&offset={}&length=100'
root=Path('tmp7')
root.mkdir(exist_ok=True)
def block(start):
    p=root/('%04d.json'%start)
    if p.exists():return json.loads(p.read_text(encoding='utf8'))
    for attempt in range(3):
        try:
            with urllib.request.urlopen(base.format(start),timeout=32) as res:raw=res.read()
            x=json.loads(raw)
            labels=next(c['type']['names'] for c in x['features'] if c['name']=='label')
            assert labels==['entailment','neutral','contradiction'],labels
            rows=[dict(row_idx=y['row_idx'],**{k:y['row'][k] for k in ['premise','hypothesis','label','pairID','genre']}) for y in x['rows']]
            assert [y['row_idx'] for y in rows]==list(range(start,min(start+100,x['num_rows_total'])))
            out=dict(offset=start,count=x['num_rows_total'],sha256=hashlib.sha256(raw).hexdigest(),rows=rows)
            p.write_text(json.dumps(out),encoding='utf8')
            return out
        except Exception as err:
            print('retry',start,str(err)[:100],flush=True)
            time.sleep(1+2*attempt)
    raise RuntimeError(start)
def run():
    total=block(0)['count']
    print('total',total,flush=True)
    # The experiment samples from the first 7,000 rows, covering all five genres.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        blocks=list(pool.map(block,range(0,7000,100)))
    rows=[r for b in blocks for r in b['rows']]
    assert len(rows)==7000 and total==9832
    raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows).encode()
    dest=Path('mnli_mismatch7.jsonl')
    dest.write_bytes(raw)
    meta=dict(url=base,sha256=hashlib.sha256(raw).hexdigest(),blocks=[{k:v for k,v in b.items() if k!='rows'} for b in blocks])
    Path('r7_sources.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(len(rows),Counter(r['genre'] for r in rows),meta['sha256'])
if __name__=='__main__':run()
