"""Voice Arena Dictation Bench (public set) for local GGUF speech models.

Methodology and results: docs/asr-benchmarks.md.

  python3 dictation_bench.py prep  WORK                  download the public set (pinned) into WORK, write 16 kHz WAVs
  python3 dictation_bench.py run   WORK NAME MODEL.gguf  transcribe every clip with transcribe-cli (automatic language)
  python3 dictation_bench.py proxy WORK NAME...          judge-free WER against spoken and intended text
  python3 dictation_bench.py shard WORK N NAME...        write N blind judge shards of drafts that are not already exact
  python3 dictation_bench.py score WORK NAME...          ZER and AMEND from WORK/judge/fixed-*.jsonl

Judging: give each WORK/judge/shard-K.jsonl to an LLM judge with WORK/judge/instructions.txt (amend-va's v1 prompt)
and write WORK/judge/fixed-K.jsonl lines {"key", "fixed"}. `amend` from amend-va does the same through OpenRouter.

Needs: pip install amend-va==0.2.1 datasets jiwer numpy pyarrow soundfile soxr huggingface_hub.
TRANSCRIBE_CLI names the transcribe-cli binary (default: transcribe-cli on PATH).
Hypotheses, references and judge output stay in WORK; the score commands print counts only.
"""
import hashlib, io, json, os, re, subprocess, sys, unicodedata
from pathlib import Path

import jiwer
import numpy as np

REPO, REVISION = 'VoiceArena/Dictation_Dataset', 'ab671bb28d33defac2955fda2a588e75599a368b'


def load(work):
    return json.loads((work / 'refs.json').read_text())


def hyps(work, name):
    return [json.loads(line) for line in open(work / 'hyp' / f'{name}.jsonl')]


def prep(work):
    import pyarrow.parquet as pq, soundfile as sf, soxr
    from huggingface_hub import snapshot_download
    data = Path(snapshot_download(REPO, repo_type='dataset', revision=REVISION, local_dir=work / 'data'))
    rows = pq.read_table(next(data.rglob('*.parquet'))).to_pylist()
    (work / 'wav').mkdir(exist_ok=True)
    refs = []
    for r in rows:
        x, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32', always_2d=True)
        sf.write(work / 'wav' / f"{r['id']}.wav", soxr.resample(x.mean(1), sr, 16000, quality='HQ'), 16000,
                 subtype='PCM_16')
        refs.append(dict(id=r['id'], spoken=r['spoken_text'], intended=r['intended_text'], speaker=r['speaker_id']))
    (work / 'refs.json').write_text(json.dumps(refs, ensure_ascii=False))
    print('clips', len(refs))


def run(work, name, model):
    files = [str(work / 'wav' / f"{r['id']}.wav") for r in load(work)]
    listing = work / f'{name}.list'
    listing.write_text('\n'.join(files) + '\n')
    p = subprocess.run([os.environ.get('TRANSCRIBE_CLI', 'transcribe-cli'), '-q', '-m', model, '--batch', str(listing),
                        '--batch-jsonl', '--timestamps', 'none', '--backend', 'metal'],
                       capture_output=True, text=True, check=True)
    listing.unlink()
    recs = [json.loads(s) for s in p.stdout.splitlines() if s.startswith('{')]
    recs = [r for r in recs if r.get('type') != 'batch_header']
    assert [r['file'] for r in recs] == files
    (work / 'hyp').mkdir(exist_ok=True)
    with open(work / 'hyp' / f'{name}.jsonl', 'w') as f:
        for ref, r in zip(load(work), recs):
            f.write(json.dumps(dict(id=ref['id'], text=r.get('text', ''), error=r.get('error')), ensure_ascii=False) + '\n')
    print(name, 'clips', len(recs))


def speaker_ci(values, weights, speakers, reps=10000, seed=7):
    """95% interval of sum(values)/sum(weights) over speaker resamples."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(speakers == s) for s in np.unique(speakers)]
    draws = []
    for _ in range(reps):
        idx = np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
        draws.append(100 * values[idx].sum() / weights[idx].sum())
    return [round(float(np.percentile(draws, q)), 3) for q in (2.5, 97.5)]


def words(t):
    t = unicodedata.normalize('NFKC', t or '').lower()
    t = re.sub(r"[^\w\s'@./:-]", ' ', t)
    return re.sub(r'\s+', ' ', re.sub(r"(?<!\w)[.:/-]|[.:/-](?!\w)", ' ', t)).strip()


def proxy(work, names):
    refs = load(work)
    spk = np.asarray([r['speaker'] for r in refs])
    for name in names:
        h = hyps(work, name)
        row = dict(clips=len(h), empty=sum(not words(x['text']) for x in h), errors=sum(bool(x['error']) for x in h),
                   loops=sum(len(words(x['text']).split()) > 1.5 * len(words(r['spoken']).split()) + 3
                             for r, x in zip(refs, h)))
        for which in ('spoken', 'intended'):
            e, n = [], []
            for r, x in zip(refs, h):
                o = jiwer.process_words(words(r[which]), words(x['text']) or 'x')
                e.append(o.substitutions + o.deletions + o.insertions); n.append(len(words(r[which]).split()))
            e, n = np.asarray(e), np.asarray(n)
            row[f'wer_{which}'] = round(100 * e.sum() / n.sum(), 2)
            row[f'wer_{which}_ci'] = speaker_ci(e, n, spk)
        print(name, json.dumps(row))


def key(ref, draft):
    return hashlib.sha1(json.dumps([ref['spoken'], ref['intended'], draft]).encode()).hexdigest()[:16]


def shard(work, n, names):
    from amend.prompts import BASE, LENIENT
    from amend.metric import normalize
    judge = work / 'judge'; judge.mkdir(exist_ok=True)
    (judge / 'instructions.txt').write_text(BASE.format(lenient=LENIENT, spoken='<spoken>\n{spoken}\n</spoken>\n\n',
                                                        intended='{intended}', draft='{draft}'))
    todo = {}
    for name in names:
        for r, x in zip(load(work), hyps(work, name)):
            if normalize(x['text']) != normalize(r['intended']):
                todo[key(r, x['text'])] = dict(key=key(r, x['text']), spoken=r['spoken'], intended=r['intended'],
                                               draft=x['text'])
    keys = sorted(todo)
    for k in range(n):
        with open(judge / f'shard-{k}.jsonl', 'w') as f:
            for kk in keys[k::n]:
                f.write(json.dumps(todo[kk], ensure_ascii=False) + '\n')
    print('drafts to judge', len(keys))


def score(work, names):
    from amend.metric import normalize, char_edits
    fixed = {}
    for p in (work / 'judge').glob('fixed-*.jsonl'):
        for line in open(p):
            r = json.loads(line); fixed[r['key']] = r['fixed']
    refs = load(work)
    spk = np.asarray([r['speaker'] for r in refs])
    for name in names:
        e, c = [], []
        for r, x in zip(refs, hyps(work, name)):
            # A draft that already normalises to the intended text needs no edit; it is not sent to the judge.
            f = x['text'] if normalize(x['text']) == normalize(r['intended']) else fixed[key(r, x['text'])]
            a, b = char_edits(x['text'], f); e.append(a); c.append(b)
        e, c = np.asarray(e), np.asarray(c)
        z = (e == 0).astype(float)
        print(name, json.dumps(dict(clips=len(e), zer=round(100 * z.mean(), 2), zer_ci=speaker_ci(z, np.ones_like(z), spk),
                                    amend=round(100 * e.sum() / c.sum(), 3), amend_ci=speaker_ci(e, c, spk))))


if __name__ == '__main__':
    cmd, work, rest = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    work.mkdir(parents=True, exist_ok=True)
    {'prep': lambda: prep(work), 'run': lambda: run(work, *rest), 'proxy': lambda: proxy(work, rest),
     'shard': lambda: shard(work, int(rest[0]), rest[1:]), 'score': lambda: score(work, rest)}[cmd]()
