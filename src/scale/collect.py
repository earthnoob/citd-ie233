"""Resumable collection from pinned ManyTypes4Py complete JSON, no code execution."""
import argparse
import ast
from collections import Counter, deque
from contextlib import contextmanager
import multiprocessing
import signal
import threading
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen
import zlib

from src.data.audit_parameter_alignment import basic_type, identifier_key, function_arguments

CLASSES = ('bool','bytes','dict','float','int','str')
ARCHIVE = Path('data/raw/ManyTypes4PyDataset-v0.7.tar.gz')
PILOT = Path('data/interim/masking/input_manifest.jsonl')
SPEC = Path('data/raw/ManyTypes4PyDataset-v0.7/ManyTypes4PyDataset.spec')
RUN = Path('data/large_scale/v1')
MAX_SOURCE_BYTES = 512*1024
VERSION = 'complete-six-v1'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dumps(x):
    return json.dumps(x, ensure_ascii=False, separators=(',',':'))


def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.part'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n', encoding='utf-8'); tmp.replace(path)


@contextmanager
def connect(run):
    run = Path(run); run.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(run/'corpus.sqlite', timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript('''CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, repo TEXT, commit_sha TEXT, path TEXT, candidates TEXT, priority TEXT, status TEXT DEFAULT 'pending', detail TEXT DEFAULT '');
    CREATE INDEX IF NOT EXISTS job_status ON jobs(status,priority);
    CREATE TABLE IF NOT EXISTS samples(sample_id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id), repo_id TEXT, source_sha256 TEXT, function TEXT, target TEXT, label TEXT, graph BLOB, doc TEXT, snippet TEXT, num_nodes INT,num_edges INT, scope TEXT, graph_sha256 TEXT);
    CREATE INDEX IF NOT EXISTS sample_job ON samples(job_id);
    CREATE UNIQUE INDEX IF NOT EXISTS unique_source_target ON samples(source_sha256,function,target);
    CREATE TABLE IF NOT EXISTS pilot_hash(hash TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS pilot_repo(repo TEXT PRIMARY KEY);''')
    try:
        with db:
            yield db
    finally:
        db.close()


def values(items):
    if isinstance(items,list): return (x for x in items if isinstance(x,dict))
    if isinstance(items,dict): return (x for x in items.values() if isinstance(x,dict))
    return iter(())


def dataset_functions(record, parent=''):
    # Explicit containers only. Exact dotted identity; no suffix matching.
    for fn in values(record.get('funcs',[]) if 'funcs' in record else record.get('methods',[])):
        q = fn.get('q_name')
        if not isinstance(q,str) or not q: continue
        if parent and q.isidentifier(): q = parent+'.'+q
        if parent and q.rpartition('.')[0] != parent: continue
        if not all(s.isidentifier() for s in q.split('.')): continue
        yield q,fn
    for cls in values(record.get('classes',[])):
        q = cls.get('q_name') or cls.get('name')
        if not isinstance(q,str) or not q: continue
        if parent and q.isidentifier(): q = parent+'.'+q
        if parent and q.rpartition('.')[0] != parent: continue
        if not parent and '.' in q: continue
        if all(s.isidentifier() for s in q.split('.')):
            yield from dataset_functions(cls,q)


def candidate_functions(record):
    funcs = list(dataset_functions(record)); counts = Counter(q for q,_ in funcs)
    out = []
    for q, fn in funcs:
        p = fn.get('params'); occ = fn.get('params_occur')
        if counts[q] != 1 or not isinstance(p,dict) or not isinstance(occ,dict): continue
        if not all(isinstance(k,str) for k in p): continue
        if not any(basic_type(v) in CLASSES for v in p.values()): continue
        out.append({'q':q,'params':p,'occ':list(occ)})
    return out


def spec_index(path):
    result = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        parts=line.split()
        if len(parts)!=2: continue
        url,sha=parts
        if not re.fullmatch(r'https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/)?',url,re.I) or not re.fullmatch(r'[0-9a-fA-F]{40}',sha): continue
        repo=url.rstrip('/').removesuffix('.git')[len('https://github.com/'):].casefold()
        if repo in result and result[repo]!=sha: raise ValueError(f'Conflicting commit for {repo}')
        result[repo]=sha
    return result


def preflight(run=RUN, archive=ARCHIVE, pilot=PILOT, spec=SPEC):
    """Build file work index once. Raw count is an upper bound, not aligned data."""
    run,archive,pilot,spec=map(Path,(run,archive,pilot,spec))
    if not pilot.is_file(): raise FileNotFoundError('Keep the original 500-sample pilot input_manifest.jsonl for exclusion.')
    # archive hash streaming to avoid loading huge archive.
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    identity=dumps({'version':VERSION,'archive_sha256':h.hexdigest(),'pilot_sha256':digest(pilot.read_bytes()),'spec_sha256':digest(spec.read_bytes()),'classes':CLASSES,'max_source_bytes':MAX_SOURCE_BYTES,'max_nodes':2000})
    with connect(run) as db:
        old=db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
        if old and old[0]!=identity: raise ValueError('Run inputs changed; choose a NEW run directory.')
        if db.execute("SELECT 1 FROM meta WHERE key='indexed'").fetchone():
            return json.loads((run/'preflight.json').read_text())
        if db.execute('SELECT count(*) FROM samples').fetchone()[0]: raise ValueError('Cannot re-index nonempty corpus.')
        db.execute("INSERT OR REPLACE INTO meta VALUES('identity',?)",(identity,)); db.execute('DELETE FROM jobs'); db.execute('DELETE FROM pilot_hash'); db.execute('DELETE FROM pilot_repo')
        old_repos=set(); old_hashes=set()
        for line in pilot.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line); old_repos.add(r['repo_id'].casefold()); old_hashes.add(r['source_sha256'])
        if not old_repos or not old_hashes: raise ValueError('Pilot manifest is empty')
        db.executemany('INSERT INTO pilot_repo VALUES(?)',[(x,) for x in old_repos]); db.executemany('INSERT INTO pilot_hash VALUES(?)',[(x,) for x in old_hashes]); db.commit()
        commits=spec_index(spec); stats=Counter(); raw=Counter(); all_types=Counter(); scope=Counter(); examples=[]; repos=set()
        with tarfile.open(archive,'r|gz') as tar:
            for member in tar:
                p=PurePosixPath(member.name)
                if not member.isfile() or p.parent.name!='processed_projects_complete' or p.suffix!='.json': continue
                stats['project_json']+=1
                if member.size>128*1024*1024:
                    stats['oversized_json']+=1; continue
                try:
                    with tar.extractfile(member) as f: project=json.load(f)
                except (ValueError, OSError): stats['invalid_json']+=1; continue
                for repo,record in project.items():
                    for rec in record.get('src_files',{}).values():
                        for _,fn in dataset_functions(rec):
                            params=fn.get('params',{})
                            if isinstance(params,dict):
                                all_types.update(v.strip() for v in params.values() if isinstance(v,str) and v.strip())
                    if repo.casefold() in old_repos: stats['pilot_repos_excluded']+=1; continue
                    commit=commits.get(repo.casefold())
                    if commit is None: stats['missing_commit']+=1; continue
                    for path,rec in record.get('src_files',{}).items():
                        stats['files_scanned']+=1
                        funcs=candidate_functions(rec)
                        if not funcs: continue
                        jid=digest(dumps([repo.casefold(),commit,path]).encode())
                        cur=db.execute('INSERT OR IGNORE INTO jobs(id,repo,commit_sha,path,candidates,priority) VALUES(?,?,?,?,?,?)',(jid,repo,commit,path,dumps(funcs),digest(('42:'+jid).encode())))
                        if not cur.rowcount: stats['duplicate_job']+=1; continue
                        repos.add(repo.casefold()); stats['candidate_files']+=1
                        for fn in funcs:
                            for label in fn['params'].values():
                                t=basic_type(label)
                                if t in CLASSES: raw[t]+=1; scope['method' if '.' in fn['q'] else 'module']+=1
                            if len(examples)<12: examples.append({'repo':repo,'path':path,'q_name':fn['q'],'params':list(fn['params'])})
                if stats['project_json']%100==0:
                    db.commit(); print(f"Indexed {stats['project_json']} projects, {stats['candidate_files']} candidate files",flush=True)
        import csv
        with (run/'complete_raw_parameter_types.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f); w.writerow(['raw_type','count']); w.writerows(all_types.most_common())
        summary={**dict(stats),'raw_parameter_labels_recognized':sum(all_types.values()),'unique_raw_types':len(all_types),'candidate_labels_upper_bound':sum(raw.values()),'candidate_labels':dict(raw),'scope_counts':dict(scope),'candidate_repos':len(repos),'pilot_repos_excluded_count':len(old_repos),'examples':examples,'policy':json.loads(identity)}
        atomic_json(run/'preflight.json',summary)
        db.execute("INSERT OR REPLACE INTO meta VALUES('indexed','1')"); db.commit()
    return summary


def ast_functions(tree, prefix=''):
    # A duplicate class/function declaration is ambiguous and not guessed.
    names=Counter(n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)))
    for n in tree.body:
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and names[n.name]==1:
            q=prefix+n.name
            if isinstance(n,ast.ClassDef): yield from ast_functions(n,q+'.')
            else: yield q,n


def aligned(source, funcs, stats):
    tree=ast.parse(source,type_comments=True)
    index=dict(ast_functions(tree))
    for row in funcs:
        q=row['q']; fn=index.get(q)
        if fn is None: stats['function_identity_skipped']+=1; continue
        args=function_arguments(fn); src=[identifier_key(a.arg) for a in args]; ds=[identifier_key(k) for k in row['params']]
        if len(src)!=len(set(src)) or len(ds)!=len(set(ds)) or set(src)!=set(ds): stats['signature_skipped']+=1; continue
        labels={identifier_key(k):v for k,v in row['params'].items()}
        for arg in args:
            label=basic_type(labels[identifier_key(arg.arg)])
            if label not in CLASSES: continue
            if arg.arg not in row['occ']: stats['raw_identifier_skipped']+=1; continue
            if arg.annotation is None or basic_type(ast.unparse(arg.annotation))!=label:
                stats['annotation_mismatch']+=1; continue
            if fn.type_comment or arg.type_comment: stats['type_comment_skipped']+=1; continue
            stats['aligned']+=1
            yield q,arg.arg,label


def recover(repo,commit,path):
    # Same pinned raw source cache as the pilot, but bound file size.
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',repo) or any(p in {'.','..'} for p in repo.split('/')): raise ValueError('Invalid repo')
    if not re.fullmatch(r'[0-9a-fA-F]{40}',commit) or not path.startswith(f'repos/{repo}/'): raise ValueError('Invalid source identity')
    rel=PurePosixPath(path.removeprefix(f'repos/{repo}/'))
    if rel.is_absolute() or '..' in rel.parts or rel.suffix!='.py': raise ValueError('Invalid source path')
    dest=Path('data/raw/recovered_sources')/repo/commit/rel
    if dest.is_file():
        if dest.stat().st_size>MAX_SOURCE_BYTES: raise ValueError('Source exceeds size cap')
        return dest.read_bytes()
    url=f'https://raw.githubusercontent.com/{repo}/{commit}/{quote(str(rel))}'
    with urlopen(url,timeout=30) as response: data=response.read(MAX_SOURCE_BYTES+1)
    if len(data)>MAX_SOURCE_BYTES: raise ValueError('Source exceeds size cap')
    dest.parent.mkdir(parents=True,exist_ok=True); tmp=dest.with_suffix('.py.large.part'); tmp.write_bytes(data); tmp.replace(dest)
    return data


def worker(job):
    from .qualified import make_sample
    jid,repo,commit,path,funcs=job; stats=Counter(); errors=[]; results=[]
    try: source=recover(repo,commit,path)
    except HTTPError as e:
        return jid,('blocked' if e.code in (403,429) else 'failed' if e.code in (404,410) else 'retry'),[],{'http_error':e.code}
    except (URLError,TimeoutError,OSError) as e: return jid,'retry',[],{'error':str(e)[:300]}
    except ValueError as e: return jid,'failed',[],{'error':str(e)[:300]}
    sha=digest(source)
    try:
        for q,target,label in aligned(source,json.loads(funcs),stats):
            try:
                g,doc,snippet=make_sample(source,q,target,2000)
                raw=dumps(g).encode('utf-8'); sid=digest(dumps([repo,commit,path,q,target]).encode())
                results.append((sid,jid,repo.casefold(),sha,q,target,label,zlib.compress(raw,3),doc,snippet,len(g['nodes']),len(g['edges']),'method' if '.' in q else 'module',digest(raw)))
            except (ValueError, SyntaxError, RecursionError, NotImplementedError) as e:
                stats['sample_failed']+=1
                if len(errors)<5: errors.append(f'{q}::{target}: {type(e).__name__}: {str(e)[:200]}')
    except (SyntaxError,ValueError,RecursionError) as e: return jid,'failed',[],{'error':str(e)[:300]}
    return jid,'done',results,{'counts':dict(stats),'examples':errors}


def summary(run=RUN):
    with connect(run) as db:
        n=db.execute('SELECT count(*) FROM samples').fetchone()[0]
        out={'samples':n,'repositories':db.execute('SELECT count(DISTINCT repo_id) FROM samples').fetchone()[0], 'class_counts':dict(db.execute('SELECT label,count(*) FROM samples GROUP BY label')), 'scope_counts':dict(db.execute('SELECT scope,count(*) FROM samples GROUP BY scope')), 'jobs':dict(db.execute('SELECT status,count(*) FROM jobs GROUP BY status')), 'total_nodes':db.execute('SELECT coalesce(sum(num_nodes),0) FROM samples').fetchone()[0], 'total_edges':db.execute('SELECT coalesce(sum(num_edges),0) FROM samples').fetchone()[0]}
        stats=Counter()
        for (detail,) in db.execute("SELECT detail FROM jobs WHERE status='done'"):
            stats.update(json.loads(detail).get('counts',{}))
        out['extraction_counts']=dict(stats)
    sessions=Path(run)/'collection_sessions.jsonl'
    if sessions.exists(): out['last_session']=json.loads(sessions.read_text(encoding='utf-8').splitlines()[-1])
    atomic_json(Path(run)/'collection_summary.json',out); return out


def _init_worker():
    # The CLI owns cancellation. Notebook SIGINT is sent to the process group;
    # children must not independently interrupt source/graph writes.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


@contextmanager
def _stop_signals():
    """Request graceful stop outside SQLite transactions (main thread only)."""
    stopped = [False]
    def handler(signum, frame):
        stopped[0] = True
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, handler)
    try:
        yield stopped
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)


def _write_results(db, items, pilot_hashes):
    """Commit completed jobs independently; canonicalize exact duplicates.

    A unique graph key stays (source_sha256, function, target). For identical
    payloads, the smallest (priority, job_id) wins regardless of completion
    order, including across resume. Only duplicate provenance can change;
    graph, label and feature content are preserved. A conflicting payload is
    an integrity error, not an excuse to silently discard a different graph.
    """
    added = 0
    statuses = Counter()
    with db:
        for jid, status, rows, detail in items:
            if rows and rows[0][3] in pilot_hashes:
                status = 'pilot_duplicate'
                rows = []
            priority = None
            for row in rows:
                inserted = db.execute(
                    'INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) '
                    'ON CONFLICT(source_sha256,function,target) DO NOTHING', row
                ).rowcount
                added += inserted
                if inserted:
                    continue
                # Most rows insert normally; query provenance only on collision.
                existing = db.execute("""SELECT s.sample_id,s.job_id,s.label,
                    s.graph_sha256,s.doc,s.snippet,s.num_nodes,s.num_edges,s.scope,
                    j.priority,j.detail,j.status
                    FROM samples s JOIN jobs j ON j.id=s.job_id
                    WHERE s.source_sha256=? AND s.function=? AND s.target=?""",
                    (row[3],row[4],row[5])).fetchone()
                if existing is None:
                    raise RuntimeError(f'Duplicate sample not found: {row[0]}')
                old_sid, old_jid, label, graph_sha, doc, snippet, nn, ne, scope, old_priority, old_detail, old_status = existing
                if (label,graph_sha,doc,snippet,nn,ne,scope) != (row[6],row[13],row[8],row[9],row[10],row[11],row[12]):
                    raise RuntimeError(f'Conflicting exact-source graph payload: {old_sid} vs {row[0]}; inspect before resuming')
                if priority is None:
                    priority = db.execute('SELECT priority FROM jobs WHERE id=?',(jid,)).fetchone()[0]
                if (priority,jid) < (old_priority,old_jid):
                    if old_status != 'done':
                        raise RuntimeError(f'Duplicate owner is not done: {old_jid}')
                    # The payload is identical. Retain it, update only the
                    # sample ID and provenance, and transfer dedup accounting.
                    db.execute('UPDATE samples SET sample_id=?,job_id=?,repo_id=? WHERE sample_id=?',
                               (row[0],jid,row[2],old_sid))
                    previous = json.loads(old_detail or '{}')
                    c = previous.setdefault('counts',{})
                    c['dedup_skipped'] = c.get('dedup_skipped',0)+1
                    db.execute('UPDATE jobs SET detail=? WHERE id=?',(dumps(previous),old_jid))
                    c = detail.setdefault('counts',{})
                    c['dedup_provenance_replaced'] = c.get('dedup_provenance_replaced',0)+1
                else:
                    c = detail.setdefault('counts',{})
                    c['dedup_skipped'] = c.get('dedup_skipped',0)+1
            updated = db.execute("UPDATE jobs SET status=?,detail=? WHERE id=? AND status='pending'", (status, dumps(detail), jid)).rowcount
            if updated != 1:
                raise RuntimeError(f'Job is no longer pending: {jid}; refusing concurrent writes')
            statuses[status] += 1
    return added, statuses


def _run_queue(db, starting_n, pilot_hashes, *, goal, workers, max_jobs,
               in_flight, commit_files, commit_seconds, job_timeout,
               log_seconds, max_timeouts, stopped, worker_fn):
    """Bounded continuous scheduler. At most workers tasks actually submitted.

    The window bounds prefetched jobs, active jobs and staged transactions.
    Any completed result can be committed, even if an earlier job is slow.
    Exact-source duplicates use canonical priority at write time, so the final
    owner is independent of completion order. Pending jobs stay pending until
    their graph rows and status are committed together.
    """
    # Spawn avoids inheriting the parent's live SQLite connection and signals.
    ctx = multiprocessing.get_context('spawn')
    pool = None
    waiting = deque()  # prefetched but not submitted; remains pending on disk
    replay = deque()   # in-order jobs interrupted by pool recycling
    order = deque()    # IDs of outstanding submitted/replay jobs
    active = {}       # jid -> (job, AsyncResult, submitted_at)
    ready = {}        # newly completed results, staged on this poll
    staged = []
    cursor = None
    exhausted = False
    submitted = processed = timeouts = restarts = 0
    peak_window = peak_active = 0
    n = starting_n
    statuses = Counter()
    start = time.monotonic()
    next_log = start
    stage_start = None
    stop_reason = None

    def close_pool(terminate=False):
        nonlocal pool
        if pool is not None:
            if terminate:
                pool.terminate()
            else:
                pool.close()
            pool.join()
            pool = None

    def flush(force=False):
        nonlocal n, processed, stage_start
        while staged and (force or len(staged) >= commit_files or time.monotonic() - stage_start >= commit_seconds):
            size = min(commit_files, len(staged))
            chunk = staged[:size]
            added, counts = _write_results(db, chunk, pilot_hashes)
            n += added
            processed += size
            statuses.update(counts)
            del staged[:size]
            stage_start = time.monotonic() if staged else None

    def stage_ready():
        nonlocal stage_start, order
        if ready:
            if not staged:
                stage_start = time.monotonic()
            completed = set(ready)
            # Preserve submission order only among results already available.
            # Do NOT wait for unfinished jobs at the front of the deque.
            for jid in order:
                if jid in completed:
                    staged.append(ready.pop(jid))
            order = deque(jid for jid in order if jid not in completed)
            if ready:
                raise RuntimeError('Completed result missing from outstanding queue')
        flush()

    def poll():
        nonlocal stop_reason
        for jid, (job, result, _) in list(active.items()):
            if not result.ready():
                continue
            # Unexpected worker exceptions are not silently relabelled as data
            # errors. Fail loudly; uncommitted jobs can resume next session.
            item = result.get()
            if item[0] != jid or item[1] not in {'done', 'retry', 'blocked', 'failed'}:
                raise RuntimeError(f'Invalid worker response for {jid}')
            ready[jid] = item
            del active[jid]
            if item[1] == 'blocked' and stop_reason not in {'interrupted', 'rate_limit'}:
                stop_reason = 'rate_limit'
                print('HTTP 403/429: no new jobs will be submitted; draining active jobs.', flush=True)

    def refill():
        nonlocal cursor, exhausted
        # Keyset pagination, no growing OFFSET and no open cursor across writes.
        room = in_flight - len(order) - len(staged) - len(waiting)
        if max_jobs:
            room = min(room, max_jobs - submitted - len(waiting))
        if room <= 0 or exhausted or waiting:
            return
        if cursor is None:
            rows = db.execute("SELECT id,repo,commit_sha,path,candidates,priority FROM jobs WHERE status='pending' ORDER BY priority,id LIMIT ?", (room,)).fetchall()
        else:
            rows = db.execute("SELECT id,repo,commit_sha,path,candidates,priority FROM jobs WHERE status='pending' AND (priority,id)>(?,?) ORDER BY priority,id LIMIT ?", (*cursor, room)).fetchall()
        if rows:
            cursor = (rows[-1][-1], rows[-1][0])
            waiting.extend(row[:-1] for row in rows)
        if len(rows) < room:
            exhausted = True

    def submit_jobs():
        nonlocal pool, submitted, peak_active, peak_window
        if stop_reason or stopped[0]:
            return
        refill()
        while len(active) < workers and (replay or waiting) and not stopped[0]:
            if pool is None:
                pool = ctx.Pool(processes=workers, initializer=_init_worker)
            if replay:
                job = replay.popleft()
            else:
                job = waiting.popleft()
                order.append(job[0])
                submitted += 1
            active[job[0]] = (job, pool.apply_async(worker_fn, (job,)), time.monotonic())
        peak_active = max(peak_active, len(active))
        peak_window = max(peak_window, len(order) + len(staged) + len(waiting))

    def heartbeat(force=False):
        nonlocal next_log
        now = time.monotonic()
        if not force and now < next_log:
            return
        oldest = max(active.values(), key=lambda v: now-v[2], default=None)
        slow = f' oldest={now-oldest[2]:.1f}s job={oldest[0][0][:12]} path={oldest[0][3][:120]!r}' if oldest else ''
        elapsed = max(now-start, 1e-9)
        print(f'files={processed} valid_samples={n} graphs/s={(n-starting_n)/elapsed:.2f} '
              f'active={len(active)}/{workers} ready={len(ready)} staged={len(staged)} queued={len(waiting)+len(replay)} '
              f'timeouts={timeouts} elapsed_s={elapsed:.1f}{slow}', flush=True)
        next_log = now + log_seconds

    try:
        while True:
            poll()
            stage_ready()
            if stopped[0]:
                stop_reason = 'interrupted'
                # Commit all results already received. Unfinished jobs remain
                # pending and can resume without redoing committed jobs.
                flush(force=True)
                close_pool(terminate=True)
                break
            if n >= goal and stop_reason is None:
                stop_reason = 'goal_reached'
            if stop_reason:
                waiting.clear()
            now = time.monotonic()
            expired = [jid for jid, (_, result, sent) in active.items()
                       if now-sent >= job_timeout and not result.ready()]
            if expired:
                # A Pool cannot cancel a single running function. Recycle the
                # whole pool, then replay other unfinished jobs without changing
                # their status, priority, or unique submission count.
                for jid in expired:
                    job, _, sent = active.pop(jid)
                    ready[jid] = (jid, 'retry', [], {'error':'worker wall-clock timeout', 'timeout_seconds':job_timeout})
                    timeouts += 1
                    print(f'WATCHDOG: {jid[:12]} {job[3][:160]!r} after {now-sent:.1f}s; saved as retry when committed.', flush=True)
                # Capture all responses already available before recycling.
                poll()
                unfinished = {jid: item[0] for jid, item in active.items()}
                close_pool(terminate=True)
                active.clear()
                restarts += 1
                if timeouts >= max_timeouts and not stop_reason:
                    stop_reason = 'watchdog_limit'
                    print('Watchdog limit reached; stop and inspect retry jobs before resuming.', flush=True)
                # Never send new requests after rate limit or cancellation. An
                # aborted job stays pending; later completed jobs can still
                # be committed.
                if stop_reason:
                    dropped = set(unfinished) | {job[0] for job in replay}
                    order = deque(jid for jid in order if jid not in dropped)
                    replay.clear()
                    waiting.clear()
                else:
                    old_replay = {job[0]:job for job in replay}
                    old_replay.update(unfinished)
                    replay = deque(old_replay[jid] for jid in order if jid in old_replay)
                stage_ready()
            if stop_reason and replay:
                dropped = {job[0] for job in replay}
                order = deque(jid for jid in order if jid not in dropped)
                replay.clear()
                stage_ready()
            # Flush a full window to free slots even before the timer.
            if len(order) + len(staged) + len(waiting) >= in_flight and staged:
                flush(force=True)
            if n >= goal and stop_reason is None:
                stop_reason = 'goal_reached'
                waiting.clear()
            submit_jobs()
            heartbeat()
            if not active and not replay and not order:
                flush(force=True)
                if stop_reason:
                    break
                if n >= goal:
                    stop_reason = 'goal_reached'
                    break
                if max_jobs and submitted >= max_jobs:
                    stop_reason = 'max_jobs'
                    break
                if exhausted and not waiting:
                    stop_reason = 'no_pending_jobs'
                    break
                # A forced commit can free space in a previously full window.
                # Immediately refill on the next loop.
            time.sleep(0.05 if active else 0.01)
        heartbeat(force=True)
    except BaseException:
        close_pool(terminate=True)
        raise
    finally:
        close_pool(terminate=bool(active))
    return n, {'files_processed':processed, 'files_submitted':submitted,
               'new_valid_samples':n-starting_n, 'job_status_counts':dict(statuses),
               'timeouts':timeouts, 'pool_restarts':restarts, 'peak_active':peak_active,
               'peak_window':peak_window, 'stop_reason':stop_reason}


def collect(run=RUN, goal=60000, workers=4, max_jobs=0, retry=False, *,
            in_flight=None, commit_files=None, commit_seconds=2.0,
            job_timeout=180.0, log_seconds=10.0, cache_mib=256,
            max_timeouts=3, worker_fn=None):
    """Resume the same v1 database; no schema or graph policy changes."""
    if not 1 <= workers <= 32 or goal < 1 or max_jobs < 0:
        raise ValueError('Invalid limits: workers must be 1..32')
    if in_flight is None:
        in_flight = min(4*workers, 128)
    if commit_files is None:
        commit_files = min(16, in_flight)
    if not workers <= in_flight <= 256 or not 1 <= commit_files <= in_flight:
        raise ValueError('Require workers <= in_flight <= 256 and 1 <= commit_files <= in_flight')
    if commit_seconds <= 0 or job_timeout <= 0 or log_seconds <= 0 or not 1 <= cache_mib <= 1024 or max_timeouts < 1:
        raise ValueError('Invalid scheduler, cache or watchdog limits')
    if worker_fn is None:
        # Fail loudly before launching a pool if graph dependencies are missing.
        from .qualified import make_sample
        worker_fn = worker
    start = time.monotonic()
    with _stop_signals() as stopped, connect(run) as db:
        if not db.execute("SELECT 1 FROM meta WHERE key='indexed'").fetchone():
            raise ValueError('Run preflight first')
        if (Path(run)/'frozen.json').exists():
            raise ValueError('Corpus is frozen; choose new run to change data')
        db.execute(f'PRAGMA cache_size={-1024*cache_mib}')
        db.execute('PRAGMA synchronous=FULL')  # do not trade durability for speed
        if retry:
            db.execute("UPDATE jobs SET status='pending' WHERE status IN ('retry','blocked')")
            db.commit()
        pilot_hashes = {x[0] for x in db.execute('SELECT hash FROM pilot_hash')}
        starting_n = db.execute('SELECT count(*) FROM samples').fetchone()[0]
        print(f'Collector v1 scheduler v3: workers={workers} window={in_flight} commit_files={commit_files} '
              f'commit_seconds={commit_seconds} job_timeout={job_timeout}s cache={cache_mib}MiB '
              f'initial_graphs={starting_n}', flush=True)
        n, session = _run_queue(db, starting_n, pilot_hashes, goal=goal, workers=workers,
                                max_jobs=max_jobs, in_flight=in_flight, commit_files=commit_files,
                                commit_seconds=commit_seconds, job_timeout=job_timeout,
                                log_seconds=log_seconds, max_timeouts=max_timeouts,
                                stopped=stopped, worker_fn=worker_fn)
    elapsed = time.monotonic()-start
    session.update(elapsed_seconds=round(elapsed,2), valid_samples_per_second=round((n-starting_n)/max(elapsed,1e-9),3),
                   scheduler='continuous-completion-v3', workers=workers, in_flight=in_flight,
                   commit_files=commit_files, commit_seconds=commit_seconds, job_timeout=job_timeout,
                   log_seconds=log_seconds, cache_mib=cache_mib, max_timeouts=max_timeouts)
    with (Path(run)/'collection_sessions.jsonl').open('a',encoding='utf-8') as f:
        f.write(dumps(session)+'\n')
    out = summary(run)
    print(json.dumps({'session':session,**out},indent=2),flush=True)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['preflight','collect','summary'])
    p.add_argument('--run',type=Path,default=RUN)
    p.add_argument('--goal',type=int,default=60000)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--max-jobs',type=int,default=0)
    p.add_argument('--retry',action='store_true')
    p.add_argument('--in-flight',type=int,default=None)
    p.add_argument('--commit-files',type=int,default=None)
    p.add_argument('--commit-seconds',type=float,default=2.0)
    p.add_argument('--job-timeout',type=float,default=180.0)
    p.add_argument('--log-seconds',type=float,default=10.0)
    p.add_argument('--cache-mib',type=int,default=256)
    p.add_argument('--max-timeouts',type=int,default=3)
    a=p.parse_args()
    # Linux advisory lock: prevent two CLI collectors writing the same corpus.
    import fcntl
    a.run.mkdir(parents=True,exist_ok=True)
    with (a.run/'collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=='preflight':
            print(json.dumps(preflight(a.run),indent=2))
        elif a.action=='collect':
            window=a.in_flight if a.in_flight is not None else min(4*a.workers,128)
            commit_files=a.commit_files if a.commit_files is not None else min(16,window)
            out=collect(a.run,a.goal,a.workers,a.max_jobs,a.retry,
                        in_flight=window,commit_files=commit_files,commit_seconds=a.commit_seconds,
                        job_timeout=a.job_timeout,log_seconds=a.log_seconds,cache_mib=a.cache_mib,
                        max_timeouts=a.max_timeouts)
            if out.get('last_session',{}).get('stop_reason')=='interrupted':
                raise SystemExit(130)
        else:
            print(json.dumps(summary(a.run),indent=2))


if __name__=='__main__': main()
