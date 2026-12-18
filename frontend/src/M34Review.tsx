import {useEffect, useRef, useState} from 'react';
import type {PointerEvent, ReactNode} from 'react';

type Box = [number, number, number, number];
type Point = [number, number];
type Visibility = 'visible' | 'absent' | 'uncertain';
type Assistance = 'manual' | 'model' | 'interpolation';
type Label = {frame: number; state: Visibility; box: Box | null; assistance: Assistance};
type Candidate = {id: string; bbox: Box; score: number; reason: string; gate_squared: number | null};
type Sequence = {
  id: string; recording: string; start: number; count: number; partition: string; focus: string;
  width: number; height: number; fps: number; source_sha256: string; reviewed: number;
  source_range: [number, number]; match: string | null;
};
type Queue = {sequences: Sequence[]; models: string[]};
type Review = {labels: Record<number, Label>; suggestions: Candidate[][] | null};
type Trace = {state: string; center: Point | null; selected: string | null; candidates: Candidate[]};
type Method = {tp: number; fp: number; fn: number; precision: number | null; recall: number | null; f1: number | null; mean_center_error_px: number | null};
type Metrics = {
  scorable: number; visible: number; top1_recall: number | null; top5_recall: number | null;
  methods: Record<string, Method>; correct_track_coverage: number | null; correct_inferred_frames: number;
  longest_visible_lost_frames: number; reacquisition_delays_visible_frames: number[];
  wrong_associations: number; oracle_classes: Record<string, number>;
};
type Diagnostic = {sealed: true} | {
  sealed: false; frames: Trace[]; labels: Record<number, Label>; classes: string[];
  metrics: Record<string, Metrics>; descriptive: Record<string, {observed: number; lost: number; resets: number}>;
};

const base = '/api/cv/m34';
const endpoint = (sequence: Sequence) => base + '/sequences/' + sequence.id;
const percent = (value: number | null) => value === null ? '—' : (100 * value).toFixed(1) + '%';
const time = (s: number) => Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
const clipName = (s: Sequence) => s.source_range.map(time).join('–') + ' · ' + s.partition;
async function api<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : 'Request failed (' + response.status + ')');
  }
  return response.json();
}

function Rect({box, color, dashed = false}: {box: Box; color: string; dashed?: boolean}) {
  return <rect x={box[0]} y={box[1]} width={box[2]} height={box[3]} fill="none"
    stroke={color} strokeWidth="2" strokeDasharray={dashed ? '5 4' : undefined} vectorEffect="non-scaling-stroke"/>;
}

function CandidateBox({candidate, rank, selected = false}: {candidate: Candidate; rank: number; selected?: boolean}) {
  const color = selected ? '#ffae4b' : '#61ccff';
  return <g>
    <Rect box={candidate.bbox} color={color} dashed={!selected}/>
    <text x={candidate.bbox[0]} y={Math.max(22, candidate.bbox[1]-5)} fill={color} stroke="#101820"
      strokeWidth="3" paintOrder="stroke" fontSize="25">{rank}</text>
  </g>;
}

function SourceFrame({sequence, frame, zoom, overlays, onDraw, onReady}: {
  sequence: Sequence; frame: number; zoom: number; overlays: ReactNode;
  onDraw?: (box: Box) => void; onReady?: (ready: boolean) => void;
}) {
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const [preview, setPreview] = useState<Box | null>(null);
  const anchor = useRef<Point | null>(null);
  const {width, height} = sequence;
  const point = (e: PointerEvent<SVGSVGElement>): Point => {
    const bounds = e.currentTarget.getBoundingClientRect();
    return [Math.max(0, Math.min(width, (e.clientX - bounds.left) / bounds.width * width)),
      Math.max(0, Math.min(height, (e.clientY - bounds.top) / bounds.height * height))];
  };
  const boxAt = (a: Point, b: Point): Box => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.abs(a[0]-b[0]), Math.abs(a[1]-b[1])];
  return <>
    <div className="m22-image-scroll">
      <svg role="img" aria-label="Original ball review frame" viewBox={`0 0 ${width} ${height}`}
        style={{width: (zoom * 100) + '%', display: 'block', touchAction: onDraw ? 'none' : 'auto', cursor: onDraw ? 'crosshair' : 'default'}}
        onPointerDown={e => {
          if (!ready || !onDraw || e.button !== 0) return;
          anchor.current = point(e);
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={e => { if (anchor.current) setPreview(boxAt(anchor.current, point(e))); }}
        onPointerCancel={() => { anchor.current = null; setPreview(null); }}
        onPointerUp={e => {
          if (!anchor.current || !onDraw) return;
          const box = boxAt(anchor.current, point(e));
          anchor.current = null;
          setPreview(null);
          if (box[2] >= 1 && box[3] >= 1) onDraw(box);
        }}>
        <image href={endpoint(sequence) + '/frames/' + frame + '.jpg'} width={width} height={height}
          onLoad={() => { setReady(true); onReady?.(true); }} onError={() => { setFailed(true); onReady?.(false); }}/>
        {ready && overlays}
        {preview && <Rect box={preview} color="#ffdf63"/>}
      </svg>
    </div>
    {failed && <p role="alert">This source frame could not be loaded.</p>}
  </>;
}

function interpolation(frame: number, labels: Record<number, Label>): Box | null {
  const offsets = Object.keys(labels).map(Number).sort((a,b) => a-b);
  const left = offsets.filter(i => i < frame).at(-1);
  const right = offsets.find(i => i > frame);
  if (left === undefined || right === undefined || right - left > 12) return null;
  const a = labels[left].box, b = labels[right].box;
  if (!a || !b) return null;
  const t = (frame - left) / (right - left);
  return [0,1,2,3].map(i => a[i] * (1-t) + b[i] * t) as Box;
}

function Navigation({sequence, frame, setFrame, busy = false}: {
  sequence: Sequence; frame: number; setFrame: (frame: number) => void; busy?: boolean;
}) {
  const last = sequence.start + sequence.count - 1;
  return <div className="review-actions">
    <button disabled={busy || frame <= sequence.start} onClick={() => setFrame(frame-1)}>Previous frame</button>
    <label>Frame within sequence <input aria-label="Frame within sequence" type="range" min={sequence.start} max={last}
      value={frame} disabled={busy} onChange={e => setFrame(Number(e.target.value))}/></label>
    <button disabled={busy || frame >= last} onClick={() => setFrame(frame+1)}>Next frame</button>
    <span>{frame-sequence.start+1} / {sequence.count} · {(frame/sequence.fps).toFixed(2)} s</span>
  </div>;
}

function AnnotateFrame({sequence, frame, labels, candidates, saving, decide}: {
  sequence: Sequence; frame: number; labels: Record<number, Label>; candidates: Candidate[];
  saving: boolean; decide: (state: Visibility, box: Box | null, assistance: Assistance) => void;
}) {
  const prior = labels[frame];
  const [ready, setReady] = useState(false);
  const [draft, setDraft] = useState<Box | null>(prior?.box ?? null);
  const [assistance, setAssistance] = useState<Assistance>(prior?.assistance ?? 'manual');
  const [suggestions, setSuggestions] = useState(false);
  const [zoom, setZoom] = useState(1);
  const between = interpolation(frame, labels);
  return <div className="m34-frame">
    <div className="review-actions">
      <label>Frame zoom <input type="range" min="1" max="4" step=".5" value={zoom} onChange={e => setZoom(Number(e.target.value))}/></label>
      {candidates.length > 0 && <label className="review-check"><input type="checkbox" checked={suggestions} onChange={e => setSuggestions(e.target.checked)}/> Show model suggestions</label>}
      <span>{prior ? 'Saved · ' + prior.state : 'Awaiting your review'}</span>
    </div>
    <SourceFrame sequence={sequence} frame={frame} zoom={zoom} onReady={setReady} onDraw={saving ? undefined : box => {setDraft(box);setAssistance('manual');}}
      overlays={<>{suggestions && candidates.map((c,i) => <CandidateBox key={c.id} candidate={c} rank={i+1}/>)}{draft && <Rect box={draft} color="#ffdf63"/>}</>}/>
    <div className="review-actions">
      <button className="primary" disabled={!ready || !draft || saving} onClick={() => decide('visible', draft, assistance)}>Confirm visible ball</button>
      <button disabled={!ready || saving} onClick={() => decide('absent', null, 'manual')}>Ball absent</button>
      <button disabled={!ready || saving} onClick={() => decide('uncertain', null, 'manual')}>Can't tell</button>
      {between && <button disabled={!ready || saving} onClick={() => {setDraft(between);setAssistance('interpolation');}}>Preview between saved boxes</button>}
      {suggestions && candidates.map((c,i) => <button key={c.id} disabled={!ready || saving}
        onClick={() => {setDraft(c.bbox);setAssistance('model');}}>Preview candidate {i+1} ({percent(c.score)})</button>)}
    </div>
    {draft && assistance !== 'manual' && <p>Preview only. Inspect the frame and confirm the box if it encloses the ball.</p>}
  </div>;
}

function SourceVideo({sequence}: {sequence: Sequence}) {
  return <details><summary>Play the source clip for context</summary>
    <video style={{width:'100%',maxHeight:420}} controls playsInline preload="none" aria-label="Source clip context"
      onLoadedMetadata={e=>{ e.currentTarget.currentTime = sequence.start / sequence.fps; }}
      src={'/api/cv/m33/source/' + sequence.recording + '.mp4'}/></details>;
}

function ReviewMode({sequence, onProgress}: {sequence: Sequence; onProgress: (count: number) => void}) {
  const [review, setReview] = useState<Review | null>(null);
  const [frame, setFrame] = useState(sequence.start);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const inFlight = useRef(false);
  useEffect(() => {
    let active = true;
    api<Review>(endpoint(sequence) + '/review').then(data => {
      if (!active) return;
      setReview(data);
      const next = Array.from({length: sequence.count}, (_, i) => i + sequence.start).find(i => !data.labels[i]);
      setFrame(next ?? sequence.start);
    }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [sequence]);
  async function decide(state: Visibility, box: Box | null, assistance: Assistance) {
    if (inFlight.current) return;
    inFlight.current = true;
    setSaving(true);
    setError('');
    try {
      let reviewer = localStorage.getItem('tactiq.m34.reviewer');
      if (!reviewer) {
        reviewer = 'Reviewer-' + crypto.randomUUID().slice(0,8);
        localStorage.setItem('tactiq.m34.reviewer',reviewer);
      }
      const saved = await api<Label>(endpoint(sequence) + '/frames/' + frame + '/decision', {
        method: 'POST', headers: {'Content-Type':'application/json'}, signal: AbortSignal.timeout(20000),
        body: JSON.stringify({state, box, assistance, reviewer, human_verified:true, source_sha256:sequence.source_sha256}),
      });
      const labels = {...review?.labels, [frame]:saved};
      setReview(value => value ? {...value, labels} : value);
      onProgress(Object.keys(labels).length);
      setFrame(Math.min(frame+1,sequence.start+sequence.count-1));
    } catch (e) {
      setError((e instanceof Error ? e.message : 'Save failed') + '. Your draft is still on this frame. Confirm to retry.');
    } finally {
      inFlight.current = false;
      setSaving(false);
    }
  }
  if (!review) return <p role={error ? 'alert' : 'status'}>{error || 'Loading saved review…'}</p>;
  return <section className="card">
    <p>Draw a tight box around the ball, then confirm it. Each decision saves and advances one frame. Use the slider to set a second anchor for interpolation.</p>
    <Navigation sequence={sequence} frame={frame} setFrame={setFrame} busy={saving}/>
    <AnnotateFrame key={frame} sequence={sequence} frame={frame} labels={review.labels}
      candidates={review.suggestions?.[frame-sequence.start] ?? []} saving={saving} decide={decide}/>
    <p role={error ? 'alert' : 'status'}>{error || (saving ? 'Saving…' : Object.keys(review.labels).length + ' / ' + sequence.count + ' decisions saved')}</p>
    <SourceVideo sequence={sequence}/>
  </section>;
}

function Dashboard({sequence, models}: {sequence: Sequence; models: string[]}) {
  const [model, setModel] = useState(models.at(-1) ?? '');
  const [data, setData] = useState<Diagnostic | null>(null);
  const [frame, setFrame] = useState(sequence.start);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    setData(null);
    setError('');
    api<Diagnostic>(endpoint(sequence) + '/diagnostics/' + model).then(value => {
      if (active) setData(value);
    }).catch(e => {if (active) setError(e.message);});
    return () => {active = false;};
  }, [sequence, model]);
  const index = frame-sequence.start;
  const trace = data && !data.sealed ? data.frames[index] : null;
  const truth = data && !data.sealed ? data.labels[frame] : null;
  const trail: {point: Point; observed: boolean}[] = [];
  if (data && !data.sealed) {
    for (let i=index; i>=Math.max(0,index-35); i--) {
      const step = data.frames[i];
      if (step.state === 'LOST' || !step.center) break;
      trail.unshift({point:step.center, observed:step.state==='OBSERVED'});
    }
  }
  const frozen = data && !data.sealed ? data.metrics.frozen : null;
  return <section className="card">
    <label>Checkpoint <select value={model} onChange={e=>setModel(e.target.value)}>
      {models.map(name=><option key={name}>{name}</option>)}</select></label>
    {error && <p role="alert">{error}</p>}
    {data?.sealed && <p>The sealed comparison opens once all 500 first-benchmark frames have decisions.</p>}
    {trace && data && !data.sealed && <>
      <Navigation sequence={sequence} frame={frame} setFrame={setFrame}/>
      <SourceFrame key={frame} sequence={sequence} frame={frame} zoom={1} overlays={<>
        {trace.candidates.map((c,i)=><CandidateBox key={c.id} candidate={c} rank={i+1} selected={c.id===trace.selected}/>)}
        {trail.slice(1).map((step,i) => {
          const previous = trail[i];
          const observed = previous.observed && step.observed;
          return <line key={i} x1={previous.point[0]} y1={previous.point[1]} x2={step.point[0]} y2={step.point[1]}
            stroke={observed?'#fff':'#ffce71'} strokeDasharray={observed?undefined:'5 4'} strokeWidth="2" vectorEffect="non-scaling-stroke"/>;
        })}
        {trace.center && <circle cx={trace.center[0]} cy={trace.center[1]} r="8" fill="#fff" stroke="#131a20"/>}
        {truth?.box && <Rect box={truth.box} color="#7cff6a"/>}
      </>}/>
      <div className="review-actions">
        <button disabled={!data.frames.slice(index+1).some(row=>row.state==='LOST')} onClick={()=>{
          const next = data.frames.findIndex((row,i)=>i>index && row.state==='LOST');
          if (next>=0) setFrame(sequence.start+next);
        }}>Next lost frame</button>
        <button disabled={!data.classes.slice(index+1).some(value=>value.startsWith('no_correct') || value.startsWith('association') || value.startsWith('track_lost'))} onClick={()=>{
          const next = data.classes.findIndex((value,i)=>i>index && (value.startsWith('no_correct') || value.startsWith('association') || value.startsWith('track_lost')));
          if (next>=0) setFrame(sequence.start+next);
        }}>Next reviewed miss</button>
      </div>
      <p>Green · human box. Blue · candidate. Orange · selected candidate. Solid white · detected path. Dashed amber · inferred path.</p>
      <p>Tracking {trace.state.toLowerCase()} · Human review {truth?.state ?? 'pending'} · {data.classes[index].replaceAll('_',' ')}</p>
      {trace.candidates.length ? <ol>{trace.candidates.map(c=><li key={c.id}>{percent(c.score)} · {c.reason}{c.gate_squared===null?'':` (squared gate distance ${c.gate_squared}, cutoff 16)`}</li>)}</ol> : <p>The detector emitted no candidate at or above 0.10.</p>}
      {frozen ? <div>
        <p>{frozen.scorable} scorable frames · Top-1 recall {percent(frozen.top1_recall)} · Top-5 recall {percent(frozen.top5_recall)} · Correct tracking coverage {percent(frozen.correct_track_coverage)}</p>
        <table><thead><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th><th>Center error</th></tr></thead><tbody>
          {Object.entries(frozen.methods).map(([name,m])=><tr key={name}><th>{name}</th><td>{percent(m.precision)}</td><td>{percent(m.recall)}</td><td>{percent(m.f1)}</td><td>{m.mean_center_error_px?.toFixed(2) ?? '—'} px</td></tr>)}
        </tbody></table>
        <p>{frozen.wrong_associations} wrong associations · {frozen.longest_visible_lost_frames}-frame longest visible lost gap · Reacquisition delays {frozen.reacquisition_delays_visible_frames.join(', ') || '—'} frames</p>
        <details><summary>Oracle counts and controlled comparisons</summary><pre style={{overflow:'auto'}}>{JSON.stringify(data.metrics, null, 2)}</pre></details>
      </div> : <p>Accuracy requires reviewed frames.</p>}
      <details><summary>Tracker-state counts</summary><pre>{JSON.stringify(data.descriptive,null,2)}</pre></details>
      <SourceVideo sequence={sequence}/>
    </>}
  </section>;
}

export default function M34Review() {
  const [queue, setQueue] = useState<Queue | null>(null);
  const [id, setId] = useState('sequence-1');
  const [mode, setMode] = useState<'review' | 'diagnostics'>('review');
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [error, setError] = useState('');
  useEffect(()=>{api<Queue>(base + '/queue').then(setQueue).catch(e=>setError(e.message));},[]);
  const sequence = queue?.sequences.find(item=>item.id===id);
  return <main className="app-shell human-review m22-review">
    <header><a href="/?evaluation=m33">Back to M33 comparison</a><h1>M34 ball-tracking review</h1></header>
    {error && <p role="alert">{error}</p>}
    {queue && sequence && <>
      <div className="card">
        <div className="review-actions">
          <label>Sequence <select value={id} onChange={e=>setId(e.target.value)}>
            {queue.sequences.map(item=><option key={item.id} value={item.id}>{clipName(item)} · {counts[item.id] ?? item.reviewed}/{item.count}</option>)}
          </select></label>
          <button aria-pressed={mode==='review'} onClick={()=>setMode('review')}>Annotate</button>
          <button aria-pressed={mode==='diagnostics'} onClick={()=>setMode('diagnostics')}>Failure dashboard</button>
        </div>
        <p>{sequence.focus}. {sequence.match ?? 'Original match unresolved'}.</p>
      </div>
      {mode==='review' ? <ReviewMode key={id} sequence={sequence} onProgress={count=>setCounts(value=>({...value,[id]:count}))}/>
        : <Dashboard key={id} sequence={sequence} models={queue.models}/>}
    </>}
  </main>;
}
