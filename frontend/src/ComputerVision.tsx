import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { T1Ask, type Moment } from './T1Ask';
import {
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  CirclePlay,
  Download,
  Expand,
  Focus,
  ListVideo,
  Pause,
  Play,
  ScanLine,
  Search,
  SkipBack,
  SkipForward,
  X,
} from 'lucide-react';
import { z } from 'zod';
import { request } from './api';
import { pitchSchema, PitchGuides, playerLabel, T1Pitch } from './T1Pitch';
import './ComputerVision.css';

const point = z.tuple([z.number(), z.number()]);
const box = z.tuple([z.number(), z.number(), z.number(), z.number()]);
const candidate = z.object({ center: point, bbox: box, score: z.number() });
const frame = z.object({
  frame: z.number(),
  eligible: z.boolean(),
  pitch: pitchSchema.nullish(),
  grass: z.number(),
  pan: point,
  players: z.array(
    z.object({
      id: z.number(),
      team: z.string(),
      keeper_team: z.string().optional(),
      kit_samples: z.number().optional(),
      reacquired_after: z.number().int().positive().optional(),
      box,
      foot: point,
      residual_px_s: point.nullable(),
    }),
  ),
  ball: candidate.nullable(),
  contact_ball: candidate.nullish(),
  carrier_peak: candidate.extend({player_id:z.number()}).optional(),
  penalty_mark: z.boolean().optional(),
  shot_view: z.object({ posts: z.array(point), peak: point.nullable(), goal_candidate: z.boolean() }).optional(),
  player_estimates: z.array(z.object({
    id: z.number(), team: z.string(), foot: point, start: z.number(), end: z.number(),
  })).optional(),
  ball_recovery: candidate.extend({
    visual_component: z.boolean().optional(),
    motion_search: z.boolean().optional(),
    pixel_search: z.boolean().optional(),
    flight_extension: z.boolean().optional(),
    scale: z.number(), both: z.boolean(), view: z.enum(['reverse','local','wide']).optional(),
  }).optional(),
  rescan: z.array(candidate).optional(),
  reverse: z.array(candidate).optional(),
  local: z.array(candidate).optional(),
  wide: z.array(candidate).optional(),
  ball_estimate: z
    .object({
      center: point,
      radius_px: z.number().positive(),
      player_id: z.number().optional(),
      blocker: z.number().optional(),
      basis: z.enum(['possession', 'proximity', 'carrier', 'screened', 'interpolated', 'predicted', 'backcast']),
      support: z.number(),
      anchor: z.number(),
    })
    .optional(),
  candidates: z.array(candidate),
  reference: z.object({ box: box.nullable(), matched: z.boolean() }).optional(),
  nearest: z.number().nullable(),
  owner: z.number().nullable(),
  on_ball: z
    .object({
      player_id: z.number(),
      team: z.string(),
      basis: z.enum(['control', 'candidate', 'occlusion']),
    })
    .nullish(),
  control: z
    .object({
      state: z.string(),
      team: z.string().nullable(),
      player_id: z.number().nullable(),
      distance_m: z.number().nullable(),
      source: z.enum(['feet', 'pitch']).nullish(),
      attribution: z.enum(['unknown', 'controlled', 'retained']),
    })
    .optional(),
  streak: z.number(),
});
const summary = z.object({
  carrier_search: z.object({visual:z.number().optional(),inferred:z.number().optional()}).optional(),
  edge_links:z.number().optional(),
  clean_fusion: z.boolean().optional(),
  motion_search: z.number().optional(),
  repaired_frames: z.number().optional(),
  filtered_frames: z.array(z.number()),
  gameplay: z.number(),
  observed: z.number(),
  estimated: z.number().optional(),
  recovered: z.number().optional(),
  coverage: z.number().nullable(),
  kalman_observed: z.number(),
  boxes: z.number(),
  tracks: z.number(),
  unified: z.boolean().optional(),
  keeper_ids: z.array(z.number()).optional(),
  roster: z.record(z.string(), z.number().int().min(1).max(22)).optional(),
  predicted_returns: z.number().optional(),
  player_estimates: z.number().optional(),
  reverse_recoveries: z.number().optional(),
  local_recoveries: z.number().optional(),
  reacquired: z.number().optional(),
  short_tracks: z.number(),
  identity_links: z.number().optional(),
  returns: z.array(z.object({
    id: z.number(), from: z.number(), to: z.number(), reason: z.enum(['cut', 'pan', 'gap']),
    edge: z.enum(['left','right']).optional(),
  })).optional(),
  teammate_repairs: z.number().optional(),
  longest_streak: z.number(),
  possession_frames: z.number(),
  clip_stats: z
    .object({
      events: z.array(
        z.object({
          kind: z.enum(['completed', 'intercepted', 'shot']),
          start: z.number(),
          end: z.number(),
          team: z.string().nullable(),
          player_id: z.number().nullable(),
          receiver_id: z.number().nullable(),
          reception: z.enum(['control', 'touch']).optional(),
          observed_frames: z.number().optional(),
          ground_evidence: z.boolean().optional(),
          goal_candidate: z.boolean().optional(),
          basis: z.enum(['visual','pitch']).optional(),
          max_gap: z.number().optional(),
        }),
      ),
      unresolved: z.number(),
      flight_frames: z.number(),
      visual_review: z.boolean().optional(),
    })
    .optional(),
  team_possession: z
    .record(
      z.string(),
      z.object({
        confirmed_passes: z.number(),
        confirmed_pass_share: z.number().nullable(),
        controlled_seconds: z.number(),
        inferred_control_fraction_of_controlled_frames: z.number().nullish(),
      }),
    )
    .optional(),
  kits: z.record(z.string(), z.string()).optional(),
  kit_splits: z.array(z.number()).optional(),
  labels: z.record(z.string(), z.number()),
  gaps: z.array(point),
  spells: z.array(z.tuple([z.number(), z.number(), z.number()])),
  thresholds: z.record(z.string(), z.object({ raw: z.number(), linked: z.number() })),
  references: z
    .object({
      split: z.string(),
      eligible: z.number(),
      visible: z.number(),
      observed: z.number(),
      correct: z.number(),
    })
    .optional(),
});
const catalog = z.object({
  clips: z.array(
    z.object({
      id: z.string(),
      group: z.string(),
      offset: z.number().optional(),
      width: z.number(),
      height: z.number(),
      frames: z.number(),
      fps: z.number(),
      sha256: z.string(),
      status: z.enum(['pending', 'processing', 'ready', 'error']),
      summary: summary.optional(),
    }),
  ),
});
const timeline = z.object({ frames: z.array(frame), source_sha256: z.string() });
type Clip = z.infer<typeof catalog>['clips'][number];
type Frame = z.infer<typeof frame>;
type Metrics = z.infer<typeof summary>;
const colors: Record<string, string> = {
  'Team A': '#ff6f75',
  'Team B': '#57d3ff',
  Other: '#ffc65f',
  Red: '#ff505e',
  Yellow: '#ffdf3a',
  Blue: '#51a9ff',
  White: '#fff',
  Cyan: '#6cf4ff',
  Grey: '#ccc',
  Referee: '#b6d1f1',
  Orange: '#ff993b',
  Purple: '#de8eff',
  Dark: '#abacf9',
  Unknown: '#d1d3d6',
};
const pct = (v: number | null) => (v === null ? '—' : (100 * v).toFixed(2) + '%');
const ratio = (n: number, total: number) => pct(total ? n / total : null);
const clock = (s: number) => Math.floor(s / 60) + ':' + String(Math.floor(s) % 60).padStart(2, '0');
const url = (clip: Clip, file: string) => '/api/cv/t1/' + encodeURIComponent(clip.id) + '/' + file;
const label = (clip: Clip) =>
  clip.group === 'Full match'
    ? clip.id.replace(/_long$/, '').split('_').map(name => name.charAt(0).toUpperCase() + name.slice(1)).join(' v ')
    : clip.group === 'Originals'
    ? clip.id.replaceAll('_', ' ').replace(/\b\w/g, (c) => c.toUpperCase())
    : clip.id.slice(-11).replace(/(\d\d)_(\d\d)_(\d\d)_(\d\d)/, '$1:$2 – $3:$4');
const source = (c: Clip) => (c.group === 'Originals' ? 'Original' : c.group);
const detected = (s: Metrics) => s.observed + (s.recovered ?? 0) + (s.carrier_search?.visual ?? 0);
const coverage = (s: Metrics) => (s.gameplay ? detected(s) / s.gameplay : null);
function trackLabel(stats: Metrics, id?: number | null) {
  return id != null && stats.keeper_ids?.includes(id) ? 'GK' : playerLabel(stats.roster, id);
}
const contactHit = (f: Frame) => f.contact_ball === undefined ? f.ball ?? f.ball_recovery ?? f.carrier_peak : f.contact_ball;
const state = (f: Frame) =>
  !f.eligible
    ? 'Filtered'
    : f.penalty_mark ? 'Spot filtered'
    : f.contact_ball ? 'Alternate'
    : f.contact_ball === null ? 'Rejected'
    : f.ball
      ? 'Observed'
      : f.ball_recovery || f.carrier_peak
        ? 'Recovered'
        : f.ball_estimate
          ? 'Inferred'
          : 'Lost';

function path(frames: Frame[], index: number, fps: number) {
  const points: string[] = [];
  let dx = 0,
    dy = 0;
  for (let i = index; i >= 0 && index - i < Math.round(fps); i--) {
    const f = frames[i],
      prev = frames[i - 1];
    const hit = contactHit(f),
      prior = prev && contactHit(prev);
    if (!hit) break;
    const [x, y] = hit.center;
    points.push([x + dx, y + dy].join(','));
    if (!prior || Math.hypot(x - prior.center[0] - f.pan[0], y - prior.center[1] - f.pan[1]) > 64) break;
    dx += f.pan[0];
    dy += f.pan[1];
  }
  return points.join(' ');
}

const ballLabels = { control: 'On ball', candidate: 'Likely', occlusion: 'Inferred' };
const noPlayer: Record<string, string> = {
  in_flight: 'Pass in flight',
  shot_flight: 'Shot in flight',
  free: 'Loose ball',
  contested: 'Contested',
  out_of_play: 'Out of play',
};
const eventLabels = { completed: 'Pass', intercepted: 'Intercepted', shot: 'Shot candidate' };
const share = (fraction?: number | null) => (fraction == null ? '—' : (100 * fraction).toFixed(1) + '%');

function ClipStats({ clip, stats, seek }: { clip: Clip; stats: Metrics; seek: (index: number) => void }) {
  const [action, setAction] = useState('');
  const [side, setSide] = useState('');
  const teams = Object.entries(stats.team_possession ?? {});
  const data = stats.clip_stats;
  if (!teams.length) return null;
  const passes = teams.reduce((count, [, t]) => count + t.confirmed_passes, 0);
  const shots = data?.events.filter((e) => e.kind === 'shot') ?? [];
  const goals = shots.filter((e) => e.goal_candidate);
  const reviewed = data?.visual_review || data?.flight_frames;
  const transfers = data?.events.filter((e) => e.kind !== 'shot');
  const interceptions = transfers?.filter((e) => e.kind === 'intercepted');
  const unknown = shots.filter((e) => !e.team).length;
  const control = stats.possession_frames / clip.fps;
  return (
    <section className="t1-share" aria-label="Clip stats">
      <header>
        <h3>{clip.group === 'Full match' ? 'Match stats' : 'Clip stats'}</h3>
        <small>Estimated</small>
      </header>
      <table>
        <thead>
          <tr>
            <th scope="col">{clip.group === 'Full match' ? 'Whole match' : 'Whole clip'}</th>
            {teams.map(([name]) => (
              <th key={name} scope="col" style={{ color: colors[name] }}>
                {name}
              </th>
            ))}
            <th scope="col">Total</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Possession</th>
            {teams.map(([name, t]) => (
              <td key={name}>{share(t.inferred_control_fraction_of_controlled_frames)}</td>
            ))}
            <td>—</td>
          </tr>
          <tr>
            <th scope="row">Time in control</th>
            {teams.map(([name, t]) => (
              <td key={name}>{t.controlled_seconds.toFixed(2)}s</td>
            ))}
            <td>{control.toFixed(2)}s</td>
          </tr>
          {transfers && (
            <tr>
              <th scope="row">{stats.clean_fusion ? 'Tracked transfers' : 'Pass attempts'}</th>
              {teams.map(([name]) => (
                <td key={name}>{transfers.filter((e) => e.team === name).length}</td>
              ))}
              <td>{transfers.length}</td>
            </tr>
          )}
          <tr>
            <th scope="row">Completed passes</th>
            {teams.map(([name, t]) => (
              <td key={name}>{t.confirmed_passes}</td>
            ))}
            <td>{passes}</td>
          </tr>
          {interceptions && (
            <tr>
              <th scope="row">Interceptions</th>
              {teams.map(([name]) => (
                <td key={name}>{interceptions.filter((e) => e.team && e.team !== name).length}</td>
              ))}
              <td>{interceptions.length}</td>
            </tr>
          )}
          <tr>
            <th scope="row">Shot candidates</th>
            {teams.map(([name]) => (
              <td key={name}>{reviewed ? shots.filter((e) => e.team === name).length : '—'}</td>
            ))}
            <td>{reviewed ? shots.length : '—'}</td>
          </tr>
          {data?.visual_review && (
            <tr>
              <th scope="row">Possible goals</th>
              {teams.map(([name]) => (
                <td key={name}>{goals.filter((e) => e.team === name).length}</td>
              ))}
              <td>{goals.length}</td>
            </tr>
          )}
          <tr>
            <th scope="row">Pass share</th>
            {teams.map(([name, t]) => (
              <td key={name}>{share(t.confirmed_pass_share)}</td>
            ))}
            <td>—</td>
          </tr>
        </tbody>
      </table>
      <p className="t1-note">
        {control ? 'Possession splits only the time in control.' : 'No clear control detected.'}{' '}
        {stats.clean_fusion ? 'Only transfers with a visible outcome count. Some passes are missed.' :
          ((clip.frames - stats.possession_frames) / clip.fps).toFixed(2)+'s of this clip are unassigned.'}
      </p>
      {unknown > 0 && (
        <p className="t1-note">
          {unknown === 1 ? 'One shot candidate has' : unknown + ' shot candidates have'} no identified
          shooter.
        </p>
      )}
      {stats.clean_fusion && <div className="t1-event-filter">
        <select aria-label="Filter match events" value={action} onChange={e=>setAction(e.target.value)}>
          <option value="">All events</option>
          <option value="completed">Completed passes</option>
          <option value="intercepted">Interceptions</option>
          <option value="shot">Shot candidates</option>
        </select>
        <select aria-label="Filter team" value={side} onChange={e=>setSide(e.target.value)}>
          <option value="">Both teams</option>
          {teams.map(([name])=><option key={name}>{name}</option>)}
        </select>
      </div>}
      {data &&
        data.events.filter(e=>(!action || action===e.kind) &&
          (!side || (e.kind==='intercepted' ? e.team!==side : e.team===side))).map((e) => (
          <button key={e.kind + '-' + e.start} className="t1-jump" onClick={() => seek(e.start)}>
            <CirclePlay size={15} /> {eventLabels[e.kind]} {e.player_id != null && trackLabel(stats, e.player_id)}
            {e.receiver_id != null && ' → ' + trackLabel(stats, e.receiver_id)}
            {e.goal_candidate && ' · Possible goal'}
            <span>{clip.group === 'Full match' ? clock(e.start / clip.fps) : (e.start / clip.fps).toFixed(2)+'s'}</span>
          </button>
        ))}
      {!!data?.unresolved && (
        <p className="t1-note">
          {data.unresolved} unresolved {data.unresolved === 1 ? 'transfer' : 'transfers'} excluded.
        </p>
      )}
      <details>
        <summary>How to read these estimates</summary>
        <p className="t1-note">
          Green marks sustained control or a measured touch that redirects the ball. GK marks an estimated goalkeeper.
          Amber marks a likely player near the ball or an inferred player during a gap. Neither amber state
          adds possession time.
        </p>
        <p className="t1-note">
          A pass attempt needs ball travel and evidence of a different player touching it. A teammate
          completes the pass. An opponent must gain control to earn an interception. Pass share splits completed passes between teams, as
          in the pre-annotated view. A dash means insufficient evidence. Shots are fast trajectories toward
          either goal. A possible goal means a flight reached the goal mouth in the image.
          A save or cross can look similar. The video may not show whether the ball crossed the line.
          A team letter alone means the tracker could not assign a unique number.
        </p>
      </details>
    </section>
  );
}

function MetricsPanel({ clip, stats, seek }: { clip: Clip; stats: Metrics; seek: (index: number) => void }) {
  const gaps = [...stats.gaps].sort((a, b) => b[1] - b[0] - (a[1] - a[0]));
  const refs = stats.references;
  return (
    <aside className="t1-metrics">
      <section>
        <h3>Detector coverage</h3>
        <strong className="t1-figure">{pct(coverage(stats))}</strong>
        <p>
          {detected(stats)} of {stats.gameplay} gameplay frames
        </p>
        <div className="t1-bar">
          <span style={{ width: pct(coverage(stats) ?? 0) }} />
        </div>
        <dl>
          <dt>Original detections</dt>
          <dd>{stats.observed}</dd>
          <dt>{stats.clean_fusion ? 'Colour recoveries' : 'Recovered detections'}</dt>
          <dd>{stats.recovered ?? 0}</dd>
          {!!stats.carrier_search?.visual && <><dt>Found near the last carrier</dt><dd>{stats.carrier_search.visual}</dd></>}
          {!!stats.motion_search && <><dt>Of those, motion-guided</dt><dd>{stats.motion_search}</dd></>}
          {!!stats.reacquired && <><dt>From long gaps</dt><dd>{stats.reacquired}</dd></>}
          {!!((stats.reverse_recoveries ?? 0) + (stats.local_recoveries ?? 0)) && <>
            <dt>From zoom / reverse scan</dt>
            <dd>{stats.local_recoveries ?? 0} / {stats.reverse_recoveries ?? 0}</dd>
          </>}
          <dt>Kalman baseline</dt>
          <dd>{ratio(stats.kalman_observed, stats.gameplay)}</dd>
          <dt>Inferred frames</dt>
          <dd>{stats.estimated ?? 0}</dd>
          {!!stats.carrier_search?.inferred && <><dt>Of those, near the last carrier</dt><dd>{stats.carrier_search.inferred}</dd></>}
          <dt>Including estimates</dt>
          <dd>{ratio(detected(stats) + (stats.estimated ?? 0), stats.gameplay)}</dd>
          <dt>Still lost</dt>
          <dd>{stats.gameplay - detected(stats) - (stats.estimated ?? 0)}</dd>
          <dt>Filtered out</dt>
          <dd>
            {clip.frames - stats.gameplay} / {clip.frames}
          </dd>
        </dl>
        <p className="t1-note">
          These counts are before contact filtering. A detection can be rejected as a pitch mark or
          replaced by a better candidate. Dashed blue rings show estimates.
        </p>
      </section>
      <section>
        <h3>Players &amp; possession</h3>
        <dl>
          <dt>Player boxes</dt>
          <dd>{stats.boxes.toLocaleString()}</dd>
          {!!stats.player_estimates && <>
            <dt>Inferred player positions</dt>
            <dd>{stats.player_estimates}</dd>
          </>}
          <dt>Roster numbers used</dt>
          <dd>{stats.roster ? new Set(Object.values(stats.roster)).size + ' / 22' : '—'}</dd>
          {stats.predicted_returns != null && (
            <>
              <dt>Returns linked by prediction</dt>
              <dd>{stats.predicted_returns}</dd>
            </>
          )}
          {stats.identity_links != null && (
            <>
              <dt>{stats.clean_fusion ? 'Links at processing boundaries' : 'Track fragments linked'}</dt>
              <dd>{stats.identity_links}</dd>
            </>
          )}
          {!!stats.returns?.length && <>
            <dt>Reconnected tracks</dt><dd>{stats.returns.length}</dd>
            <dt>After camera breaks</dt><dd>{stats.returns.filter(r => r.reason === 'cut').length}</dd>
            <dt>After leaving the frame</dt><dd>{stats.returns.filter(r => r.reason === 'pan').length}</dd>
          </>}
          {!!stats.repaired_frames && <><dt>Frames with ID repairs</dt><dd>{stats.repaired_frames}</dd></>}
          {!!stats.teammate_repairs && (
            <>
              <dt>Same-team ID corrections</dt>
              <dd>{stats.teammate_repairs}</dd>
            </>
          )}
          {stats.clip_stats && <>
            <dt>Possession spells</dt>
            <dd>{stats.spells.length}</dd>
            <dt>Direct control</dt>
            <dd>{(stats.possession_frames / clip.fps).toFixed(2)} s</dd>
          </>}
        </dl>
        {stats.spells.slice(0, clip.group === 'Full match' ? 50 : undefined).map(([start, end, id]) => (
          <button className="t1-jump" key={start} onClick={() => seek(start)}>
            <CirclePlay size={16} /> {trackLabel(stats, id)} · {(start / clip.fps).toFixed(2)}–
            {((end + 1) / clip.fps).toFixed(2)}s
          </button>
        ))}
        <p className="t1-note">
          Team A uses 1–11 and Team B uses 12–22. These are tracking labels.
          {' '}After a track ends, its number can be reused. Stats follow only the selected player’s linked sightings.
        </p>
      </section>
      <section>
        <h3>Original detection gaps</h3>
        {!gaps.length && <p>{stats.gameplay ? 'No gaps in gameplay' : 'No qualifying gameplay'}</p>}
        {gaps.slice(0, 3).map(([a, b]) => (
          <button key={a} className="t1-jump" onClick={() => seek(a)}>
            <CirclePlay size={16} />
            {(a / clip.fps).toFixed(2)}s <span>{b - a + 1} frames</span>
          </button>
        ))}
      </section>
      <details>
        <summary>Detection details</summary>
        <p>Frames by minimum detector score</p>
        <table>
          <thead>
            <tr>
              <th>Score</th>
              <th>Raw</th>
              <th>Linked</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(stats.thresholds).map(([t, row]) => (
              <tr key={t}>
                <td>{t}</td>
                <td>{row.raw}</td>
                <td>{row.linked}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p>Kit groups by box</p>
        <dl>
          {Object.entries(stats.labels).map(([color, n]) => (
            <div key={color}>
              <dt>
                <i style={{ background: colors[color] }} />
                {color}
              </dt>
              <dd>{n}</dd>
            </div>
          ))}
        </dl>
        <p>
          {stats.short_tracks} tracks lasted at most 3 frames.{' '}
          {stats.clip_stats ? `Possession was assigned for ${stats.possession_frames} frames.` : 'Possession is unavailable.'}
        </p>
        {refs ? (
          <p>
            On {refs.eligible} eligible {refs.split} labels, {refs.correct} of {refs.visible} visible balls
            matched an original detection before recovery within 1% of the frame diagonal. These sparse labels cannot establish
            continuous accuracy.
          </p>
        ) : (
          <p>No scored reference labels on this clip. Accuracy is unmeasured.</p>
        )}
      </details>
    </aside>
  );
}

type SectionPlayback = { match?: MatchIndex };

function Viewer({ clip, stats, frames: base, match }: { clip: Clip; stats: Metrics; frames: Frame[] } & SectionPlayback) {
  const video = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const [playing, setPlaying] = useState(false),
    [seeking, setSeeking] = useState(false),
    [error, setError] = useState(false),
    [index, setIndex] = useState(0);
  const [player, setPlayer] = useState<number | null>(() => {
    const query = new URLSearchParams(location.search);
    const id = Number(query.get('track'));
    if (query.get('clip') !== clip.id || !Number.isSafeInteger(id) || id < 1) return null;
    const exists = match ? !!match.players[id] : base.some(row => row.players.some(p => p.id === id));
    return exists ? id : null;
  });
  const [pages, setPages] = useState(new Map<number,Frame[]>());
  const [pageError, setPageError] = useState(false);
  const page = match?.pages.findIndex(([,end]) => index < end) ?? -1;
  useEffect(() => {
    if (!match || page < 0) return;
    let active = true;
    setPageError(false);
    for (const [start,end] of match.pages.slice(Math.max(0,page-1),page+2)) {
      if (pages.has(start)) continue;
      request(url(clip,'unified/'+start),timeline).then(data => {
        if (!active) return;
        if (data.source_sha256 !== clip.sha256 || data.frames.length !== end-start ||
          data.frames.some((f,i)=>f.frame !== i+start)) throw new Error('Misaligned match');
        setPages(old => {
          const next = new Map(old);
          next.set(start,data.frames);
          for (const key of next.keys()) if (!match.pages.slice(Math.max(0,page-1),page+2).some(([s])=>s===key)) next.delete(key);
          return next;
        });
      }).catch(()=>{ if (active) setPageError(true); });
    }
    return () => { active=false; };
  }, [page,match,clip]);
  const frames = useMemo(() => {
    if (!match) return base;
    const rows = base.slice();
    for (const [start,chunk] of pages) rows.splice(start,chunk.length,...chunk);
    return rows;
  },[base,pages,match]);
  const sighting = player !== null ? match?.players[player] : undefined;
  const returns = useMemo(() => stats.returns?.filter(r => r.id === player) ?? [], [stats, player]);
  const controlled = useMemo(()=>stats.spells.reduce((n,[a,b,id])=>n+(id===player ? b-a+1 : 0),0),[stats,player]);
  const [provider, setProvider] = useState('local');
  const replayQueue = useRef<Moment[]>([]);
  function stopReplay() {
    replayQueue.current = [];
    video.current?.pause();
  }
  const [large, setLarge] = useState(false);
  const [guides, setGuides] = useState(false);
  function selectPlayer(id: number) {
    stopReplay();
    setPlayer(id === player ? null : id);
  }
  const [showRef, setShowRef] = useState(false);
  const [layers, setLayers] = useState({ Players: true, Ball: true, Trail: true, Candidates: false });
  const f = frames[index],
    ball = contactHit(f),
    candidates = [...f.candidates, ...(f.rescan ?? []), ...(f.local ?? []), ...(f.reverse ?? []), ...(f.wide ?? [])],
    estimate = ball || f.contact_ball === null ? undefined : f.ball_estimate,
    who = f.players.find((p) => p.id === player);
  const bridge = f.player_estimates?.find((p) => p.id === player);
  const offscreen = !who && !bridge && returns.find(r => r.edge && r.from < index && index < r.to);
  const carrier = f.on_ball;
  const marker = carrier?.basis === 'control' ? '#bbff73' : '#ffcb63';
  const trail = layers.Trail && layers.Ball ? path(frames, index, clip.fps) : '';
  const scale = Math.max(0.62, clip.height / 1080);
  const seek = useCallback(
    (n: number) => {
      replayQueue.current = [];
      const v = video.current;
      if (!v) return;
      v.pause();
      const target = Math.min(clip.frames - 1, Math.max(0, n));
      v.currentTime = (target + 0.25) / clip.fps;
      setSeeking(v.seeking);
      setIndex(target);
    },
    [clip.frames, clip.fps],
  );
  const playMoments = useCallback((moments: Moment[]) => {
    const v = video.current;
    if (!v || !moments.length) return;
    const start = Math.max(0, moments[0].start - Math.round(1.5 * clip.fps));
    seek(start);
    replayQueue.current = moments;
    setLayers(previous => ({ ...previous, Players: true, Ball: true }));
    void v.play().catch(e => { if (e.name !== 'AbortError') setError(true); });
  }, [clip.fps, seek]);
  useEffect(() => {
    const [current, ...remaining] = replayQueue.current;
    if (!current || index < Math.min(clip.frames - 1, current.end + Math.round(clip.fps * 0.65))) return;
    if (remaining.length) playMoments(remaining);
    else stopReplay();
  }, [index, clip.frames, clip.fps, playMoments]);
  function toggle() {
    const v = video.current;
    if (!v) return;
    if (v.paused)
      void v.play().catch((e) => {
        if (e.name !== 'AbortError') setError(true);
      });
    else {
      v.pause();
      setIndex(Math.min(clip.frames - 1, Math.floor(v.currentTime * clip.fps + 0.0001)));
    }
  }
  useEffect(() => {
    const v = video.current!;
    const sync = (time: number) =>
      setIndex(Math.min(clip.frames - 1, Math.max(0, Math.floor(time * clip.fps + 0.0001))));
    const current = () => sync(v.currentTime);
    let handle: number | undefined;
    function tick() {
      handle = v.requestVideoFrameCallback((_, meta) => {
        if (!v.seeking && !v.paused) sync(meta.mediaTime);
        tick();
      });
    }
    if (typeof v.requestVideoFrameCallback === 'function') tick();
    else v.addEventListener('timeupdate', current);
    v.addEventListener('seeked', current);
    v.addEventListener('pause', current);
    return () => {
      if (handle !== undefined) v.cancelVideoFrameCallback(handle);
      v.removeEventListener('timeupdate', current);
      v.removeEventListener('seeked', current);
      v.removeEventListener('pause', current);
    };
  }, [clip.fps, clip.frames]);
  const reviewed = useMemo(() => frames.filter((r) => r.eligible && r.reference), [frames]);
  function matchesReference(row: Frame) {
    const box = row.reference?.box;
    const selected = contactHit(row);
    if (!box || !selected) return false;
    const [x, y, w, h] = box;
    return (
      Math.hypot(x + w / 2 - selected.center[0], y + h / 2 - selected.center[1]) <=
      0.01 * Math.hypot(clip.width, clip.height)
    );
  }
  const reviewHits = reviewed.filter(matchesReference).length;
  const reviewDetections = reviewed.filter(contactHit).length;
  const missed = reviewed.filter((r) => r.reference?.box && !matchesReference(r));
  function showNext(rows: Frame[]) {
    const target = rows.find((r) => r.frame > index) ?? rows[0];
    setShowRef(true);
    setLayers((l) => ({ ...l, Ball: true }));
    seek(target.frame);
  }
  const [lost, inferred, recovered] = useMemo(() => match ? ['L','I','R'].map(
    kind => base.filter((_,i)=>match.flags[i]===kind && match.flags[i-1]!==kind)
  ) : ['Lost', 'Inferred', 'Recovered'].map(
    kind => frames.filter((row, i) => state(row) === kind && (!i || state(frames[i-1]) !== kind))
  ), [frames]);
  const nextRecovery = recovered.find((row) => row.frame > index) ?? recovered[0];
  const nextEstimate = inferred.find((row) => row.frame > index) ?? inferred[0];
  const nextSpell = stats.spells.find(([start]) => start > index) ?? stats.spells[0];
  const [activePass, setActivePass] = useState<number | null>(null);
  function inspectEvent(start: number, release = start) {
    setActivePass(release);
    setLayers((old) => ({ ...old, Ball: true, Players: true }));
    seek(start);
  }
  const passes = stats.clip_stats?.events.filter((e) => e.kind !== 'shot') ?? [];
  const shot = stats.clip_stats?.events.find((e) => e.kind === 'shot' && e.start <= index && index <= e.end);
  const playerShots = stats.clip_stats?.events.filter((e) => e.kind === 'shot' && e.player_id === player) ?? [];
  const atFrame = passes.filter((e) => e.start <= index && index <= e.end);
  const transfer = atFrame.find((e) => e.start === activePass)
    ?? (shot ? undefined : atFrame.find((e) => e.start === index) ?? atFrame[0]);
  const sent = passes.filter((e) => e.player_id === player);
  const received = passes.filter((e) => e.receiver_id === player && e.kind === 'completed');
  const nextGap = lost.find((row) => row.frame > index) ?? lost[0];
  const playerFrames = useMemo(() =>
    player === null ? [] : frames.filter((row) => row.players.some((p) => p.id === player)), [player, frames]);
  const strip = useMemo(() => {
    const palette = { Filtered: '#515b69', Lost: '#e9a058', Recovered: '#ffe46b', Inferred: '#69dcff', Control: '#86baff' };
    const paths = new Map<string, string>();
    let from = 0;
    while (from < frames.length) {
      const color = (row: Frame) => match ? ({C:palette.Control,L:palette.Lost,I:palette.Inferred,R:palette.Recovered,'-':palette.Filtered} as Record<string,string>)[match.flags[row.frame]] : palette[row.owner !== null ? 'Control' : state(row) as keyof typeof palette];
      const fill = color(frames[from]);
      let end = from + 1;
      while (end < frames.length && color(frames[end]) === fill) end++;
      if (fill) paths.set(fill, (paths.get(fill) ?? '') + 'M' + from + ' 0h' + (end-from) + 'v1H' + from + 'Z');
      from = end;
    }
    return Array.from(paths, ([fill,d]) => <path key={fill} d={d} fill={fill} />);
  }, [frames]);
  return (
    <div className={'t1-work' + (large ? ' t1-work-wide' : '')}>
      <div className="t1-view">
        <div
          ref={stage}
          className="t1-stage"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.target !== e.currentTarget) return;
            if (e.key === ' ') {
              e.preventDefault();
              toggle();
            }
            if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
              e.preventDefault();
              seek(index + (e.key === 'ArrowRight' ? 1 : -1));
            }
          }}
        >
          <div className="t1-screen">
            <div
              className="t1-lens"
              style={{
                aspectRatio: clip.width / clip.height,
                width: 'min(100%, ' + (100 * clip.width) / clip.height + 'cqh)',
              }}
            >
              <video
                playsInline
                muted
                preload="auto"
                ref={video}
                src={url(clip, 'video.mp4')}
                aria-label={label(clip) + ' footage'}
                onLoadedMetadata={() => {
                  const seconds = Number(new URLSearchParams(location.search).get('t'));
                  if (Number.isFinite(seconds) && seconds > 0) seek(Math.floor(seconds * clip.fps) - (clip.offset ?? 0));
                }}
                onPlay={() => setPlaying(true)}
                onSeeking={() => setSeeking(true)}
                onSeeked={e => setSeeking(e.currentTarget.seeking)}
                onPause={() => setPlaying(false)}
                onError={() => setError(true)}
              />
              <svg
                className="t1-sight"
                style={{ visibility: seeking ? 'hidden' : 'visible' }}
                viewBox={'0 0 ' + clip.width + ' ' + clip.height}
                onClick={toggle}
                aria-label="Model predictions"
              >
                {guides && f.pitch && <PitchGuides h={f.pitch.h} />}
                {layers.Players && offscreen && (
                  <g pointerEvents="none" className="t1-edge-memory" data-side={offscreen.edge}
                     transform={`translate(${offscreen.edge === 'right' ? clip.width - 182*scale : 10*scale} ${18*scale}) scale(${scale})`}>
                    <rect width="172" height="38" rx="9" fill="#081b28" fillOpacity=".9" />
                    <text x="86" y="26" textAnchor="middle" fill="white" fontSize="19" fontWeight="650">
                      {offscreen.edge === 'left' && '← '}{trackLabel(stats, offscreen.id)} offscreen{offscreen.edge === 'right' && ' →'}
                    </text>
                  </g>
                )}
                {layers.Players && bridge && (
                  <g transform={`translate(${bridge.foot.join(' ')})`} pointerEvents="none"
                     aria-label="Estimated player position" className="t1-player-estimate">
                    <ellipse rx={26*scale} ry={11*scale} fill="#06131c" fillOpacity=".5"
                      stroke="white" strokeWidth={3*scale} strokeDasharray="7 5" />
                    <text y={-17*scale} fontSize={19*scale} textAnchor="middle" fill="white"
                      stroke="#06131c" paintOrder="stroke" strokeWidth={4*scale}>
                      {trackLabel(stats, bridge.id)} estimated
                    </text>
                  </g>
                )}
                {layers.Players &&
                  f.players.map((p) => {
                    const [x, y, w, h] = p.box;
                    const team = p.keeper_team ?? p.team;
                    const color = colors[team] ?? '#fff';
                    const slot = stats.roster?.[p.id];
                    const prefix = team === 'Team A' ? 'A' : team === 'Team B' ? 'B' : '';
                    const number = p.keeper_team ? prefix + ' GK' : team === 'Other' ? '–' : prefix + (slot ?? (prefix ? '' : '–'));
                    const onBall = p.id === carrier?.player_id;
                    const active = p.id === player || onBall;
                    return (
                      <g
                        key={p.id}
                        className="t1-person"
                        data-team={team}
                        data-track={p.id}
                        data-player={slot}
                        data-on-ball={onBall ? carrier.basis : undefined}
                        onClick={(e) => {
                          e.stopPropagation();
                          selectPlayer(p.id);
                        }}
                      >
                        <title>
                          {team} · {trackLabel(stats, p.id)}
                        </title>
                        <rect
                          x={x}
                          y={y}
                          width={w}
                          height={h}
                          fill={active ? color : 'transparent'}
                          fillOpacity={active ? 0.16 : 0}
                          stroke={onBall ? marker : active ? 'white' : color}
                          strokeDasharray={onBall && carrier.basis !== 'control' ? '8 4' : undefined}
                          strokeWidth={(active ? 5 : 3) * scale}
                          rx={4 * scale}
                        />
                        <g
                          transform={
                            'translate(' +
                            Math.min(x, clip.width - (number.length * 14 + 8) * scale) +
                            ' ' +
                            Math.max(0, y - 25 * scale) +
                            ') scale(' +
                            scale +
                            ')'
                          }
                        >
                          <rect width={number.length * 14 + 8} height="25" rx="3" fill={color} />
                          <text x="4" y="20" fill="#070b0e" fontSize="21" fontWeight="800">
                            {number}
                          </text>
                          {onBall && (
                            <path d="M0 -28 H32 L16 -3Z" fill={marker} stroke="#162823" strokeWidth="3" />
                          )}
                        </g>
                      </g>
                    );
                  })}
                {layers.Ball && f.shot_view && (
                  <g className="t1-shot" stroke="#ffcf59" strokeWidth={3 * scale} fill="none" pointerEvents="none">
                    <polyline points={f.shot_view.posts.map((p) => p.join(',')).join(' ')} strokeDasharray="10 6"/>
                    {f.shot_view.peak && (
                      <path transform={`translate(${f.shot_view.peak.join(' ')}) scale(${scale})`} d="M0 -18 L18 0 0 18 -18 0 Z"/>
                    )}
                  </g>
                )}
                {layers.Candidates &&
                  candidates.map(({ bbox: [x, y, w, h], score }, i) => (
                    <g key={i}>
                      <rect
                        x={x}
                        y={y}
                        width={w}
                        height={h}
                        fill="none"
                        stroke="#63daff"
                        strokeWidth={2 * scale}
                      />
                      <text
                        x={x}
                        y={y - 6}
                        stroke="#101620"
                        strokeWidth="3"
                        paintOrder="stroke"
                        fill="#9ceeff"
                        fontSize={22 * scale}
                      >
                        {score.toFixed(2)}
                      </text>
                    </g>
                  ))}
                {trail && (
                  <g fill="none" strokeLinejoin="round" strokeLinecap="round">
                    <polyline points={trail} stroke="#16222d" strokeOpacity=".6" strokeWidth={7 * scale} />
                    <polyline points={trail} stroke="white" strokeWidth={3.5 * scale} />
                  </g>
                )}
                {layers.Ball && ball && (
                  <g fill="none" transform={'translate(' + ball.center.join(' ') + ')'}>
                    {['#172013', f.ball_recovery || f.carrier_peak ? '#ffe46b' : '#a2ff53'].map((color, i) => (
                      <circle
                        key={color}
                        stroke={color}
                        strokeWidth={(i ? 3 : 6) * scale}
                        r={Math.max(...ball.bbox.slice(2)) / 2 + 7 * scale}
                      />
                    ))}
                  </g>
                )}
                {layers.Ball && estimate && (
                  <g
                    className="t1-inferred"
                    pointerEvents="none"
                    transform={'translate(' + estimate.center.join(' ') + ')'}
                  >
                    <circle
                      r={estimate.radius_px + 4 * scale}
                      stroke="#081b28"
                      strokeWidth={5 * scale}
                      fill="#5bdcff33"
                    />
                    <circle
                      r={estimate.radius_px + 4 * scale}
                      stroke="#69dcff"
                      strokeWidth={3 * scale}
                      strokeDasharray={6 * scale + ' ' + 4 * scale}
                      fill="none"
                    />
                    <circle r={3 * scale} fill="#69dcff" stroke="#081b28" strokeWidth={scale} />
                  </g>
                )}
                {showRef && f.reference?.box && (
                  <rect
                    className="t1-reference"
                    x={f.reference.box[0]}
                    y={f.reference.box[1]}
                    width={f.reference.box[2]}
                    height={f.reference.box[3]}
                    stroke="#ff8bfa"
                    strokeWidth={3 * scale}
                    fill="none"
                  />
                )}
              </svg>
            </div>
            <div className="t1-badge" data-state={state(f)}>
              <i />
              {match && f.eligible && frames[index] === base[index] ? pageError ? 'Overlay unavailable' : 'Loading overlay…' : state(f)}
              {ball
                ? ' · ' + ball.score.toFixed(2)
                : estimate?.player_id !== undefined
                  ? ' · Near ' + trackLabel(stats, estimate.player_id)
                  : ''}
            </div>
            {f.eligible &&
              layers.Players &&
              (carrier ? (
                <button
                  className="t1-owner"
                  data-state={carrier.basis}
                  style={{ color: marker }}
                  onClick={() => selectPlayer(carrier.player_id)}
                >
                  {ballLabels[carrier.basis]} · {carrier.team} {trackLabel(stats, carrier.player_id)}
                </button>
              ) : (
                <div className="t1-owner">{noPlayer[f.control?.state ?? ''] ?? 'No clear owner'}</div>
              ))}
            {transfer && layers.Players && layers.Ball && (
              <button
                className="t1-transfer"
                onClick={() => inspectEvent(index === transfer.end ? transfer.start : transfer.end, transfer.start)}
                title={index === transfer.end ? 'Jump to release' : 'Jump to reception'}
              >
                {eventLabels[transfer.kind]} {trackLabel(stats, transfer.player_id)} → {trackLabel(stats, transfer.receiver_id)}
                <ChevronRight size={14} />
              </button>
            )}
            {shot && !transfer && layers.Ball && (
              <button className="t1-transfer" onClick={() => inspectEvent(index === shot.end ? shot.start : shot.end)}>
                {shot.goal_candidate ? 'Possible goal' : 'Shot candidate'} · {index === shot.end ? 'Release' : 'Finish'}
                <ChevronRight size={14} />
              </button>
            )}
            {error && <p role="alert">Playback failed. Try the annotated MP4.</p>}
          </div>
          <div className="t1-controls">
            <div className="t1-seek">
              <svg viewBox={'0 0 ' + frames.length + ' 1'} preserveAspectRatio="none" aria-hidden="true">
                <rect width={frames.length} height="1" fill="#92dc9e" />
                {strip}
              </svg>
              <input
                aria-label="Seek frame"
                type="range"
                min={0}
                max={clip.frames - 1}
                value={index}
                onChange={(e) => seek(+e.target.value)}
              />
            </div>
            <div className="t1-transport">
              <button className="t1-play" aria-label={playing ? 'Pause' : 'Play'} onClick={toggle}>
                {playing ? <Pause size={18} /> : <Play size={18} />}
              </button>
              <button aria-label="Previous frame" onClick={() => seek(index - 1)} disabled={index === 0}>
                <SkipBack size={16} />
              </button>
              <button
                aria-label="Next frame"
                onClick={() => seek(index + 1)}
                disabled={index === clip.frames - 1}
              >
                <SkipForward size={16} />
              </button>
              <span>
                {clip.offset != null ? 'Match ' + clock((clip.offset + index) / clip.fps) : clock(index / clip.fps) + ' / ' + clock(clip.frames / clip.fps)}
              </span>
              <small>
                Frame {index + 1} / {clip.frames}
              </small>
              <select
                aria-label="Playback speed"
                defaultValue="1"
                onChange={(e) => {
                  video.current!.playbackRate = +e.target.value;
                }}
              >
                {[0.25, 0.5, 1, 1.5, 2].map((speed) => (
                  <option key={speed} value={speed}>
                    {speed}×
                  </option>
                ))}
              </select>
              <button
                aria-label="Fullscreen"
                onClick={() =>
                  document.fullscreenElement ? document.exitFullscreen() : stage.current?.requestFullscreen()
                }
              >
                <Expand size={17} />
              </button>
            </div>
          </div>
        </div>
        <T1Ask key={clip.id + '/' + player} clip={clip} frame={index} player={player}
          label={trackLabel(stats, player)} events={!!stats.clip_stats} provider={provider} setProvider={setProvider}
          clear={() => { stopReplay(); setPlayer(null); }} stop={stopReplay} replay={playMoments} />
        {match && <p className="t1-note">One match timeline · Select a player to follow their linked sightings. Uncertain returns keep separate IDs.</p>}
        {stats.kits && (
          <div className="t1-kit-key" aria-label="Team key">
            {Object.entries(stats.kits).map(([name, swatch]) => (
              <span key={name} style={{ color: colors[name] }}>
                <i title="Estimated shirt color" style={{ background: swatch, borderColor: colors[name] }} />
                {name} · {f.players.filter((p) => (p.keeper_team ?? p.team) === name).length}
              </span>
            ))}
            <span style={{ color: colors.Other }}>
              Other · {f.players.filter((p) => !p.keeper_team && p.team === 'Other').length}
            </span>
            <span>Unknown · {f.players.filter((p) => p.team === 'Unknown').length}</span>
          </div>
        )}
        <div className="t1-legend">
          {['Observed', 'Recovered', 'Inferred', 'Lost', 'Filtered', 'Possession'].map((name, i) => (
            <span key={name}>
              <i
                style={{ background: ['#92dc9e', '#ffe46b', '#69dcff', '#e9a058', '#515b69', '#86baff'][i] }}
              />
              {name}
            </span>
          ))}
          {nextSpell && (
            <button onClick={() => inspectEvent(nextSpell[0])}>
              Next possession <ChevronRight size={14} />
            </button>
          )}
          {nextRecovery && (
            <button
              onClick={() => {
                setLayers((old) => ({ ...old, Ball: true }));
                seek(nextRecovery.frame);
              }}
            >
              Next recovery <ChevronRight size={14} />
            </button>
          )}
          {nextEstimate && (
            <button
              onClick={() => {
                setLayers((old) => ({ ...old, Ball: true }));
                seek(nextEstimate.frame);
              }}
            >
              Next estimate <ChevronRight size={14} />
            </button>
          )}
          {nextGap && (
            <button onClick={() => seek(nextGap.frame)}>
              Next gap <ChevronRight size={14} />
            </button>
          )}
        </div>
        <div className="t1-layers">
          {(Object.keys(layers) as (keyof typeof layers)[]).map((k) => (
            <button
              key={k}
              aria-pressed={layers[k]}
              onClick={() => setLayers((old) => ({ ...old, [k]: !old[k] }))}
            >
              {k}
            </button>
          ))}
          <button aria-pressed={guides} onClick={() => setGuides(!guides)}>
            Pitch lines
          </button>
          <button
            onClick={() => {
              setGuides(false);
              setShowRef(false);
              setLayers({ Players: false, Ball: false, Trail: false, Candidates: false });
            }}
          >
            Clear all
          </button>
        </div>
        {transfer?.observed_frames != null && layers.Ball && layers.Players && (
          <p className="t1-note t1-flight-evidence">
            Ball seen in {transfer.observed_frames} of {transfer.end - transfer.start + 1} frames ·{' '}
            {transfer.reception === 'touch' ? 'One-touch reception' : 'Receiver gained control'}
            {transfer.ground_evidence && ' · Ball travel checked on the pitch map'}
            {!!transfer.max_gap && ' · Longest gap ' + (transfer.max_gap / clip.fps).toFixed(2) + 's'}
          </p>
        )}
        {shot && layers.Ball && (
          <p className="t1-inference-note">
            {shot.basis === 'visual'
              ? 'Gold outlines the estimated goal. The diamond marks a possible ball position during the shot.'
              : 'The ball moved quickly toward the goal line on the pitch map.'}
          </p>
        )}
        {f.contact_ball !== undefined && (
          <p className="t1-inference-note">
            {f.penalty_mark ? 'A sudden jump to a stationary penalty mark was excluded from possession.' : f.contact_ball
              ? 'The pass analysis selected another detector box along the ball’s path.'
              : 'The detection jumped away from the ball’s path and was excluded from possession.'}
          </p>
        )}
        {f.carrier_peak && (
          <p className="t1-inference-note">
            Ball candidate found near {trackLabel(stats, f.carrier_peak.player_id)} using the video and recent touches. Possession remains unconfirmed.
          </p>
        )}
        {f.ball_recovery && f.contact_ball === undefined && (
          <p className="t1-inference-note">
            Recovered from the{' '}
            {f.ball_recovery.pixel_search ? 'a native-resolution search between sightings' :
              f.ball_recovery.flight_extension ? 'a colour match along the flight path' :
              f.ball_recovery.motion_search ? 'a colour match between two sightings' :
              f.ball_recovery.visual_component ? 'ball colour and motion path' :
              f.ball_recovery.view === 'wide' ? '1920 × 1080 search' :
              f.ball_recovery.view === 'local' ? 'zoomed search' :
              f.ball_recovery.view === 'reverse' ? 'reverse scan' :
              f.ball_recovery.scale === 1280 ? 'higher-resolution pass' : 'original candidate list'} using
            nearby detections. {f.ball_recovery.both && 'Both scales found a candidate here.'}
          </p>
        )}
        {estimate && (
          <p className="t1-inference-note">
            <strong>
              Ball inferred{estimate.player_id !== undefined ? ' near ' + trackLabel(stats, estimate.player_id) : ''}
            </strong>{' '}
            · {(Math.abs(index - estimate.anchor) / clip.fps).toFixed(2)}s{' '}
            {index < estimate.anchor ? 'before reacquisition' : 'since detection'}.{' '}
            {
              {
                possession: 'The ball stayed close to this player before the gap.',
                proximity: 'The ball followed this player for ' + estimate.support + ' observed frames.',
                carrier: 'The ball was near the same player before and after this gap.',
                screened: 'The ball path entered this player’s box near their feet.',
                interpolated: 'Estimated between detections using camera and ball motion.',
                predicted: 'Projected from the last ' + estimate.support + ' detections.',
                backcast: 'Projected backward from the next ' + estimate.support + ' detections.',
              }[estimate.basis]
            }
            {estimate.blocker !== undefined && ' Possible occlusion by ' + trackLabel(stats, estimate.blocker) + '.'}
          </p>
        )}
        {stats.references && reviewed.length > 0 && (
          <section className="t1-checks">
            <h3>
              Detection checks <small>{stats.references.split}</small>
            </h3>
            <p>
              {reviewHits} of {stats.references.visible} visible balls matched · {reviewDetections} detections
              across {stats.references.eligible} reviewed frames
            </p>
            <p className="t1-note">
              Precision {ratio(reviewHits, reviewDetections)} · Recall{' '}
              {ratio(reviewHits, stats.references.visible)} · F1{' '}
              {ratio(2 * reviewHits, reviewDetections + stats.references.visible)} on these labels only. A
              match is within 1% of the image diagonal. Checks use the selected box after contact filtering.
              Inferred positions and gold shot markers are excluded.
            </p>
            <div>
              <button onClick={() => showNext(reviewed)}>Next reviewed frame</button>
              {missed.length > 0 && <button onClick={() => showNext(missed)}>Next reviewed miss</button>}
              {showRef && <button onClick={() => setShowRef(false)}>Hide reference</button>}
            </div>
            {showRef && (
              <p>
                <i />
                {!f.reference
                  ? 'No reference on this frame'
                  : !f.reference.box
                    ? 'Reviewer marked the ball absent'
                    : matchesReference(f)
                      ? 'Human box · matched'
                      : 'Human box · missed'}
              </p>
            )}
          </section>
        )}
        <section className="t1-readout">
          <h3>
            {player === null ? 'Frame details' : 'Player ' + trackLabel(stats, player) + ' · ' + (who?.keeper_team ?? who?.team ?? (bridge ? 'Estimated position' : 'Out of view'))}
          </h3>
          {player !== null ? (
            <>
              <button aria-label="Clear player" onClick={() => { stopReplay(); setPlayer(null); }}>
                <X size={16} />
              </button>
              {bridge && <p className="t1-note">
                The dashed ring estimates the player’s position between two sightings.
                It adds no time in possession.{' '}
                <button className="t1-jump" onClick={() => seek(bridge.end)}>Go to next sighting</button>
              </p>}
              {offscreen && <p className="t1-note">
                Last seen on the {offscreen.edge}. Holding {trackLabel(stats, offscreen.id)} until the player returns.
              </p>}
              <p>
                {sighting?.[2] ?? playerFrames.length} frames visible
                {stats.clip_stats && ` · ${controlled} control frames`}
                {who?.kit_samples !== undefined && ' · ' + who.kit_samples + ' kit samples'}
              </p>
              {stats.clip_stats ? <p className="t1-player-stats">
                {(controlled / clip.fps).toFixed(2)}s in control ·{' '}
                {sent.filter((e) => e.kind === 'completed').length}{!stats.clean_fusion && '/'+sent.length} passes completed ·{' '}
                {received.length} received ·{' '}
                {passes.filter((e) => e.kind === 'intercepted' && e.receiver_id === player).length} interceptions ·{' '}
                {playerShots.length} shot candidates
              </p> : <p>This recording has track sightings only. Event statistics are unavailable.</p>}
              {stats.roster?.[player] != null && (
                <p className="t1-note">This number can be reused later. Stats and Ask follow only this player’s linked sightings.</p>
              )}
              {stats.roster?.[player] == null && !stats.keeper_ids?.includes(player) && (
                <p className="t1-note">Temporary track. No reliable roster match yet. Stats cover this track only.</p>
              )}
              {returns.map(r => (
                <div key={r.to} className="t1-return">
                  <span>{r.reason === 'cut' ? 'Camera break' : r.edge ? (r.edge === 'right' ? 'Right edge' : 'Left edge') : r.reason === 'pan' ? 'Edge of view' : 'Track rejoined'} · {((r.to-r.from)/clip.fps).toFixed(2)}s apart</span>
                  <button className="t1-jump" onClick={() => seek(r.from)}>Last sighting <span>{(r.from / clip.fps).toFixed(2)}s</span></button>
                  <button className="t1-jump" onClick={() => seek(r.to)}>Player returns <span>{(r.to / clip.fps).toFixed(2)}s</span></button>
                </div>
              ))}
              {playerFrames.map((row) => {
                if (returns.some(r => r.to === row.frame)) return null;
                const missed = row.players.find((p) => p.id === player)?.reacquired_after;
                return missed ? (
                  <button className="t1-jump" key={row.frame} onClick={() => seek(Math.max(0, row.frame - missed - 5))}>
                    <CirclePlay size={15} /> Rejoined after {missed} missed {missed === 1 ? 'frame' : 'frames'}
                    <span>{(row.frame / clip.fps).toFixed(2)}s</span>
                  </button>
                ) : null;
              })}
              {passes
                .filter((e) => e.player_id === player || e.receiver_id === player)
                .map((e) => (
                  <button
                    className="t1-jump"
                    key={e.start}
                    onClick={() => seek(e.player_id === player ? e.start : e.end)}
                  >
                    <CirclePlay size={15} /> {eventLabels[e.kind]} {trackLabel(stats, e.player_id)} → {trackLabel(stats, e.receiver_id)}
                    <span>{((e.player_id === player ? e.start : e.end) / clip.fps).toFixed(2)}s</span>
                  </button>
                ))}
              {stats.kit_splits?.includes(player) && (
                <p className="t1-note">
                  The kit changes on this track. Its ID may have switched players during a crossing.
                </p>
              )}
              {who && (
                <p>
                  Foot position · {Math.round(who.foot[0])}, {Math.round(who.foot[1])} px
                  {who.residual_px_s &&
                    ' · Camera-adjusted motion ' + Math.round(Math.hypot(...who.residual_px_s)) + ' px/s'}
                </p>
              )}
              <button className="t1-jump" onClick={() => seek(sighting?.[0] ?? playerFrames[0]?.frame ?? index)}>
                Jump to first appearance
              </button>
            </>
          ) : (
            <>
              <p>
                {f.players.length} player boxes · {Math.round(f.grass * 100)}% grass · {candidates.length}{' '}
                ball candidates
                {f.control && ' · ' + f.control.state.replaceAll('_', ' ')}
                {f.control?.source === 'feet' && ' · close to feet across frames'}
                {f.control?.distance_m != null &&
                  ' · nearest player ' + f.control.distance_m.toFixed(2) + ' m'}
              </p>
              <p className="t1-note">
                {ball && 'Ball center · ' + ball.center.map((n) => Math.round(n)).join(', ') + ' px. '}
                Click a player box to inspect its track. Ball scores show model confidence.
              </p>
            </>
          )}
        </section>
      </div>
      <div className="t1-side">
        <T1Pitch
          roster={stats.roster}
          mapping={match?.mapped}
          frames={frames}
          index={index}
          fps={clip.fps}
          gameplay={stats.gameplay}
          selected={player}
          colors={colors}
          layers={layers}
          onSelect={selectPlayer}
          seek={seek}
          large={large}
          onResize={() => setLarge(!large)}
        />
        <ClipStats clip={clip} stats={stats} seek={inspectEvent} />
        <MetricsPanel clip={clip} stats={stats} seek={seek} />
      </div>
    </div>
  );
}

function Playback({ clip, ...playback }: { clip: Clip } & SectionPlayback) {
  const [frames, setFrames] = useState<Frame[]>([]);
  const [metrics, setMetrics] = useState<Metrics>();
  const [error, setError] = useState('');
  useEffect(() => {
    if (clip.status !== 'ready') return;
    let active = true;
    request(url(clip, 'tracks.json'), timeline.extend({summary}), {cache:'no-store'})
      .then((result) => {
        if (
          result.frames.length !== clip.frames ||
          result.source_sha256 !== clip.sha256 ||
          result.frames.some((f, i) => f.frame !== i)
        )
          throw new Error('Predictions do not match the clip.');
        if (active) {
          setFrames(result.frames);
          setMetrics(result.summary);
        }
      })
      .catch((e) => {
        if (active) setError(e.message);
      });
    return () => {
      active = false;
    };
  }, [clip.id, clip.status, clip.frames, clip.sha256]);
  if (error || clip.status === 'error')
    return (
      <p className="t1-wait" role="alert">
        {error || 'This clip could not be processed.'} Choose another clip or retry the batch.
      </p>
    );
  if (!frames.length || !metrics)
    return (
      <p className="t1-wait" role="status">
        {clip.status === 'ready'
          ? 'Loading predictions…'
          : clip.status === 'pending'
            ? 'Queued for T1 processing.'
            : 'Processing video and player tracks…'}{' '}
        This page updates automatically.
      </p>
    );
  return <Viewer clip={clip} stats={metrics} frames={frames} {...playback} />;
}

const matchIndex = z.object({
  source_sha256: z.string(), pages: z.array(point), mapped: z.string(), flags: z.string(),
  players: z.record(z.string(), z.tuple([z.number(), z.number(), z.number()])),
});
type MatchIndex = z.infer<typeof matchIndex>;

function MatchPlayback({ clip }: { clip: Clip }) {
  const [data, setData] = useState<MatchIndex>();
  const [metrics, setMetrics] = useState<Metrics>();
  const [error, setError] = useState('');
  useEffect(() => {
    let live = true;
    let generation = 0;
    const refresh = async () => {
      const token = ++generation;
      try {
        const [result, current] = await Promise.all([
          request(url(clip, 'unified/index'), matchIndex, {cache:'no-store'}),
          request(url(clip, 'summary'), z.object({sha256:z.string(), summary}), {cache:'no-store'}),
        ]);
        if (!live || token !== generation) return;
        if (current.sha256 !== clip.sha256 || result.source_sha256 !== clip.sha256 ||
            result.flags.length !== clip.frames || result.mapped.length !== clip.frames ||
            Object.keys(current.summary.roster ?? {}).some(id => !result.players[id]))
          throw new Error('Match timeline changed. Reload the match.');
        setData(old => old && JSON.stringify(old) === JSON.stringify(result) ? old : result);
        setMetrics(current.summary);
        setError('');
      } catch (e) {
        if (live && token === generation) setError(e instanceof Error ? e.message : 'Unable to refresh match.');
      }
    };
    void refresh();
    window.addEventListener('focus', refresh);
    return () => { live = false; window.removeEventListener('focus', refresh); };
  }, [clip]);
  const frames = useMemo(() => data ? Array.from(data.flags, (flag, i): Frame => ({
    frame:i, eligible:flag !== '-', grass:0, pan:[0,0], players:[], candidates:[],
    ball:null, nearest:null, owner:null, streak:0,
  })) : [], [data]);
  if (!data || !metrics) return <p>{error || 'Loading match…'}</p>;
  return <Viewer key={metrics.tracks} clip={clip} stats={metrics} frames={frames} match={data} />;
}

function Compare({ clips, choose, close }: { clips: Clip[]; choose: (c: Clip) => void; close: () => void }) {
  const [order, setOrder] = useState('library');
  const ready = clips.filter((c) => c.summary);
  const total = ready.reduce((n, c) => n + c.summary!.gameplay, 0);
  const observed = ready.reduce((n, c) => n + detected(c.summary!), 0);
  const baseline = ready.reduce((n, c) => n + c.summary!.kalman_observed, 0);
  const ordered =
    order === 'library'
      ? clips
      : [...clips].sort((a, b) => {
          if (a.summary?.coverage == null) return b.summary?.coverage == null ? 0 : 1;
          if (b.summary?.coverage == null) return -1;
          return (order === 'lowest' ? 1 : -1) * (coverage(a.summary)! - coverage(b.summary)!);
        });
  return (
    <section className="t1-analysis t1-compare">
      <div className="t1-heading">
        <div>
          <span className="t1-model">T1 · {ready.length} clips ready</span>
          <h2>Compare clips</h2>
          <p>
            T1 detected a ball before contact filtering on {observed.toLocaleString()} of {total.toLocaleString()} gameplay frames (
            {ratio(observed, total)}). Kalman coverage was {ratio(baseline, total)}.
          </p>
        </div>
        <div className="t1-actions">
          <select aria-label="Clip order" value={order} onChange={(e) => setOrder(e.target.value)}>
            <option value="library">Library order</option>
            <option value="lowest">Lowest coverage</option>
            <option value="highest">Highest coverage</option>
          </select>
          <button onClick={close}>Back to video</button>
        </div>
      </div>
      <p className="t1-note">
        Select a clip to play it. Coverage measures how often a box was selected. Correctness requires human
        labels.
      </p>
      <div className="t1-table">
        <table>
          <thead>
            <tr>
              {[
                'Clip',
                'T1',
                'Completed passes',
                'Interceptions',
                'Shot candidates',
                'Possible goals',
                'Control time',
                'Kalman',
                'Observed / eligible',
                'Recovered',
                'Inferred',
                'With estimates',
                'Filtered',
                'Boxes',
                'Roster numbers used',
                'Spells',
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ordered.map((c) => (
              <tr key={c.id}>
                <td>
                  <button onClick={() => choose(c)}>
                    <CirclePlay size={15} />
                    {source(c)} · {label(c)}
                  </button>
                </td>
                {c.summary ? (
                  <>
                    <td>{pct(coverage(c.summary))}</td>
                    <td>
                      {c.summary.clip_stats?.events.filter((e) => e.kind === 'completed').length ?? '—'}
                    </td>
                    <td>{c.summary.clip_stats?.events.filter((e) => e.kind === 'intercepted').length ?? '—'}</td>
                    <td>
                      {c.summary.clip_stats?.flight_frames || c.summary.clip_stats?.visual_review
                        ? c.summary.clip_stats.events.filter((e) => e.kind === 'shot').length
                        : '—'}
                    </td>
                    <td>{c.summary.clip_stats?.visual_review ? c.summary.clip_stats.events.filter((e) => e.goal_candidate).length : '—'}</td>
                    <td>{(c.summary.possession_frames / c.fps).toFixed(2)}s</td>
                    <td>{ratio(c.summary.kalman_observed, c.summary.gameplay)}</td>
                    <td>
                      {detected(c.summary)} / {c.summary.gameplay}
                    </td>
                    <td>{(c.summary.recovered ?? 0) + (c.summary.carrier_search?.visual ?? 0)}</td>
                    <td>{c.summary.estimated ?? 0}</td>
                    <td>{ratio(detected(c.summary) + (c.summary.estimated ?? 0), c.summary.gameplay)}</td>
                    <td>{c.frames - c.summary.gameplay}</td>
                    <td>{c.summary.boxes.toLocaleString()}</td>
                    <td>{c.summary.roster ? new Set(Object.values(c.summary.roster)).size : '—'}</td>
                    <td>{c.summary.spells.length}</td>
                  </>
                ) : (
                  <td colSpan={15}>{c.status}</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function ComputerVision() {
  const [clips, setClips] = useState<Clip[]>([]);
  const [compare, setCompare] = useState(false);
  const [query, setQuery] = useState('');
  const [group, setGroup] = useState('All');
  const [selected, setSelected] = useState(new URLSearchParams(location.search).get('clip') || 'test_match');
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true,
      timer: number;
    async function refresh() {
      try {
        const result = await request('/api/cv/t1/catalog', catalog);
        if (!active) return;
        setClips(result.clips);
        setError('');
        if (result.clips.every((c) => c.status === 'ready')) return;
      } catch (e) {
        if (active) setError(e instanceof Error ? e.message : 'Unable to load clips.');
      }
      if (active) timer = window.setTimeout(refresh, 10000);
    }
    void refresh();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, []);
  const chosen = clips.find((c) => c.id === selected) ?? clips[0];
  const filtered = clips.filter(
    (c) =>
      (group === 'All' || group === c.group) &&
      (c.id + ' ' + label(c)).toLowerCase().includes(query.trim().toLowerCase()),
  );
  const idx = filtered.indexOf(chosen);
  const ready = clips.filter((c) => c.status === 'ready').length;
  function choose(c: Clip) {
    setCompare(false);
    setSelected(c.id);
    history.replaceState(null, '', '/computer-vision?clip=' + encodeURIComponent(c.id));
    document.getElementById('t1-' + c.id)?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  return (
    <main className="t1">
      <div className="t1-top">
        <a href="/" className="t1-logo">
          <ScanLine size={25} />
          TactiqAI
        </a>
        <h1>Computer Vision</h1>
        <a href="/?evaluation=m33">CV Lab</a>
        <a href="/">
          <ArrowLeft size={15} /> Match Intelligence
        </a>
      </div>
      {error && (
        <p className="t1-wait" role="alert">
          {error} Retrying…
        </p>
      )}
      {!clips.length && !error && <p className="t1-wait">Loading clip library…</p>}
      {chosen && (
        <div className="t1-body">
          <aside className="t1-library">
            <h2>
              <ListVideo size={18} /> Clip library{' '}
              <small>
                {ready}/{clips.length} ready
              </small>
            </h2>
            <div className="t1-filters">
              <label>
                <Search size={15} />
                <input
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Find clip"
                  aria-label="Find clip"
                />
              </label>
              <select aria-label="Source group" value={group} onChange={(e) => setGroup(e.target.value)}>
                {['All', ...new Set(clips.map((c) => c.group))].map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
            </div>
            <button
              className="t1-compare-button"
              aria-pressed={compare}
              onClick={() => setCompare((old) => !old)}
            >
              {compare ? 'Back to clip' : 'Compare clips'}
            </button>
            <div className="t1-list">
              {!filtered.length && <p>No clips match this search.</p>}
              {filtered.map((c) => (
                <button
                  key={c.id}
                  id={'t1-' + c.id}
                  title={c.id}
                  aria-current={c.id === chosen.id}
                  onClick={() => choose(c)}
                >
                  <span className="t1-thumb">
                    {c.status === 'ready' ? (
                      <img alt="" loading="lazy" src={url(c, 'poster.jpg')} />
                    ) : (
                      <Focus size={16} />
                    )}
                    <small>{clock(c.frames / c.fps)}</small>
                  </span>
                  <span>
                    <b>{label(c)}</b>
                    <small>
                      {source(c)} · {c.summary ? pct(coverage(c.summary)) : c.status}
                    </small>
                  </span>
                </button>
              ))}
            </div>
            <a className="t1-back" href="/">
              Pre-annotated SoccerTrack <ChevronRight size={14} />
            </a>
          </aside>
          {compare ? (
            <Compare clips={filtered} choose={choose} close={() => setCompare(false)} />
          ) : (
            <section className="t1-analysis">
              <div className="t1-heading">
                <div>
                  <span className="t1-model">T1 · M32 fine-tuned</span>
                  <h2>{label(chosen)}</h2>
                  <p>
                    {source(chosen)} · {chosen.width} × {chosen.height} · {+chosen.fps.toFixed(3)} fps ·{' '}
                    {chosen.frames} frames
                  </p>
                </div>
                <div className="t1-actions">
                  {chosen.status === 'ready' && chosen.group !== 'Full match' && (
                    <a href={url(chosen, 'tracking.mp4')} download>
                      <Download size={16} /> Annotated MP4
                    </a>
                  )}
                  <button
                    aria-label="Previous clip"
                    disabled={idx <= 0}
                    onClick={() => choose(filtered[idx - 1])}
                  >
                    <ChevronLeft size={18} />
                  </button>
                  <button
                    aria-label="Next clip"
                    disabled={idx + 1 >= filtered.length}
                    onClick={() => choose(filtered[idx + 1])}
                  >
                    <ChevronRight size={18} />
                  </button>
                </div>
              </div>
              {chosen.group === 'Full match' ? <MatchPlayback clip={chosen} key={chosen.id} /> : <Playback clip={chosen} key={chosen.id} />}
            </section>
          )}
        </div>
      )}
    </main>
  );
}
