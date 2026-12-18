import { useCallback, useEffect, useRef, useState } from 'react';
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
import { pitchSchema, PitchGuides, T1Pitch } from './T1Pitch';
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
    z.object({ id: z.number(), team: z.string(), box, foot: point, residual_px_s: point.nullable() }),
  ),
  ball: candidate.nullable(),
  ball_estimate: z
    .object({
      center: point,
      radius_px: z.number().positive(),
      player_id: z.number(),
      basis: z.enum(['possession', 'proximity']),
      support: z.number(),
      anchor: z.number(),
    })
    .optional(),
  candidates: z.array(candidate),
  reference: z.object({ box: box.nullable(), matched: z.boolean() }).optional(),
  nearest: z.number().nullable(),
  owner: z.number().nullable(),
  streak: z.number(),
});
const summary = z.object({
  filtered_frames: z.array(z.number()),
  gameplay: z.number(),
  observed: z.number(),
  estimated: z.number().optional(),
  coverage: z.number().nullable(),
  kalman_observed: z.number(),
  boxes: z.number(),
  tracks: z.number(),
  short_tracks: z.number(),
  longest_streak: z.number(),
  possession_frames: z.number(),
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
  clip.group === 'Originals'
    ? clip.id.replaceAll('_', ' ').replace(/\b\w/g, (c) => c.toUpperCase())
    : clip.id.slice(-11).replace(/(\d\d)_(\d\d)_(\d\d)_(\d\d)/, '$1:$2 – $3:$4');
const source = (c: Clip) => (c.group === 'Originals' ? 'Original' : c.group);
const state = (f: Frame) =>
  !f.eligible ? 'Filtered' : f.ball ? 'Observed' : f.ball_estimate ? 'Inferred' : 'Lost';

function path(frames: Frame[], index: number, fps: number) {
  const points: string[] = [];
  let dx = 0,
    dy = 0;
  for (let i = index; i >= 0 && index - i < Math.round(fps); i--) {
    const f = frames[i],
      prev = frames[i - 1];
    if (!f.ball) break;
    const [x, y] = f.ball.center;
    points.push([x + dx, y + dy].join(','));
    if (
      !prev?.ball ||
      Math.hypot(x - prev.ball.center[0] - f.pan[0], y - prev.ball.center[1] - f.pan[1]) > 64
    )
      break;
    dx += f.pan[0];
    dy += f.pan[1];
  }
  return points.join(' ');
}

function MetricsPanel({ clip, stats, seek }: { clip: Clip; stats: Metrics; seek: (index: number) => void }) {
  const gaps = [...stats.gaps].sort((a, b) => b[1] - b[0] - (a[1] - a[0]));
  const refs = stats.references;
  return (
    <aside className="t1-metrics">
      <section>
        <h3>Observed ball coverage</h3>
        <strong className="t1-figure">{pct(stats.coverage)}</strong>
        <p>
          {stats.observed} of {stats.gameplay} gameplay frames
        </p>
        <div className="t1-bar">
          <span style={{ width: pct(stats.coverage ?? 0) }} />
        </div>
        <dl>
          <dt>Kalman baseline</dt>
          <dd>{ratio(stats.kalman_observed, stats.gameplay)}</dd>
          <dt>Inferred frames</dt>
          <dd>{stats.estimated ?? 0}</dd>
          <dt>Including estimates</dt>
          <dd>{ratio(stats.observed + (stats.estimated ?? 0), stats.gameplay)}</dd>
          <dt>Still lost</dt>
          <dd>{stats.gameplay - stats.observed - (stats.estimated ?? 0)}</dd>
          <dt>Filtered out</dt>
          <dd>
            {clip.frames - stats.gameplay} / {clip.frames}
          </dd>
        </dl>
        <p className="t1-note">
          Dashed blue rings mark estimates near a tracked player. Only detections count toward observed
          coverage.
        </p>
      </section>
      <section>
        <h3>Players &amp; possession</h3>
        <dl>
          <dt>Player boxes</dt>
          <dd>{stats.boxes.toLocaleString()}</dd>
          <dt>Track IDs</dt>
          <dd>{stats.tracks}</dd>
          <dt>Possession spells</dt>
          <dd>{stats.spells.length}</dd>
          <dt>Longest proximity</dt>
          <dd>{stats.longest_streak} frames</dd>
        </dl>
        {stats.spells.map(([start, end, id]) => (
          <button className="t1-jump" key={start} onClick={() => seek(start)}>
            <CirclePlay size={16} /> #{id} · {(start / clip.fps).toFixed(2)}–
            {((end + 1) / clip.fps).toFixed(2)}s
          </button>
        ))}
        <p className="t1-note">
          A player must stay closest within 45 px for 40 consecutive frames. IDs can change after occlusion.
        </p>
      </section>
      <section>
        <h3>Longest detection gaps</h3>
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
        <p>Shirt estimates by box</p>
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
          {stats.short_tracks} tracks lasted at most 3 frames. Possession was assigned for{' '}
          {stats.possession_frames} frames.
        </p>
        {refs ? (
          <p>
            On {refs.eligible} eligible {refs.split} labels, {refs.correct} of {refs.visible} visible balls
            had a selected center within 1% of the frame diagonal. These sparse labels cannot establish
            continuous accuracy.
          </p>
        ) : (
          <p>No scored reference labels on this clip. Accuracy is unmeasured.</p>
        )}
      </details>
    </aside>
  );
}

function Viewer({ clip, stats, frames }: { clip: Clip; stats: Metrics; frames: Frame[] }) {
  const video = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const [playing, setPlaying] = useState(false),
    [error, setError] = useState(false),
    [index, setIndex] = useState(0);
  const [player, setPlayer] = useState<number | null>(null);
  const [large, setLarge] = useState(false);
  const [guides, setGuides] = useState(false);
  function selectPlayer(id: number) {
    video.current?.pause();
    setPlayer(id === player ? null : id);
  }
  const [showRef, setShowRef] = useState(false);
  const [layers, setLayers] = useState({ Players: true, Ball: true, Trail: true, Candidates: false });
  const f = frames[index],
    ball = f.ball,
    estimate = ball ? undefined : f.ball_estimate,
    who = f.players.find((p) => p.id === player);
  const trail = layers.Trail && layers.Ball ? path(frames, index, clip.fps) : '';
  const scale = Math.max(0.62, clip.height / 1080);
  const seek = useCallback(
    (n: number) => {
      const v = video.current;
      if (!v) return;
      v.pause();
      const target = Math.min(clip.frames - 1, Math.max(0, n));
      v.currentTime = (target + 0.25) / clip.fps;
      setIndex(target);
    },
    [clip.frames, clip.fps],
  );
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
  const reviewed = frames.filter((r) => r.reference);
  const missed = reviewed.filter((r) => r.reference?.box && !r.reference.matched);
  function showNext(rows: Frame[]) {
    const target = rows.find((r) => r.frame > index) ?? rows[0];
    setShowRef(true);
    setLayers((l) => ({ ...l, Ball: true }));
    seek(target.frame);
  }
  const lost = frames.filter((row, i) => state(row) === 'Lost' && (!i || state(frames[i - 1]) !== 'Lost'));
  const inferred = frames.filter((row) => row.ball_estimate?.anchor === row.frame - 1);
  const nextEstimate = inferred.find((row) => row.frame > index) ?? inferred[0];
  const nextGap = lost.find((row) => row.frame > index) ?? lost[0];
  const playerFrames =
    player === null ? [] : frames.filter((row) => row.players.some((p) => p.id === player));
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
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
                onError={() => setError(true)}
              />
              <svg
                className="t1-sight"
                viewBox={'0 0 ' + clip.width + ' ' + clip.height}
                onClick={toggle}
                aria-label="Model predictions"
              >
                {guides && f.pitch && <PitchGuides h={f.pitch.h} />}
                {layers.Players &&
                  f.players.map((p) => {
                    const [x, y, w, h] = p.box,
                      color = colors[p.team] ?? '#fff',
                      number = (p.team === 'Referee' ? 'REF ' : '') + p.id;
                    const active = p.id === player || p.id === f.owner;
                    return (
                      <g
                        key={p.id}
                        className="t1-person"
                        onClick={(e) => {
                          e.stopPropagation();
                          selectPlayer(p.id);
                        }}
                      >
                        <title>
                          {p.team} · Track {p.id}
                        </title>
                        <rect
                          x={x}
                          y={y}
                          width={w}
                          height={h}
                          fill={active ? color : 'transparent'}
                          fillOpacity={active ? 0.16 : 0}
                          stroke={active ? '#baff7c' : color}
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
                          {p.id === f.owner && (
                            <path d="M0 -28 H32 L16 -3Z" fill="#c5ff75" stroke="#162823" strokeWidth="3" />
                          )}
                        </g>
                      </g>
                    );
                  })}
                {layers.Candidates &&
                  f.candidates.map(({ bbox: [x, y, w, h], score }, i) => (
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
                    {['#172013', '#a2ff53'].map((color, i) => (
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
              {state(f)}
              {ball ? ' · ' + ball.score.toFixed(2) : estimate ? ' · Near #' + estimate.player_id : ''}
            </div>
            {f.owner !== null && <div className="t1-owner">Possession #{f.owner}</div>}
            {error && <p role="alert">Playback failed. Try the annotated MP4.</p>}
          </div>
          <div className="t1-controls">
            <div className="t1-seek">
              <svg viewBox={'0 0 ' + frames.length + ' 1'} preserveAspectRatio="none" aria-hidden="true">
                <rect width={frames.length} height="1" fill="#92dc9e" />
                {stats.filtered_frames.map((n) => (
                  <rect key={n} x={n} width="1" height="1" fill="#515b69" />
                ))}
                {stats.gaps.map(([a, b]) => (
                  <rect key={a} x={a} width={b - a + 1} height="1" fill="#e9a058" />
                ))}
                {frames
                  .filter((row) => row.ball_estimate)
                  .map((row) => (
                    <rect key={row.frame} x={row.frame} width="1" height="1" fill="#69dcff" />
                  ))}
                {stats.spells.map(([a, b]) => (
                  <rect key={a} x={a} width={b - a + 1} height="1" fill="#86baff" />
                ))}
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
                {clock(index / clip.fps)} / {clock(clip.frames / clip.fps)}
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
        <div className="t1-legend">
          {['Observed', 'Inferred', 'Lost', 'Filtered', 'Possession'].map((name, i) => (
            <span key={name}>
              <i style={{ background: ['#92dc9e', '#69dcff', '#e9a058', '#515b69', '#86baff'][i] }} />
              {name}
            </span>
          ))}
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
        {estimate && (
          <p className="t1-inference-note">
            <strong>Ball inferred near #{estimate.player_id}</strong> ·{' '}
            {((index - estimate.anchor) / clip.fps).toFixed(2)}s since detection.{' '}
            {estimate.basis === 'possession'
              ? 'This track held possession before the gap.'
              : 'The ball followed this player for ' + estimate.support + ' observed frames.'}
          </p>
        )}
        {stats.references && reviewed.length > 0 && (
          <section className="t1-checks">
            <h3>
              Human checks <small>{stats.references.split}</small>
            </h3>
            <p>
              {stats.references.correct} of {stats.references.visible} visible balls matched ·{' '}
              {stats.references.observed} detections across {stats.references.eligible} reviewed frames
            </p>
            <p className="t1-note">
              Precision {ratio(stats.references.correct, stats.references.observed)} · Recall{' '}
              {ratio(stats.references.correct, stats.references.visible)} · F1{' '}
              {ratio(2 * stats.references.correct, stats.references.observed + stats.references.visible)} on
              these labels only. A match is within 1% of the image diagonal.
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
                    : f.reference.matched
                      ? 'Human box · matched'
                      : 'Human box · missed'}
              </p>
            )}
          </section>
        )}
        <section className="t1-readout">
          <h3>
            {player === null ? 'Frame details' : 'Track #' + player + ' · ' + (who?.team ?? 'Out of view')}
          </h3>
          {player !== null ? (
            <>
              <button aria-label="Clear player" onClick={() => setPlayer(null)}>
                <X size={16} />
              </button>
              <p>
                {playerFrames.length} frames visible · {playerFrames.filter((r) => r.owner === player).length}{' '}
                possession frames
              </p>
              {who && (
                <p>
                  Foot position · {Math.round(who.foot[0])}, {Math.round(who.foot[1])} px
                  {who.residual_px_s &&
                    ' · Camera-adjusted motion ' + Math.round(Math.hypot(...who.residual_px_s)) + ' px/s'}
                </p>
              )}
              <button className="t1-jump" onClick={() => seek(playerFrames[0].frame)}>
                Jump to first appearance
              </button>
            </>
          ) : (
            <>
              <p>
                {f.players.length} player boxes · {Math.round(f.grass * 100)}% grass · {f.candidates.length}{' '}
                ball candidates · {f.streak} / 40 proximity frames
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
        <MetricsPanel clip={clip} stats={stats} seek={seek} />
      </div>
    </div>
  );
}

function Playback({ clip }: { clip: Clip }) {
  const [frames, setFrames] = useState<Frame[]>([]);
  const [error, setError] = useState('');
  useEffect(() => {
    if (clip.status !== 'ready') return;
    let active = true;
    request(url(clip, 'tracks.json'), timeline)
      .then((result) => {
        if (
          result.frames.length !== clip.frames ||
          result.source_sha256 !== clip.sha256 ||
          result.frames.some((f, i) => f.frame !== i)
        )
          throw new Error('Predictions do not match the clip.');
        if (active) setFrames(result.frames);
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
  if (!frames.length || !clip.summary)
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
  return <Viewer clip={clip} stats={clip.summary} frames={frames} />;
}

function Compare({ clips, choose, close }: { clips: Clip[]; choose: (c: Clip) => void; close: () => void }) {
  const [order, setOrder] = useState('library');
  const ready = clips.filter((c) => c.summary);
  const total = ready.reduce((n, c) => n + c.summary!.gameplay, 0);
  const observed = ready.reduce((n, c) => n + c.summary!.observed, 0);
  const baseline = ready.reduce((n, c) => n + c.summary!.kalman_observed, 0);
  const ordered =
    order === 'library'
      ? clips
      : [...clips].sort((a, b) => {
          if (a.summary?.coverage == null) return b.summary?.coverage == null ? 0 : 1;
          if (b.summary?.coverage == null) return -1;
          return (order === 'lowest' ? 1 : -1) * (a.summary.coverage - b.summary.coverage);
        });
  return (
    <section className="t1-analysis t1-compare">
      <div className="t1-heading">
        <div>
          <span className="t1-model">T1 · {ready.length} clips ready</span>
          <h2>Compare clips</h2>
          <p>
            T1 selected a ball on {observed.toLocaleString()} of {total.toLocaleString()} gameplay frames (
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
                'Kalman',
                'Observed / eligible',
                'Inferred',
                'With estimates',
                'Filtered',
                'Boxes',
                'Track IDs',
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
                    <td>{pct(c.summary.coverage)}</td>
                    <td>{ratio(c.summary.kalman_observed, c.summary.gameplay)}</td>
                    <td>
                      {c.summary.observed} / {c.summary.gameplay}
                    </td>
                    <td>{c.summary.estimated ?? 0}</td>
                    <td>{ratio(c.summary.observed + (c.summary.estimated ?? 0), c.summary.gameplay)}</td>
                    <td>{c.frames - c.summary.gameplay}</td>
                    <td>{c.summary.boxes.toLocaleString()}</td>
                    <td>{c.summary.tracks}</td>
                    <td>{c.summary.spells.length}</td>
                  </>
                ) : (
                  <td colSpan={9}>{c.status}</td>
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
                      {source(c)} · {c.summary ? pct(c.summary.coverage) : c.status}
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
                  {chosen.status === 'ready' && (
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
              <Playback clip={chosen} key={chosen.id} />
            </section>
          )}
        </div>
      )}
    </main>
  );
}
