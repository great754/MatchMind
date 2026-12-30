import { Expand, Minimize2 } from 'lucide-react';
import { z } from 'zod';
import { useMemo } from 'react';

const point = z.tuple([z.number(), z.number()]);
export const pitchSchema = z.object({
  h: z.array(z.number()).length(9),
  region: z.array(point).min(3),
  source: z.string(),
  anchor: z.number().int().nonnegative().optional(),
  shift_px: point.optional(),
  assumption: z.string().optional(),
  bidirectional: z.boolean().optional(),
  refined: z.boolean().optional(),
  stabilized: z.boolean().optional(),
});

type Point = [number, number];
type Frame = {
  frame: number;
  eligible: boolean;
  pitch?: z.infer<typeof pitchSchema> | null;
  players: { id: number; foot: Point; team: string; keeper_team?: string }[];
  player_estimates?: { id: number; foot: Point }[];
  on_ball?: { player_id: number; basis: 'control' | 'candidate' | 'occlusion' } | null;
  ball: { center: Point } | null;
  contact_ball?: { center: Point } | null;
  ball_recovery?: { center: Point };
  carrier_peak?: { center: Point };
  ball_estimate?: { center: Point; player_id?: number };
};

export function project(frame: Frame, [u, v]: Point): Point | null {
  if (!frame.eligible || !frame.pitch) return null;
  const [a, b, c, d, e, f, g, h, i] = frame.pitch.h;
  const depth = g * u + h * v + i;
  if (depth <= 1e-7) return null;
  const x = (a * u + b * v + c) / depth,
    y = (d * u + e * v + f) / depth;
  return x >= 0 && x <= 105 && y >= 0 && y <= 68 ? [x, y] : null;
}

function ballPoint(frame: Frame) {
  const hit = frame.contact_ball === undefined ? frame.ball ?? frame.ball_recovery ?? frame.carrier_peak : frame.contact_ball;
  return hit && project(frame, hit.center);
}

function trail(frames: Frame[], index: number, fps: number) {
  const points: Point[] = [];
  for (let j = index; j >= 0 && index - j < fps; j--) {
    const p = ballPoint(frames[j]);
    const last = points.at(-1);
    if (!p || (last && Math.hypot(p[0] - last[0], p[1] - last[1]) > 3)) break;
    points.push(p);
  }
  return points.join(' ');
}

function arc(x: number, start: number, end: number): Point[] {
  return Array.from({ length: 65 }, (_, i) => {
    const t = start + ((end - start) * i) / 64;
    return [x + 9.15 * Math.cos(t), 34 + 9.15 * Math.sin(t)];
  });
}
const angle = Math.acos(5.5 / 9.15);
const lines: Point[][] = [
  [
    [0, 0],
    [105, 0],
    [105, 68],
    [0, 68],
    [0, 0],
  ],
  [
    [52.5, 0],
    [52.5, 68],
  ],
  [
    [0, 13.84],
    [16.5, 13.84],
    [16.5, 54.16],
    [0, 54.16],
  ],
  [
    [105, 13.84],
    [88.5, 13.84],
    [88.5, 54.16],
    [105, 54.16],
  ],
  [
    [0, 24.84],
    [5.5, 24.84],
    [5.5, 43.16],
    [0, 43.16],
  ],
  [
    [105, 24.84],
    [99.5, 24.84],
    [99.5, 43.16],
    [105, 43.16],
  ],
  arc(52.5, 0, 2 * Math.PI),
  arc(11, -angle, angle),
  arc(94, Math.PI - angle, Math.PI + angle),
];

// Invert the native-pixel mapping for a visual check against painted markings.
// Clip each segment to the camera's front half-space before perspective division.
export function PitchGuides({ h }: { h: number[] }) {
  const [a, b, c, d, e, f, g, k, i] = h;
  function homogeneous([x, y]: Point) {
    return [
      (e * i - f * k) * x + (c * k - b * i) * y + b * f - c * e,
      (f * g - d * i) * x + (a * i - c * g) * y + c * d - a * f,
      (d * k - e * g) * x + (b * g - a * k) * y + a * e - b * d,
    ];
  }
  const paths: string[] = [];
  for (const line of lines) {
    let p = homogeneous(line[0]);
    for (const point of line.slice(1)) {
      const q = homogeneous(point);
      if (p[2] > 0 || q[2] > 0) {
        const front = (v: number[], w: number[]) => {
          if (v[2] > 0) return [v[0] / v[2], v[1] / v[2]];
          const t = (w[2] * 0.001 - v[2]) / (w[2] - v[2]);
          return [0, 1].map((j) => (v[j] + t * (w[j] - v[j])) / (w[2] * 0.001));
        };
        paths.push('M' + front(p, q).join(' ') + 'L' + front(q, p).join(' '));
      }
      p = q;
    }
  }
  return (
    <path
      className="t1-guides"
      d={paths.join('')}
      stroke="#6deaff"
      fill="none"
      strokeDasharray="7 5"
      strokeWidth="2"
      vectorEffect="non-scaling-stroke"
      pointerEvents="none"
    />
  );
}

export type Roster = Record<string, number>;

export function playerLabel(roster: Roster | undefined, id: number | null | undefined) {
  if (id == null) return 'Unassigned';
  const number = roster?.[id];
  return number == null ? '–' : '#' + number;
}

type Props = {
  roster?: Roster;
  mapping?: string;
  frames: Frame[];
  index: number;
  fps: number;
  gameplay: number;
  selected: number | null;
  colors: Record<string, string>;
  layers: { Players: boolean; Ball: boolean; Trail: boolean };
  onSelect: (id: number) => void;
  seek: (index: number) => void;
  large: boolean;
  onResize: () => void;
};

export function T1Pitch({
  roster,
  mapping,
  frames,
  index,
  fps,
  gameplay,
  selected,
  colors,
  layers,
  onSelect,
  seek,
  large,
  onResize,
}: Props) {
  const f = frames[index],
    pitch = f.pitch;
  const mapped = useMemo(() => frames.filter((r) => mapping ? mapping[r.frame] !== '-' : r.pitch), [frames,mapping]);
  const estimated = pitch?.source === 'estimated';
  const segments = useMemo(() => {
    const estimates = mapped.filter((r) => mapping ? mapping[r.frame] === 'E' : r.pitch?.source === 'estimated');
    function marks(rows: Frame[]) {
      return rows.map((r) => 'M' + r.frame + ' 0.5h1').join('');
    }
    return { mapped: marks(mapped), estimated: marks(estimates), count: estimates.length };
  }, [mapped,mapping]);
  const next = mapped.find((r) => r.frame > index) ?? mapped[0];
  const players = f.players.flatMap((p) => {
    const xy = project(f, p.foot);
    return xy ? [{ ...p, team: p.keeper_team ?? p.team, xy }] : [];
  });
  const chosen = players.find((p) => p.id === selected);
  const gap = f.player_estimates?.find((p) => p.id === selected);
  const ghost = layers.Players && gap && project(f, gap.foot);
  const ball = layers.Ball && ballPoint(f);
  const inferred = f.contact_ball === undefined && !f.ball && f.ball_estimate && project(f, f.ball_estimate.center);
  return (
    <section className="t1-map" aria-label="Pitch homography" data-frame={index}>
      <header>
        <h3>Pitch homography</h3>
        <button aria-label={large ? 'Reduce pitch' : 'Expand pitch'} onClick={onResize}>
          {large ? <Minimize2 size={16} /> : <Expand size={16} />}
        </button>
      </header>
      <div className="t1-field">
        <svg viewBox="-4 -4 113 76" aria-label="Top-down pitch, 105 by 68 metres">
          <rect width="105" height="68" fill="#174036" />
          {[0, 21, 42, 63, 84].map((x) => (
            <rect key={x} x={x} width="10.5" height="68" fill="#1d493c" />
          ))}
          {pitch && (
            <polygon
              points={pitch.region.join(' ')}
              fill={estimated ? '#ffb56626' : '#b5f5ca27'}
              stroke={estimated ? '#ffbd78' : '#aef5cc'}
              strokeWidth=".4"
              strokeDasharray="1.5 1"
            >
              <title>Camera view</title>
            </polygon>
          )}
          <g stroke="#a3bfaf" strokeWidth=".32" fill="none">
            {lines.map((line, i) => (
              <polyline key={i} points={line.join(' ')} />
            ))}
            <path d="M0 30.34H-2V37.66H0 M105 30.34H107V37.66H105" />
            {[11, 52.5, 94].map((x) => (
              <circle key={x} cx={x} cy="34" r=".32" />
            ))}
          </g>
          {ball && layers.Trail && (
            <polyline fill="none" stroke="white" strokeWidth=".6" points={trail(frames, index, fps)} />
          )}
          {ghost && (
            <circle cx={ghost[0]} cy={ghost[1]} r="2" fill="none" stroke="white"
              strokeWidth=".5" strokeDasharray="1 .6" className="t1-estimated-foot">
              <title>Estimated player position</title>
            </circle>
          )}
          {layers.Players &&
            players.map(({ id, team, keeper_team, xy: [x, y] }) => (
              <g
                key={id}
                transform={`translate(${x} ${y})`}
                role="button"
                tabIndex={0}
                aria-label={'Select player ' + (keeper_team ? 'GK' : playerLabel(roster, id))}
                aria-pressed={selected === id}
                data-on-ball={id === f.on_ball?.player_id ? f.on_ball.basis : undefined}
                onClick={() => onSelect(id)}
                onKeyDown={(e) => {
                  if (e.key === ' ' || e.key === 'Enter') {
                    e.preventDefault();
                    onSelect(id);
                  }
                }}
              >
                <title>
                  {team} · {keeper_team ? 'GK' : playerLabel(roster, id)} · {x.toFixed(1)}, {y.toFixed(1)} m
                </title>
                <circle r="2.35" fill="transparent" />
                {id === f.on_ball?.player_id ? (
                  <circle
                    r="3.1"
                    stroke={f.on_ball.basis === 'control' ? '#bbff73' : '#ffcb63'}
                    strokeDasharray={f.on_ball.basis === 'control' ? undefined : '1.2 .5'}
                    strokeWidth=".65"
                    fill="none"
                  />
                ) : (
                  id === selected && <circle r="2.15" stroke="white" strokeWidth=".5" fill="none" />
                )}
                <circle r="1.34" fill={colors[team] ?? '#fff'} stroke="#0b1817" strokeWidth=".42" />
                {(id === selected || id === f.on_ball?.player_id) && (
                  <text
                    textAnchor="middle"
                    y={y < 6 ? 7 : -4}
                    fontSize="3.4"
                    fill="white"
                    stroke="#111"
                    strokeWidth=".7"
                    paintOrder="stroke"
                  >
                    {keeper_team ? 'GK' : playerLabel(roster, id)}
                  </text>
                )}
              </g>
            ))}
          {layers.Ball && inferred && (
            <g
              className="t1-pitch-inferred"
              transform={'translate(' + inferred.join(' ') + ')'}
              pointerEvents="none"
            >
              <circle r="2.6" fill="#113a53a0" stroke="#69dcff" strokeWidth=".65" strokeDasharray="1.2 .65" />
              <circle r=".8" fill="#69dcff" />
            </g>
          )}
          {ball && (
            <g transform={`translate(${ball.join(' ')})`} pointerEvents="none">
              <circle
                r="2.35"
                fill="none"
                stroke={f.ball_recovery || f.carrier_peak ? '#ffe46b' : '#a2ff53'}
                strokeWidth=".55"
              />
              <circle r="1" fill="white" stroke="#13231b" strokeWidth=".45" />
            </g>
          )}
        </svg>
        {!pitch && (
          <div className="t1-map-gap">
            <strong>
              {!f.eligible
                ? 'Filtered frame'
                : mapped.length
                  ? 'No reliable camera fit'
                  : 'Pitch unavailable'}
            </strong>
            {next && <button onClick={() => seek(next.frame)}>Next mapped frame</button>}
          </div>
        )}
      </div>
      <div className="t1-map-info" data-estimated={estimated}>
        <span>
          {estimated
            ? pitch.assumption === 'player_pan'
              ? 'Pan + player tracks'
              : pitch.assumption === 'marking_support'
                ? 'Motion estimate · checked against field markings'
                : pitch.assumption
                  ? 'Extended motion estimate'
                  : 'Motion estimate'
            : pitch
              ? pitch.source === 'landmarks' || pitch.source === 'M8 direct_calibrated'
                ? 'Landmarks'
                : 'Camera tracking'
              : 'Unmapped'}
          {pitch?.refined && ' · Refit'}
          {pitch?.stabilized && ' · Stabilized'}
        </span>
        <span>
          {gameplay ? ((100 * mapped.length) / gameplay).toFixed(1) + '% · ' : ''}
          {mapped.length} / {gameplay} mapped
        </span>
      </div>
      <svg
        className="t1-map-timeline"
        role="img"
        aria-label="Pitch mapping coverage over time"
        viewBox={'0 0 ' + frames.length + ' 1'}
        preserveAspectRatio="none"
      >
        <title>Green shows existing fits. Amber shows camera motion estimates. White marks playback.</title>
        <path stroke="#78cda3" strokeWidth="1" d={segments.mapped} />
        <path stroke="#ffbd78" strokeWidth="1" d={segments.estimated} />
        <line
          x1={index + 0.5}
          x2={index + 0.5}
          y1="0"
          y2="1"
          stroke="white"
          strokeWidth={frames.length / 100}
        />
      </svg>
      {segments.count > 0 && (
        <p className="t1-map-key">
          <i /> {segments.count} estimated frames
        </p>
      )}
      {estimated && pitch.anchor !== undefined && pitch.shift_px && (
        <p
          className="t1-motion"
          title="Displacement of the camera view center in the reference image. Positive values mean right and down."
        >
          {pitch.bidirectional ? 'Blended' : 'Tracked'} · {(Math.abs(index - pitch.anchor) / fps).toFixed(2)}s{' '}
          {pitch.anchor < index ? 'after' : 'before'} frame {pitch.anchor + 1}
          <br />
          View shift · x {Math.round(pitch.shift_px[0])} px · y {Math.round(pitch.shift_px[1])} px
        </p>
      )}
      <p>
        {selected !== null
          ? playerLabel(roster, selected) +
            (chosen ? ' · ' + chosen.xy.map((v) => v.toFixed(1)).join(', ') + ' m' : ghost ? ' · Estimated position' : ' · Off map')
          : pitch
            ? players.length +
              ' players · ' +
              (inferred
                ? f.ball_estimate?.player_id === undefined
                  ? 'Ball inferred'
                  : 'Inferred near ' + playerLabel(roster, f.ball_estimate.player_id)
                : f.contact_ball === null || (!f.contact_ball && !f.ball && !f.ball_recovery && !f.carrier_peak)
                  ? 'No ball detection'
                  : ballPoint(f)
                    ? 'Ball projected'
                    : 'Ball off map')
            : 'Positions hidden for this frame'}
      </p>
      <p className="t1-note">
        Shading shows the camera view. Positions assume ground contact and can drift, especially for airborne
        balls.
      </p>
    </section>
  );
}
