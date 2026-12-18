import {useEffect, useRef, useState} from 'react';
import {z} from 'zod';
import {mediaUrl, request} from './api';

const box = z.tuple([z.number(), z.number(), z.number(), z.number()]);
const point = z.tuple([z.number(), z.number()]);
const state = z.enum(['OBSERVED', 'PREDICTED', 'INTERPOLATED', 'LOST']);
const timelineSchema = z.object({
  width: z.number().int().positive(),
  height: z.number().int().positive(),
  fps: z.number().positive(),
  frames: z.array(z.object({
    people: z.array(z.object({id: z.number(), box})),
    track: z.object({center: point.nullable(), state}),
    candidates: z.array(box),
  })).min(1),
});
type Timeline = z.infer<typeof timelineSchema>;
type BallState = z.infer<typeof state>;

const stateLabels: Record<BallState, string> = {
  OBSERVED: 'Ball detected',
  PREDICTED: 'Ball predicted',
  INTERPOLATED: 'Ball interpolated',
  LOST: 'Ball lost',
};

function drawBall(ctx: CanvasRenderingContext2D, timeline: Timeline, frame: number, trail: boolean) {
  const current = timeline.frames[frame].track;
  if (!current.center || current.state === 'LOST') return;

  if (trail) {
    const first = Math.max(0, frame - Math.round(timeline.fps * 2));
    for (let i = frame; i > first; i--) {
      const a = timeline.frames[i - 1].track;
      const b = timeline.frames[i].track;
      if (!a.center || !b.center || a.state === 'LOST' || b.state === 'LOST') break;
      const observed = a.state === 'OBSERVED' && b.state === 'OBSERVED';
      ctx.beginPath();
      ctx.setLineDash(observed ? [] : [8, 6]);
      ctx.moveTo(...a.center);
      ctx.lineTo(...b.center);
      ctx.globalAlpha = 0.3 + 0.7 * (i - first) / (frame - first);
      ctx.lineWidth = 8;
      ctx.strokeStyle = '#0b1615';
      ctx.stroke();
      ctx.lineWidth = 4;
      ctx.strokeStyle = observed ? '#f5fff4' : '#ffce71';
      ctx.stroke();
    }
  }

  ctx.globalAlpha = 1;
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.arc(...current.center, 9, 0, Math.PI * 2);
  ctx.fillStyle = current.state === 'OBSERVED' ? '#f5fff4' : '#ffce71';
  ctx.fill();
  ctx.lineWidth = 4;
  ctx.strokeStyle = '#0b1615';
  ctx.stroke();
}

export default function M33Player({model, recording}: {model: string; recording: string}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [loaded, setLoaded] = useState<{model: string; data: Timeline} | null>(null);
  const [loadError, setLoadError] = useState('');
  const [videoError, setVideoError] = useState(false);
  const [ballState, setBallState] = useState<BallState | null>(null);
  const [showPeople, setShowPeople] = useState(true);
  const [showTrail, setShowTrail] = useState(true);
  const [showCandidates, setShowCandidates] = useState(false);
  const timeline = loaded?.model === model ? loaded.data : null;

  useEffect(() => {
    let active = true;
    setLoadError('');
    setBallState(null);
    request(`/api/cv/m33/overlay/${encodeURIComponent(model)}/${encodeURIComponent(recording)}`, timelineSchema)
      .then(data => { if (active) setLoaded({model, data}); })
      .catch(() => { if (active) setLoadError('Overlays are unavailable for this clip.'); });
    return () => { active = false; };
  }, [model, recording]);

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!video || !canvas || !ctx || !timeline) return;

    const draw = (time: number) => {
      const index = Math.min(timeline.frames.length - 1, Math.max(0, Math.floor(time * timeline.fps + 0.0001)));
      const frame = timeline.frames[index];
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      setBallState(frame.track.state);

      if (showPeople) {
        ctx.font = '600 22px system-ui';
        ctx.textBaseline = 'bottom';
        for (const person of frame.people) {
          const [x, y, width, height] = person.box;
          ctx.lineWidth = 6;
          ctx.strokeStyle = '#10171c';
          ctx.strokeRect(x, y, width, height);
          ctx.lineWidth = 3;
          ctx.strokeStyle = '#59e6c0';
          ctx.strokeRect(x, y, width, height);
          const labelY = Math.max(25, y - 4);
          ctx.strokeText('#' + person.id, x, labelY);
          ctx.fillStyle = '#e6fff6';
          ctx.fillText('#' + person.id, x, labelY);
        }
      }
      if (showCandidates) {
        ctx.strokeStyle = '#62abff';
        ctx.lineWidth = 2;
        for (const candidate of frame.candidates) ctx.strokeRect(...candidate);
      }
      drawBall(ctx, timeline, index, showTrail);
    };

    let callback: number | undefined;
    const schedule = () => {
      callback = video.requestVideoFrameCallback((_, frame) => {
        draw(frame.mediaTime);
        schedule();
      });
    };
    const drawCurrent = () => draw(video.currentTime);
    drawCurrent();
    const events = typeof video.requestVideoFrameCallback === 'function' ? ['seeked', 'loadeddata'] : ['seeked', 'loadeddata', 'timeupdate'];
    for (const event of events) video.addEventListener(event, drawCurrent);
    if (typeof video.requestVideoFrameCallback === 'function') schedule();
    return () => {
      if (callback !== undefined) video.cancelVideoFrameCallback(callback);
      for (const event of events) video.removeEventListener(event, drawCurrent);
    };
  }, [timeline, showPeople, showTrail, showCandidates]);

  return <section className="m33-video">
    <div className="m33-video-stage">
      <video ref={videoRef} controls playsInline preload="metadata" aria-label="CV clip playback"
        src={mediaUrl(`/cv/m33/source/${encodeURIComponent(recording)}.mp4`)}
        onError={() => setVideoError(true)} />
      {timeline && <canvas ref={canvasRef} width={timeline.width} height={timeline.height} aria-hidden="true" />}
      {timeline && ballState && <span className={`m33-ball-state m33-state-${ballState.toLowerCase()}`}>{stateLabels[ballState]}</span>}
    </div>
    {videoError && <p role="alert">The original clip could not be loaded.</p>}
    {loadError && <p role="alert">{loadError} <a href={mediaUrl(`/cv/m33/videos/${encodeURIComponent(model)}/${encodeURIComponent(recording)}.mp4`)}>Open the saved ball comparison video</a></p>}
    {!timeline && !loadError && <p role="status">Loading player boxes and ball track…</p>}
    <div className="m33-overlay-controls">
      <label><input type="checkbox" checked={showPeople} onChange={e => setShowPeople(e.target.checked)} /> Player boxes</label>
      <label><input type="checkbox" checked={showTrail} onChange={e => setShowTrail(e.target.checked)} /> Ball trail</label>
      <label><input type="checkbox" checked={showCandidates} onChange={e => setShowCandidates(e.target.checked)} /> Ball candidates</label>
    </div>
    <p className="m33-overlay-legend">Solid white · detected ball trail. Dashed amber · predicted or interpolated movement. Box IDs are temporary image tracks.</p>
  </section>;
}
