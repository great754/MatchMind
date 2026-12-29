import { useEffect, useRef, useState } from 'react';
import { CirclePlay, Send, Sparkles } from 'lucide-react';
import { z } from 'zod';
import { request } from './api';

const answer = z.object({
  text: z.string(),
  player_id: z.number().nullable(),
  provider: z.string(),
  video: z.boolean(),
  moments: z.array(z.object({ start: z.number().int().nonnegative(), end: z.number().int().nonnegative(), label: z.string() })),
});
export type Moment = z.infer<typeof answer>['moments'][number];

type Props = {
  clip: { id: string; sha256: string; fps: number; frames: number; group?: string };
  player: number | null;
  label: string;
  frame: number;
  events: boolean;
  provider: string;
  setProvider: (value: string) => void;
  clear: () => void;
  replay: (moments: Moment[]) => void;
  stop: () => void;
};

export function T1Ask({ clip, player, label, frame, events, provider, setProvider, clear, replay, stop }: Props) {
  const [question, setQuestion] = useState('');
  const [result, setResult] = useState<z.infer<typeof answer> | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const generation = useRef(0);
  useEffect(() => () => { generation.current++; }, []);
  const focused = player !== null;
  const whole = clip.group === 'Full match' ? 'match' : 'clip';
  const prompts = events
    ? focused ? ['Show my player’s stats', 'Show their passes', 'Time in control', 'Show their shots']
              : ['Who has the ball?', 'Show all passes', 'Show possible goals', 'Ball coverage']
    : focused ? ['Show sightings', 'Ball coverage'] : ['Ball coverage'];

  async function send(text: string) {
    if (!text.trim() || busy) return;
    stop();
    const turn = ++generation.current;
    setQuestion(text);
    setResult(null);
    setBusy(true);
    setError('');
    try {
      const response = await request('/api/cv/t1/' + encodeURIComponent(clip.id) + '/assistant', answer, {
        method: 'POST',
        body: JSON.stringify({ question: text.trim(), source_sha256: clip.sha256, player_id: player, frame, provider }),
      });
      if (turn !== generation.current) return;
      if (response.player_id !== player || response.moments.some(m => m.start > m.end || m.end >= clip.frames)) {
        throw new Error('The player or timeline changed. Select a player and try again.');
      }
      setResult(response);
      if (response.video && response.moments.length) replay(response.moments);
    } catch (e) {
      if (turn === generation.current) setError(e instanceof Error ? e.message : 'Unable to answer.');
    } finally {
      if (turn === generation.current) setBusy(false);
    }
  }

  return (
    <section className="t1-ask" aria-label="Ask TactiqAI">
      <header>
        <h3><Sparkles size={16} /> Ask TactiqAI</h3>
        {focused ? <button className="t1-focus" onClick={clear}>Player {label} · Clear focus ×</button> : <small>Whole {whole}</small>}
      </header>
      <p>{focused ? 'Questions follow this track, even when it leaves the screen.' : 'Select a player in the video or on the pitch to ask about them.'}
        {' '}{events ? 'Events are estimates.' : 'Only sightings and ball coverage are available.'}</p>
      <form onSubmit={e => { e.preventDefault(); void send(question); }}>
        <input aria-label={'Ask about this '+whole} maxLength={1500} placeholder={focused ? 'Ask about Player ' + label + '…' : 'Ask about this '+whole+'…'}
          value={question} onChange={e => setQuestion(e.target.value)} />
        <button className="t1-send" aria-label="Ask TactiqAI" disabled={busy || !question.trim()}><Send size={16} /> Ask</button>
      </form>
      <div className="t1-prompts">
        {prompts.map(q => <button key={q} disabled={busy} onClick={() => void send(q)}>{q}</button>)}
      </div>
      {busy && <p role="status">Checking the clip…</p>}
      {error && <p role="alert">{error}</p>}
      {result && <div className="t1-response" aria-live="polite">
        <p>{result.text}</p>
        {result.moments.length > 1 && <button onClick={() => replay(result.moments)}><CirclePlay size={16} /> Play all</button>}
        <div className="t1-moments">
          {result.moments.map(m => <button key={m.start + '-' + m.label} onClick={() => replay([m])}>
            <CirclePlay size={15} /> {m.label} · {(m.start / clip.fps).toFixed(2)}s
          </button>)}
        </div>
        {result.provider === 'local_fallback' && <small>Language service unavailable. Used local evidence.</small>}
      </div>}
      <details><summary>Assistant settings</summary><label>Question interpreter
        <select aria-label="Question interpreter" value={provider} disabled={busy} onChange={e => setProvider(e.target.value)}>
          <option value="local">Local</option><option value="auto">Automatic</option>
          <option value="gemini">Gemini</option><option value="microsoft">Microsoft Foundry</option>
        </select></label>
        <p>Cloud options send your question and anonymous context for interpretation. Video stays local.</p>
      </details>
    </section>
  );
}
