import {useEffect,useMemo,useState} from 'react';
import {z} from 'zod';
import {request} from './api';
import M33Player from './M33Player';
import './M33Evaluation.css';

const clip=z.object({recording_id:z.string(),frames:z.number(),fps:z.number(),inference_fps:z.number(),candidate_coverage_by_threshold:z.record(z.string(),z.number()),top5_candidate_frames:z.number(),linked_candidate_frames:z.number(),track_state_counts:z.record(z.string(),z.number()),longest_lost_frames:z.number(),accuracy:z.string()});
const catalogSchema=z.object({schema_version:z.literal('cv-m33-browser-v1'),read_only:z.literal(true),groups:z.record(z.string(),z.string()),models:z.record(z.string(),z.object({checkpoint_sha256:z.string(),clips:z.array(clip)}))});
type Catalog=z.infer<typeof catalogSchema>;
const percent=(value:number)=>`${(value*100).toFixed(1)}%`;

export default function M33Evaluation(){
 const [data,setData]=useState<Catalog|null>(null),[error,setError]=useState('');
 const [model,setModel]=useState('m32_m30_finetune'),[recording,setRecording]=useState('');
 useEffect(()=>{request('/api/cv/m33/catalog',catalogSchema).then(value=>{setData(value);const preferred=value.models[model]?model:Object.keys(value.models)[0];setModel(preferred);setRecording(value.models[preferred]?.clips[0]?.recording_id??'')}).catch(e=>setError(e instanceof Error?e.message:'M33 is unavailable'))},[]);
 const current=useMemo(()=>data?.models[model]?.clips.find(item=>item.recording_id===recording)??null,[data,model,recording]);
 if(error)return <main className="m33-evaluation"><h1>M33 — Independent video evaluation</h1><p role="alert">{error}</p></main>;
 if(!data)return <main className="m33-evaluation"><p role="status">Loading M33 comparison…</p></main>;
 const clips=data.models[model]?.clips??[];
 return <main className="m33-evaluation"><header><a href="/">← Match workspace</a><h1>M33 — Ball and player tracking</h1><a href="/computer-vision">Computer Vision</a><a href="/?review=m34">M34 tracking review</a></header>
 <section className="m33-controls"><label>Ball model <select aria-label="M33 model" value={model} onChange={e=>{const value=e.target.value;setModel(value);if(!data.models[value].clips.some(item=>item.recording_id===recording))setRecording(data.models[value].clips[0]?.recording_id??'')}}>{Object.keys(data.models).map(name=><option key={name}>{name}</option>)}</select></label><label>Clip <select aria-label="M33 clip" value={recording} onChange={e=>setRecording(e.target.value)}>{clips.map(item=><option key={item.recording_id}>{item.recording_id}</option>)}</select></label></section>
 {current&&<><M33Player key={recording} model={model} recording={recording}/>
 <section className="m33-metrics"><div><strong>Candidate coverage ≥ 0.10</strong><span>{percent(current.candidate_coverage_by_threshold['0.1']??0)}</span></div><div><strong>Candidate coverage ≥ 0.15</strong><span>{percent(current.candidate_coverage_by_threshold['0.15']??0)}</span></div><div><strong>Linked candidate frames</strong><span>{current.linked_candidate_frames}/{current.frames}</span></div><div><strong>Longest lost gap</strong><span>{current.longest_lost_frames} frames</span></div></section>
 <details><summary>Tracking-state counts and limitations</summary><pre>{JSON.stringify(current.track_state_counts,null,2)}</pre><p>{current.accuracy}. Candidate and track coverage do not measure ball-detection accuracy.</p></details></>}
 <section className="m33-groups"><article><h2>Pre-annotated match dataset</h2><a href="/">Open Match Intelligence</a></article><article><h2>CV clips and human review</h2><p>{clips.length} M33 clips · model predictions</p><a href="/?review=m25&amp;dataset=m31">Open the M31 annotation dataset</a></article></section>
 </main>;
}
