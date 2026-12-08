import {useEffect,useState} from 'react'
type Case = {id:string;text:string;repo:string}
type LevelSide = {
  level:number|null; status:string; answer:string; claims_total:number;
  claims_verified:number; claims_refuted:number; claims_uncertain:number;
}
type Row = {
  name:string; actions:string[]; answer:string; outcome:string; verdicts:string[];
  comparison?:{without_model:LevelSide; with_model:LevelSide; improvement:{verdict_summary:string}};
  justification?:string[];
}
type Result = {model:string; direct:string; direct_summary?:LevelSide; answerable?:boolean; rows:Row[]}

export function Replay(){
  const [cases,setCases]=useState<Case[]>([]),[id,setId]=useState(''),[risk,setRisk]=useState('1')
  const [result,setResult]=useState<Result>(),[error,setError]=useState('')
  useEffect(()=>{fetch('/api/replay').then(r=>{if(!r.ok)throw Error();return r.json()}).then((rows:Case[])=>{
    setCases(rows);setId(rows[0]?.id??'')
  }).catch(()=>setError('Unable to load benchmark cases.'))},[])
  useEffect(()=>{if(!id)return;let active=true;setResult(undefined);setError('')
    fetch('/api/replay/'+encodeURIComponent(id)+'?risk='+risk).then(r=>{if(!r.ok)throw Error();return r.json()})
    .then(data=>{if(active)setResult(data)}).catch(()=>{if(active)setError('Unable to replay this question.')})
    return ()=>{active=false}
  },[id,risk])
  return <section className="panel"><h2>Compare controllers on recorded Qwen answers</h2><p>Replay the same held-out question at the same risk setting. Compares Qwen without RepoGuard against each RepoGuard controller and shows why.</p>
  <label>Test case <select className="full" value={id} onChange={e=>setId(e.target.value)}>{cases.map(c=><option value={c.id} key={c.id}>{c.repo} · {c.text}</option>)}</select></label>
  <label>Risk penalty λ <select value={risk} onChange={e=>setRisk(e.target.value)}>{[0.25,0.5,1,2,4].map(n=><option key={n}>{n}</option>)}</select></label>
  {error&&<p role="alert">{error}</p>}{result&&<>
    <section className={result.direct_summary?.status==='hallucination'?'compare-card bad':'compare-card'}>
      <div className="compare-head">
        <strong>Without RepoGuard (Direct Qwen · L0)</strong>
        {result.direct_summary&&<span className={result.direct_summary.status==='hallucination'?'pill pill-bad':result.direct_summary.status==='verified'?'pill pill-good':'pill pill-warn'}>{result.direct_summary.status}</span>}
      </div>
      {result.direct_summary&&<small>{result.direct_summary.claims_verified}/{result.direct_summary.claims_total} claims verified · {result.direct_summary.claims_refuted} refuted · {result.direct_summary.claims_uncertain} uncertain{result.answerable===false?' · Unanswerable trap question':''}</small>}
      <p>{result.direct}</p>
    </section>
    {result.rows.map(r=><section key={r.name} className="panel">
      <div className="compare-head"><h3>{r.name}</h3><span className="pill pill-good">{r.outcome}</span></div>
      <p><strong>Trace:</strong> {r.actions.join(' → ')}</p>
      <p>{r.answer}</p>
      {(r.comparison||r.justification)&&<div className="just-box">
        <p>{r.comparison?.improvement.verdict_summary}</p>
        {r.justification&&<ul className="just-list">{r.justification.map((line,i)=><li key={i}>{line}</li>)}</ul>}
      </div>}
    </section>)}
  </>}</section>
}
