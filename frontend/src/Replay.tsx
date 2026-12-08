import {useEffect,useState} from 'react'
type Case = {id:string;text:string;repo:string}
type Result = {model:string;direct:string;rows:{name:string;actions:string[];answer:string;outcome:string;verdicts:string[]}[]}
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
  return <section className="panel"><h2>Compare controllers on recorded Qwen answers</h2><p>Replay the same held-out question at the same risk setting. The server runs each controller on saved model outputs.</p>
  <label>Test case <select className="full" value={id} onChange={e=>setId(e.target.value)}>{cases.map(c=><option value={c.id} key={c.id}>{c.repo} · {c.text}</option>)}</select></label>
  <label>Risk penalty λ <select value={risk} onChange={e=>setRisk(e.target.value)}>{[0.25,0.5,1,2,4].map(n=><option key={n}>{n}</option>)}</select></label>
  {error&&<p role="alert">{error}</p>}{result&&<><details><summary>Qwen answer without repository evidence</summary><p>{result.direct}</p></details>{result.rows.map(r=><section key={r.name} className="panel"><h3>{r.name}</h3><p>{r.actions.join(' → ')}</p><p>{r.answer}</p><small>Benchmark outcome · {r.outcome}</small></section>)}</>}</section>
}
