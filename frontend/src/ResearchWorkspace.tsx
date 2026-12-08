import {Replay} from './Replay'
import {useEffect, useRef, useState} from 'react'
import {FolderGit2, Upload, ShieldCheck} from 'lucide-react'
import {Brand, Citation, Dialog, Markdown, SourceCode} from './ui'
import type {Evidence} from './model'

type Repo = {id:string; name:string; files:string[]; stats:{symbols:number; chunks:number}}
type Health = {generator:string; dqn_available:boolean; cognito:boolean}
type Answer = {id:string; question:string; answer:string; actions:string[]; verdicts:string[];
  evidence:Evidence[]; policy:string; risk:number; model:string; status:string}

async function api<T>(path:string, method='GET', body?:BodyInit):Promise<T> {
  const res = await fetch('/api/'+path, {method,body,headers:{'x-repoguard':'workspace',
    ...(typeof body==='string'?{'Content-Type':'application/json'}:{})}})
  if(res.status===401){window.location.assign('/auth/login');throw Error('Sign-in required.')}
  if(!res.ok){
    const msg = await res.json().catch(()=>({}))
    throw Error(typeof msg.detail==='string'?msg.detail:'The request failed. Try again.')
  }
  return res.json()
}

export function ResearchWorkspace(){
  const [health,setHealth]=useState<Health>(), [repos,setRepos]=useState<Repo[]>([])
  const [id,select]=useState(''), [answers,setAnswers]=useState<Answer[]>([])
  const [question,setQuestion]=useState(''), [policy,setPolicy]=useState('rule_based'), [risk,setRisk]=useState('1')
  const [busy,setBusy]=useState(false), [error,setError]=useState('')
  const [source,setSource]=useState<{path:string;text:string;highlight?:Evidence}>()
  const picker=useRef<HTMLInputElement>(null)
  const repo=repos.find(r=>r.id===id)
  useEffect(()=>{let active=true
    async function init(){
      const h=await api<Health>('session','POST')
      const rows=await api<Repo[]>('repositories')
      if(active){setHealth(h);setRepos(rows);select(rows[0]?.id??'')}
    }
    init().catch(e=>setError(e.message))
    return ()=>{active=false}
  },[])
  useEffect(()=>{let active=true;setAnswers([])
    if(id) api<Answer[]>('repositories/'+id+'/history').then(rows=>{if(active)setAnswers(rows)}).catch(e=>{if(active)setError(e.message)})
    return ()=>{active=false}
  },[id])
  async function task(fn:()=>Promise<void>){
    setBusy(true);setError('')
    try{await fn()}catch(e){setError(e instanceof Error?e.message:'Request failed.')}finally{setBusy(false)}
  }
  const openFile=(path:string,highlight?:Evidence)=>task(async()=>{
    const file=await api<{path:string;text:string}>('repositories/'+id+'/files?path='+encodeURIComponent(path))
    setSource({...file,highlight})
  })
  return <main className="main"><header className="topbar"><Brand/>{health?.cognito&&<button onClick={async()=>{await fetch('/auth/logout',{method:'POST',headers:{'x-repoguard':'workspace'}});location.reload()}}>Sign out</button>}<span className="previewbadge">{health?.generator==='qwen'?'Qwen configured':'Research workspace'}</span></header>
    <div className="content"><div className="pagehead"><div><div className="kicker"><FolderGit2 size={16}/> RepoGuard v2</div>
      <h1>Repository research workspace</h1><p>Inspect a repository and compare controller decisions.</p></div>
      <button className="btn primary" disabled={busy||!health} onClick={()=>picker.current?.click()}><Upload size={16}/> Upload ZIP</button></div>
    <input hidden ref={picker} type="file" accept=".zip" onChange={e=>{
      const file=e.target.files?.[0];e.target.value=''
      if(file)void task(async()=>{
        const row=await api<Repo>('repositories?name='+encodeURIComponent(file.name),'POST',file)
        setRepos(prev=>[row,...prev]);select(row.id);setQuestion('')
      })
    }}/>
    {error&&<p role="alert" className="error">{error}</p>}{busy&&<p role="status">Processing request…</p>}
    {health&&<p className="muted">Generator · {health.generator==='qwen'?'Live Qwen':'Simulated code model (CPU demo)'}</p>}
    {!repo?<section className="panel"><h2>Open your first repository</h2><p>Upload a Python project ZIP up to 4 MiB to build its source index.</p></section>:<>
    <section className="panel"><label>Repository <select disabled={busy} value={id} onChange={e=>select(e.target.value)}>{repos.map(r=><option key={r.id} value={r.id}>{r.name}</option>)}</select></label>
      <p>{repo.files.length} files · {repo.stats.symbols} symbols · {repo.stats.chunks} source passages</p>
      <details><summary>Browse indexed files</summary><div className="picklist">{repo.files.map(f=><button key={f} disabled={busy} onClick={()=>openFile(f)}>{f}</button>)}</div></details></section>
    <form className="panel" onSubmit={e=>{e.preventDefault();if(!question.trim())return;void task(async()=>{
      const reply=await api<Answer>('repositories/'+id+'/query','POST',JSON.stringify({question,policy,risk:Number(risk)}))
      setAnswers(prev=>[...prev,reply])
    })}}><div className="actions"><label>Controller <select value={policy} onChange={e=>setPolicy(e.target.value)}><option value="rule_based">Rule-based</option><option disabled={!health?.dqn_available} value="dqn">Trained DQN</option></select></label>
    <label>Risk penalty λ <select value={risk} onChange={e=>setRisk(e.target.value)}>{[0.25,0.5,1,2,4].map(v=><option key={v}>{v}</option>)}</select></label></div>
    <label>Repository question<textarea required maxLength={2000} value={question} onChange={e=>setQuestion(e.target.value)} placeholder="Which file defines …?"/></label><button disabled={busy||!question.trim()} className="btn primary">Run controller</button></form>
    {[...answers].reverse().map(a=><article className="panel" key={a.id}><small>{a.policy} · λ {a.risk} · {a.model}</small><h2>{a.question}</h2><Markdown text={a.answer}/><h3><ShieldCheck size={16}/> Decision trace</h3><p>{a.actions.join(' → ')}</p>
    <details><summary>Evidence and claim checks</summary><p>{a.actions.includes('VERIFY')?'Verification was selected by the policy.':'The policy did not select VERIFY. Any verdicts below are diagnostic checks.'}</p>
    {a.verdicts.map((v,i)=><p key={i}>{v}</p>)}{a.evidence.map(item=><Citation key={item.path+item.first+item.last} item={item} open={()=>openFile(item.path,item)}/>)}</details></article>)}</>}
    <details className="panel"><summary>Real-Qwen benchmark demo</summary><Replay/></details>
    {source&&<Dialog title={source.path} close={()=>setSource(undefined)} side><SourceCode text={source.text} highlight={source.highlight}/></Dialog>}
    </div></main>
}

