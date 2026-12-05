import {useEffect,useRef,useState} from 'react'
import {FileArchive,UploadCloud} from 'lucide-react'
import {Dialog} from './ui'
import ArchiveWorker from './archive.worker?worker&inline'
import {MAX_ZIP} from './archive'
import type {Repository,Source} from './model'
export function Upload({close,add}:{close:()=>void;add:(r:Repository)=>void}){
 const [err,setErr]=useState(''),[busy,setBusy]=useState(false),[over,setOver]=useState(false)
 const input=useRef<HTMLInputElement>(null),worker=useRef<Worker|null>(null),active=useRef(true)
 useEffect(()=>{active.current=true;return()=>{active.current=false;worker.current?.terminate()}},[])
 async function read(file?:File){
  if(!file||busy)return
  setErr('')
  if(!/\.zip$/i.test(file.name)||file.size>MAX_ZIP){setErr('Choose a .zip archive up to 4 MiB.');return}
  setBusy(true)
  try{const bytes=await file.arrayBuffer();if(!active.current)return
   const w=new ArchiveWorker();worker.current=w
   w.onmessage=({data}:{data:{files?:Source[];error?:string}})=>{w.terminate();setBusy(false);if(data.files)add({id:crypto.randomUUID(),name:file.name.replace(/\.zip$/i,'')||'Repository',added:Date.now(),files:data.files});else setErr(data.error??'Unable to open archive.')}
   w.onerror=()=>{w.terminate();setBusy(false);setErr('Unable to open this archive. Try a different ZIP.')}
   w.postMessage(bytes,[bytes])
  }catch{setBusy(false);setErr('Could not read the selected file. Please try again.')}
 }
 return <Dialog title="Upload repository" close={close}><p className="muted">Explore source files in this browser. The local preview reads supported text files from your ZIP.</p><input ref={input} type="file" accept=".zip" aria-label="Repository ZIP" hidden onChange={e=>{void read(e.target.files?.[0]);e.target.value=''}}/><button className={'drop '+(over?'over':'')} disabled={busy} onDragOver={e=>{e.preventDefault();setOver(true)}} onDragLeave={()=>setOver(false)} onDrop={e=>{e.preventDefault();setOver(false);void read(e.dataTransfer.files[0])}} onClick={()=>input.current?.click()}><span className="bigicon"><FileArchive/></span><strong>{busy?'Reading archive…':'Drop your ZIP here'}</strong><small>ZIP archives up to 4 MiB</small><span className="btn primary"><UploadCloud size={16}/> Browse files</span></button>{err&&<p role="alert" className="error">{err}</p>}</Dialog>
}

