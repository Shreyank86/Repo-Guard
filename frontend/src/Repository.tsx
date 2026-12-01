import {useState} from 'react'
import {FolderGit2,MessageSquarePlus,FileCode2,Files,ChevronRight} from 'lucide-react'
import {lang,type Repository} from './model'
import {SourceCode} from './ui'
export function RepoView({repo,begin}:{repo:Repository;begin:()=>void}){
 const [file,setFile]=useState(''),[filter,setFilter]=useState('')
 const current=repo.files.find(f=>f.path===file), folders=new Set(repo.files.map(f=>f.path.split('/').slice(0,-1).join('/')).filter(Boolean))
 return <><div className="pagehead"><div><div className="kicker"><FolderGit2 size={15}/> Repository workspace</div><h1>{repo.name}</h1><p>{repo.sample?'Bundled project fixture':'Imported ZIP'} · {new Date(repo.added).toLocaleDateString()}</p></div><button className="btn primary" onClick={begin}><MessageSquarePlus size={17}/> New conversation</button></div>
 <section className="panel"><details open><summary>Repository overview</summary><p className="muted">{repo.files.length} readable source files across {folders.size} {folders.size===1?'directory':'directories'}. This overview is calculated from the local file inventory.</p><div className="chips">{[...new Set(repo.files.map(f=>lang(f.path)))].map(l=><span className="tag" key={l}>{l} · {repo.files.filter(f=>lang(f.path)===l).length}</span>)}</div></details></section>
 <h2 className="sectiontitle"><Files size={20}/> File explorer</h2><div className="explorer"><div className="tree"><input placeholder="Filter files…" aria-label="Filter files" value={filter} onChange={e=>setFilter(e.target.value)}/>{repo.files.filter(f=>f.path.toLowerCase().includes(filter.toLowerCase())).map(f=><button className={f.path===file?'chosen':''} key={f.path} onClick={()=>setFile(f.path)}><FileCode2 size={15}/>{f.path}</button>)}{!repo.files.some(f=>f.path.toLowerCase().includes(filter.toLowerCase()))&&<p>No matching files.</p>}</div><div className="source">{current?<><div className="filetitle">{current.path}</div><SourceCode text={current.text}/></>:<div className="empty"><ChevronRight/> Select a file to read its source.</div>}</div></div></>
}
