import {ResearchWorkspace} from './ResearchWorkspace'
import {useEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {HashRouter,Link,NavLink,Navigate,Route,Routes,useLocation,useNavigate,useParams} from 'react-router-dom'
import {ArrowRight,ChevronRight,FolderGit2,Home as HomeIcon,Menu,MessageSquare,PanelLeftClose,Plus,Search,Settings,ShieldCheck,Trash2,Upload as UploadIcon,FlaskConical,Pencil,LogOut,X} from 'lucide-react'
import {Home,RepoRow,ChatRow} from './Home'
import {Auth} from './Auth'
import {ChatView} from './Chat'
import {RepoView} from './Repository'
import {Brand,Dialog} from './ui'
import {Upload} from './Upload'
import {initialWorkspace,openStore} from './preview'
import {removeRepository,type Workspace,type Chat,type Repository,type Turn} from './model'
import './style.css'

function RepositoryRoute({repos,start}:{repos:Repository[];start:(id:string)=>void}){const {id}=useParams(),r=repos.find(r=>r.id===id);return r?<RepoView key={r.id} repo={r} begin={()=>start(r.id)}/>:<Missing/>}
function ChatRoute({state,send}:{state:Workspace;send:(id:string,t:Turn)=>void}){const {id}=useParams(),c=state.chats.find(c=>c.id===id),r=state.repos.find(r=>r.id===c?.repo);return c&&r?<ChatView key={c.id} repo={r} chat={c} send={t=>send(c.id,t)}/>:<Missing/>}
function Missing(){return <section className="panel"><h1>Page unavailable</h1><Link to="/">Return to workspace</Link></section>}
type Modal='upload'|'search'|'new'|'rename'|'deleteChat'|'deleteRepo'|null
function App({initial,store}:{initial:Workspace;store?:Awaited<ReturnType<typeof openStore>>}){
 const [state,setState]=useState(initial),[modal,setModal]=useState<Modal>(null),[query,setQuery]=useState(''),[target,setTarget]=useState(''),[name,setName]=useState(''),[toast,notice]=useState(''),[compact,collapse]=useState(false),[mobile,setMobile]=useState(false)
 const [theme,setTheme]=useState(()=>localStorage.getItem('rg.theme')||'light'),[wrap,setWrap]=useState(()=>localStorage.getItem('rg.wrap')==='true'),[signed,setSigned]=useState(()=>sessionStorage.getItem('rg.preview')!=='off')
 const location=useLocation(),nav=useNavigate(),initialRef=useRef(initial)
 const chats=[...state.chats].sort((a,b)=>b.updated-a.updated)
 useEffect(()=>{if(state===initialRef.current)return;store?.write(state).catch(()=>notice('Browser storage is full or unavailable. Changes are available for this session.'))},[state,store])
 useEffect(()=>{document.documentElement.dataset.theme=theme;document.documentElement.classList.toggle('wrap',wrap);localStorage.setItem('rg.theme',theme);localStorage.setItem('rg.wrap',String(wrap))},[theme,wrap])
 useEffect(()=>{setMobile(false);setModal(null);setQuery('')},[location.pathname])
 useEffect(()=>{if(!toast)return;const t=setTimeout(()=>notice(''),5500);return()=>clearTimeout(t)},[toast])
 useEffect(()=>{const key=(e:KeyboardEvent)=>{if(signed&&!location.pathname.startsWith('/account')&&(e.metaKey||e.ctrlKey)&&e.key==='k'){e.preventDefault();setQuery('');setModal('search')}if(e.key==='Escape')setMobile(false)};window.addEventListener('keydown',key);return()=>window.removeEventListener('keydown',key)},[signed,location.pathname])
 function start(id:string){const c:Chat={id:crypto.randomUUID(),repo:id,title:'New conversation',updated:Date.now(),turns:[]};setState(s=>({...s,chats:[c,...s.chats]}));setModal(null);nav('/chat/'+c.id)}
 function send(id:string,t:Turn){setState(s=>({...s,chats:s.chats.map(c=>c.id===id?{...c,title:c.turns.length===0&&c.title==='New conversation'?t.question.slice(0,65):c.title,updated:Date.now(),turns:[...c.turns,t]}:c)}))}
 function enter(){sessionStorage.setItem('rg.preview','on');setSigned(true);nav('/')}
 function exit(){sessionStorage.setItem('rg.preview','off');setSigned(false);nav('/account/sign-in')}
 function open(m:Modal,id=''){setTarget(id);setQuery('');setModal(m);setMobile(false)}
 if(location.pathname.startsWith('/account/'))return <Routes><Route path="/account/:flow" element={<Auth key={location.pathname} enter={enter}/>}/></Routes>
 if(!signed)return <Navigate to="/account/sign-in" replace/>
 const label=location.pathname.startsWith('/repo')?'Repositories':location.pathname.startsWith('/chat')||location.pathname==='/conversations'?'Conversations':location.pathname==='/settings'?'Settings':'Overview'
 const menu=[['/','Overview',HomeIcon],['/repositories','Repositories',FolderGit2],['/conversations','Conversations',MessageSquare]] as const
 return <div className={'shell '+(compact?'compact ':'')+(mobile?'mobileopen':'')}>
 {mobile&&<button className="scrim" aria-label="Close navigation" onClick={()=>setMobile(false)}/>}
 <aside className="sidebar"><div className="brandrow"><Link to="/" aria-label="RepoGuard home"><Brand/></Link><button className="mobileonly icon" aria-label="Close navigation" onClick={()=>setMobile(false)}><X/></button></div><button className="newchat" onClick={()=>open('new')} title="New conversation"><Plus size={17}/><span>New conversation</span></button>
 <div className="navlabel">Workspace</div><nav>{menu.map(([url,label,Icon])=><NavLink end={url==='/'} key={url} to={url} title={label}><Icon size={18}/><span>{label}</span></NavLink>)}<button onClick={()=>open('search')} title="Search workspace"><Search size={18}/><span>Search workspace</span><kbd>Ctrl K</kbd></button></nav>
 <div className="recentnav"><div className="navlabel">Recent conversations</div>{chats.slice(0,5).map(c=><NavLink key={c.id} to={'/chat/'+c.id}><MessageSquare size={14}/><span>{c.title}</span></NavLink>)}</div>
 <div className="sidebottom"><NavLink to="/settings" title="Settings"><Settings size={18}/><span>Settings</span></NavLink><Link className="profile" to="/settings" title="Local profile"><span className="avatar">L</span><span><strong>Local developer</strong><small>Preview profile</small></span></Link></div></aside>
 <main className="main"><header className="topbar"><button className="icon desktoponly" aria-label="Toggle sidebar" onClick={()=>collapse(!compact)}><PanelLeftClose size={18}/></button><button className="icon mobileonly" aria-label="Open navigation" onClick={()=>setMobile(true)}><Menu/></button><span>Workspace</span><ChevronRight size={13}/><strong>{label}</strong><span className="previewbadge"><FlaskConical size={13}/> Local preview</span></header>
 <div className={'content '+(location.pathname.startsWith('/chat/')?'chatcontent':'')}><Routes>
 <Route path="/" element={<Home repos={state.repos} chats={chats} upload={()=>open('upload')}/>}/>
 <Route path="/repositories" element={<><div className="pagehead"><div><h1>Repositories</h1><p>Explore the source files in your workspace.</p></div><button className="btn primary" onClick={()=>open('upload')}><UploadIcon size={16}/> Upload repository</button></div><div className="listbox">{state.repos.map(r=><RepoRow key={r.id} repo={r}/>)}{!state.repos.length&&<p className="empty">Upload your first ZIP to get started.</p>}</div></>}/>
 <Route path="/repositories/:id" element={<RepositoryRoute repos={state.repos} start={start}/>}/>
 <Route path="/conversations" element={<><div className="pagehead"><div><h1>Conversations</h1><p>Return to a question and its repository evidence.</p></div><button className="btn primary" onClick={()=>open('new')}><Plus size={16}/> New conversation</button></div><div className="listbox">{chats.map(c=><div className="managed" key={c.id}><ChatRow chat={c} repo={state.repos.find(r=>r.id===c.repo)}/><button className="icon" aria-label={'Rename '+c.title} onClick={()=>{setName(c.title);open('rename',c.id)}}><Pencil size={16}/></button><button className="icon" aria-label={'Delete '+c.title} onClick={()=>open('deleteChat',c.id)}><Trash2 size={16}/></button></div>)}{!chats.length&&<p className="empty">Start a conversation to see it here.</p>}</div></>}/>
 <Route path="/chat/:id" element={<ChatRoute state={state} send={send}/>}/>
 <Route path="/settings" element={<><div className="pagehead"><div><h1>Settings</h1><p>Manage this browser’s workspace and display preferences.</p></div></div><section className="panel settings"><h2>Preview profile</h2><p>Local developer · Browser-only workspace</p><button className="btn" onClick={exit}><LogOut size={15}/> Exit preview</button></section><section className="panel settings"><h2>Appearance</h2><label>Theme<select value={theme} onChange={e=>setTheme(e.target.value)}><option value="light">Light</option><option value="dark">Dark</option></select></label><label>Wrap source lines<input type="checkbox" checked={wrap} onChange={e=>setWrap(e.target.checked)}/></label></section><section className="panel settings"><h2>Repository storage</h2><p>Preview files are stored in this browser profile. Anyone using this profile can open them.</p>{state.repos.map(r=><div className="settingrow" key={r.id}><strong>{r.name}</strong><button className="icon" aria-label={'Delete '+r.name} onClick={()=>open('deleteRepo',r.id)}><Trash2 size={16}/></button></div>)}</section></>}/>
 <Route path="*" element={<Missing/>}/></Routes></div><footer><ShieldCheck size={14}/> RepoGuard workspace <span>Frontend preview</span></footer></main>
 {modal==='upload'&&<Upload close={()=>setModal(null)} add={r=>{setState(s=>({...s,repos:[r,...s.repos]}));notice('Repository opened locally.');nav('/repositories/'+r.id);setModal(null)}}/>}
 {(modal==='new'||modal==='search')&&<Dialog title={modal==='new'?'Choose a repository':'Search workspace'} close={()=>setModal(null)}><input autoFocus className="full" placeholder={modal==='new'?'Filter repositories…':'Find repositories or conversations…'} aria-label="Search" value={query} onChange={e=>setQuery(e.target.value)}/><div className="picklist">{state.repos.filter(r=>r.name.toLowerCase().includes(query.toLowerCase())).map(r=><button key={r.id} onClick={()=>{if(modal==='new')start(r.id);else{nav('/repositories/'+r.id);setModal(null)}}}><FolderGit2 size={17}/>{r.name}<ArrowRight size={14}/></button>)}{modal==='search'&&chats.filter(c=>c.title.toLowerCase().includes(query.toLowerCase())).map(c=><button key={c.id} onClick={()=>{nav('/chat/'+c.id);setModal(null)}}><MessageSquare size={16}/>{c.title}<small>{state.repos.find(r=>r.id===c.repo)?.name}</small></button>)}{!state.repos.some(r=>r.name.toLowerCase().includes(query.toLowerCase()))&&!(modal==='search'&&chats.some(c=>c.title.toLowerCase().includes(query.toLowerCase())))&&<p>No matches found.</p>}</div>{modal==='new'&&!state.repos.length&&<button className="btn primary" onClick={()=>open('upload')}>Upload repository</button>}</Dialog>}
 {modal==='rename'&&<Dialog title="Rename conversation" close={()=>setModal(null)}><form onSubmit={e=>{e.preventDefault();if(name.trim()){setState(s=>({...s,chats:s.chats.map(c=>c.id===target?{...c,title:name.trim()}:c)}));setModal(null)}}}><label>Conversation title<input autoFocus maxLength={100} required value={name} onChange={e=>setName(e.target.value)}/></label><button className="btn primary" disabled={!name.trim()}>Save title</button></form></Dialog>}
 {(modal==='deleteRepo'||modal==='deleteChat')&&<Dialog title={'Delete '+(modal==='deleteRepo'?'repository':'conversation')+'?'} close={()=>setModal(null)}><p>{modal==='deleteRepo'?'This removes “'+state.repos.find(r=>r.id===target)?.name+'”, its source files, and its conversations from this browser.':'This removes “'+state.chats.find(c=>c.id===target)?.title+'” and its messages from this browser.'}</p><div className="actions"><button className="btn" onClick={()=>setModal(null)}>Cancel</button><button className="btn danger" onClick={()=>{setState(s=>modal==='deleteRepo'?removeRepository(s,target):{...s,chats:s.chats.filter(c=>c.id!==target)});setModal(null);notice('Deleted from this workspace.')}}>Delete</button></div></Dialog>}
 {toast&&<div className="toast" role="status">{toast}</div>}</div>
}
async function mount(){let initial=initialWorkspace(),store;try{store=await openStore();initial=(await store.read())??initial}catch{/* Browser session can run without IndexedDB. */}createRoot(document.getElementById('root')!).render(<HashRouter><App initial={initial} store={store}/></HashRouter>)}
if(location.pathname.startsWith('/app/')){
  createRoot(document.getElementById('root')!).render(<ResearchWorkspace/>)
}else{
  void mount()
}
