import {cite,type Workspace,type Source} from './model'
const raw=import.meta.glob('./sample/*.py',{eager:true,query:'?raw',import:'default'}) as Record<string,string>
export function initialWorkspace():Workspace{
 const files:Source[]=Object.entries(raw).map(([p,text])=>({path:p.replace('./sample/','pkg/'),text}))
 const file=files.find(f=>f.path.endsWith('config.py'))!
 const line=file.text.split('\n').findIndex(l=>l.startsWith('def load_config'))+1
 const now=Date.now()
 return {repos:[{id:'sample',name:'indexer-fixture',added:now,files,sample:true}],chats:[{id:'walkthrough',repo:'sample',title:'How is configuration loaded?',updated:now,turns:[{question:'How is configuration loaded?',reply:{text:'The sample loads its configuration in `pkg/config.py`. The `load_config` function reads a JSON file, checks the parsed data with `validate`, then applies keyword overrides before returning the configuration.',action:'ANSWER',reason:'This example explanation references the included test fixture.',events:['Opened bundled sample explanation'],evidence:[cite(file,line)]}}]}]}
}
const key='repoguard.workspace.v1'
export async function openStore(){
 const db=await new Promise<IDBDatabase>((resolve,reject)=>{const req=indexedDB.open(key,1);req.onupgradeneeded=()=>req.result.createObjectStore('data');req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error)})
 return {
 read:()=>new Promise<Workspace|undefined>((ok,fail)=>{const req=db.transaction('data').objectStore('data').get('workspace');req.onsuccess=()=>ok(req.result);req.onerror=()=>fail(req.error)}),
 write:(state:Workspace)=>new Promise<void>((ok,fail)=>{const tx=db.transaction('data','readwrite');tx.objectStore('data').put(state,'workspace');tx.oncomplete=()=>ok();tx.onabort=()=>fail(tx.error);tx.onerror=()=>fail(tx.error)})
 }
}
