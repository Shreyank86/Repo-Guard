export type Source = { path: string; text: string }
export type Repository = { id: string; name: string; added: number; files: Source[]; sample?: boolean }
export type Evidence = { path: string; first: number; last: number; snippet: string }
export type Reply = { text: string; action: 'ANSWER'|'RETRIEVE'|'ASK'|'ABSTAIN'; reason: string; evidence: Evidence[]; events: string[] }
export type Turn = { question: string; reply: Reply }
export type Chat = { id: string; repo: string; title: string; updated: number; turns: Turn[] }
export type Workspace = { repos: Repository[]; chats: Chat[] }
export const lang = (path: string) => ({py:'Python',js:'JavaScript',ts:'TypeScript',tsx:'TypeScript',jsx:'JavaScript',md:'Markdown',json:'JSON',css:'CSS',html:'HTML',java:'Java',c:'C',cpp:'C++',rs:'Rust',go:'Go'}[path.split('.').pop() || ''] || 'Text')
export function cite(file: Source, line: number): Evidence {
  const lines=file.text.split(/\r?\n/), last=Math.min(line+5,lines.length)
  return {path:file.path,first:line,last,snippet:lines.slice(line-1,last).join('\n')}
}
export function localReply(repo: Repository, question: string): Reply {
  const q=question.trim().toLowerCase()
  const events=['Received question in local preview']
  if (/^(what|why|how|explain|this|help)[?!. ]*$/.test(q) || q.length<4) return {action:'ASK',text:'Which file, function, or feature would you like to explore?',reason:'The local search needs a more specific term.',evidence:[],events}
  if (/file types|languages|how many files/.test(q)) {
    const counts=new Map<string,number>()
    repo.files.forEach(f=>counts.set(lang(f.path),(counts.get(lang(f.path))??0)+1))
    return {action:'ANSWER',text:'This preview contains **'+repo.files.length+' source files**.\n\n'+[...counts].map(([k,v])=>'- '+k+' · '+v).join('\n'),reason:'Calculated from the local file inventory.',evidence:[],events:[...events,'Counted imported file types']}
  }
  const stop=new Set('where does this that what with from have how the and for are show explain loaded repository which find about files'.split(' '))
  const words=[...new Set(q.match(/[a-z0-9_]+/g)??[])].filter(w=>w.length>2&&!stop.has(w))
  const hits=repo.files.map(file=>{
    let best=0, line=0
    file.text.split(/\r?\n/).forEach((s,i)=>{const score=words.reduce((n,w)=>n+(s.toLowerCase().includes(w)?2:0)+(file.path.toLowerCase().includes(w)?1:0),0); if(score>best){best=score;line=i+1}})
    return {file,best,line}
  }).filter(h=>h.best).sort((a,b)=>b.best-a.best).slice(0,3)
  const evidence=hits.map(h=>cite(h.file,h.line))
  if(!hits.length)return {action:'ABSTAIN',text:'I couldn’t find matching source text. Try an exact filename or symbol from the file explorer.',reason:'Local search returned no matches.',evidence,events:[...events,'Searched imported source files','Found no matching text']}
  return {action:'RETRIEVE',text:'Local search found matching text in '+hits.map(h=>'`'+h.file.path+'`').join(', ')+'. Open a citation to read the surrounding code.',reason:'Matched question terms against filenames and source lines.',evidence,events:[...events,'Searched imported source files','Collected matching passages']}
}
export function removeRepository(state:Workspace,id:string): Workspace {
 return {repos:state.repos.filter(r=>r.id!==id),chats:state.chats.filter(c=>c.repo!==id)}
}
