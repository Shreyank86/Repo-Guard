import {after,before,test} from 'node:test'
import assert from 'node:assert/strict'
import {createElement as h} from 'react'
import {renderToStaticMarkup} from 'react-dom/server'
import {MemoryRouter,Routes,Route} from 'react-router-dom'
import {build} from 'vite'
import {mkdtemp,rm} from 'node:fs/promises'
import {pathToFileURL} from 'node:url'
import {resolve} from 'node:path'

let components, output
before(async()=>{
 output=await mkdtemp(resolve('node_modules/.rg-tests-'))
 const modules=['Home','Auth','Chat','Repository','Upload','ui']
 await build({logLevel:'error',build:{ssr:true,outDir:output,rollupOptions:{
 input:Object.fromEntries(modules.map(name=>[name,resolve('src/'+name+'.tsx')])),
 output:{format:'es',entryFileNames:'[name].mjs'}
 }}})
 components=Object.assign({},...await Promise.all(modules.map(name=>import(pathToFileURL(resolve(output,name+'.mjs')).href))))
})
after(async()=>{if(output)await rm(output,{recursive:true,force:true})})
const render=(node,path='/')=>renderToStaticMarkup(h(MemoryRouter,{initialEntries:[path]},node))
const repo={id:'repo-a',name:'Sample project',files:[{path:'app.py',text:'print(1)'}],added:1}
test('home provides navigation, repository count and an empty conversation state',()=>{
 const html=render(h(components.Home,{repos:[repo],chats:[],upload(){}}))
 assert.match(html,/Upload repository/);assert.match(html,/href="\/repositories\/repo-a"/);assert.match(html,/Start a conversation/)
})
test('account routes render each form and explicitly identify preview mode',()=>{
 for(const [flow,title] of [['sign-in','Sign in'],['sign-up','Create account'],['forgot','Forgot password'],['reset','Reset password']]){
  const html=render(h(Routes,null,h(Route,{path:'/account/:flow',element:h(components.Auth,{enter(){}})})),'/account/'+flow)
  assert.ok(html.includes('<h1>'+title+'</h1>'));assert.match(html,/Enter local preview/)
 }
})
test('ZIP upload describes actual archive limits',()=>{
 const html=render(h(components.Upload,{close(){},add(){}}))
 assert.match(html,/accept=".zip"/);assert.match(html,/4 MiB/)
})
test('repository file explorer renders source paths',()=>{
 const html=render(h(components.RepoView,{repo,begin(){}}));assert.match(html,/app.py/);assert.match(html,/Filter files/)
})
test('chat exposes citations and decision inspection',()=>{
 const e={path:'app.py',first:1,last:1,snippet:'print(1)'}
 const chat={id:'q',repo:repo.id,title:'Sample',turns:[{question:'Which file?',reply:{action:'RETRIEVE',text:'See `app.py`.',evidence:[e],events:[],reason:'Local match.'}}]}
 const html=render(h(components.ChatView,{repo,chat,send(){}}));assert.match(html,/Inspect decision/);assert.match(html,/L1–1/);assert.match(html,/aria-label="Send question"/)
})
test('untrusted markup remains inert and citation ranges are highlighted',()=>{
 const html=render(h(components.Markdown,{text:'<img src=x onerror=alert(1)>'}));assert.ok(!html.includes('<img'))
 const code=render(h(components.SourceCode,{text:'first\nsecond',highlight:{first:2,last:2}}));assert.equal(code.match(/class="highlight"/g)?.length,1)
})

