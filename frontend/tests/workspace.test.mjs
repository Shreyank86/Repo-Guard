import {test} from 'node:test'
import assert from 'node:assert/strict'
import {zipSync,strToU8} from 'fflate'
import {readArchive,MAX_ZIP} from '../src/archive.ts'
import {localReply,removeRepository} from '../src/model.ts'

const zip=files=>zipSync(Object.fromEntries(Object.entries(files).map(([k,v])=>[k,strToU8(v)])))
const repo={id:'one',name:'example',added:1,files:[{path:'pkg/math.py',text:'def square(x):\n    return x*x'}]}
test('ZIP import retains source text and ignores dependencies and private dotfiles',()=>{
 assert.deepEqual(readArchive(zip({'pkg/math.py':repo.files[0].text,'.env':'secret','node_modules/a.js':'dependency'})),repo.files)
})
test('rejects oversized, empty, invalid and unsafe archives',()=>{
 for(const bytes of [new Uint8Array(MAX_ZIP+1),zip({'pic.png':'bytes'}),new Uint8Array([1,2,3]),zip({'../escape.py':'pass'})])assert.throws(()=>readArchive(bytes))
})
test('retrieval cites actual matching lines from the selected repo',()=>{
 const reply=localReply(repo,'Find square')
 assert.equal(reply.action,'RETRIEVE')
 assert.deepEqual(reply.evidence,[{path:'pkg/math.py',first:1,last:2,snippet:repo.files[0].text}])
})
test('missing terms lead to abstention, ambiguous questions to clarification',()=>{
 assert.equal(localReply(repo,'Find frobnicator').action,'ABSTAIN')
 assert.equal(localReply(repo,'How?').action,'ASK')
})
test('file count uses actual repository content',()=>{const answer=localReply(repo,'How many files?');assert.equal(answer.action,'ANSWER');assert.match(answer.text,/1 source files/)})
test('deleting a repository removes only its associated chats',()=>{
 const state={repos:[repo,{...repo,id:'two'}],chats:[{repo:'one'},{repo:'two'}]}
 assert.deepEqual(removeRepository(state,'one'),{repos:[state.repos[1]],chats:[state.chats[1]]})
})
