import {unzipSync} from 'fflate'
import type {Source} from './model.ts'
export const MAX_ZIP=4*1024*1024
export function readArchive(bytes:Uint8Array):Source[]{
 if(bytes.length>MAX_ZIP)throw Error('Choose a ZIP smaller than 4 MiB.')
 let size=0,count=0
 const decoder=new TextDecoder('utf-8',{fatal:true})
 const contents=unzipSync(bytes,{filter(entry){
   const path=entry.name
   if(++count>3000)throw Error('Archive exceeds the 3,000-entry preview limit.')
   if (/^[a-z]:|^[/\\]|\\|[\u0000-\u001f]/i.test(path)||path.split('/').includes('..'))throw Error('Archive contains an invalid path.')
   if(path.split('/').some(part=>part.startsWith('.')||['node_modules','dist','build','__pycache__','vendor'].includes(part)))return false
   if(!/\.(py|[cm]?[jt]sx?|java|c|cpp|h|hpp|rs|go|md|txt|json|ya?ml|toml|css|html|sql|sh|kt|rb|php|vue|svelte)$/i.test(path))return false
   if(entry.originalSize>256*1024)return false
   size+=entry.originalSize
   if(size>3*1024*1024)throw Error('Source text exceeds the 3 MiB preview limit.')
   return true
 }})
 const files:Source[]=[]
 for(const [path,data] of Object.entries(contents)){
   try {const text=decoder.decode(data);if(!text.includes('\0'))files.push({path,text})}catch{/* Binary content in a text extension. */}
 }
 if(!files.length)throw Error('The ZIP contains no supported text source files.')
 return files.sort((a,b)=>a.path.localeCompare(b.path))
}
