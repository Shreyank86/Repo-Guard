import {readArchive} from './archive'
self.onmessage=({data}:{data:ArrayBuffer})=>{try{self.postMessage({files:readArchive(new Uint8Array(data))})}catch(error){self.postMessage({error:error instanceof Error && /preview limit|contains|Choose a ZIP/.test(error.message)?error.message:'This ZIP could not be read. Choose a valid, unencrypted archive.'})}}
