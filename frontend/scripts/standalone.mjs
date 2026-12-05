import {readFile,writeFile} from 'node:fs/promises'
import {resolve} from 'node:path'
const dist=resolve('dist')
let html=await readFile(resolve(dist,'index.html'),'utf8')
const script=html.match(/<script\b[^>]*src="([^"]+)"[^>]*><\/script>/)
const css=html.match(/<link\b[^>]*href="([^"]+\.css)"[^>]*>/)
if(!script||!css)throw Error('Build output is missing the application bundle or stylesheet.')
const js=await readFile(resolve(dist,script[1].replace(/^\//,'')),'utf8')
const style=await readFile(resolve(dist,css[1].replace(/^\//,'')),'utf8')
html=html.replace(script[0],'').replace(css[0],()=>'<style>'+style+'</style>').replace('</body>',()=>'<script type="module">'+js.replace(/<\/script/gi,'<\\/script')+'</script></body>')
await writeFile(resolve(dist,'RepoGuard.html'),html)
