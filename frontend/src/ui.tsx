import {useEffect,useRef,type ReactNode} from 'react'
import {X,ShieldCheck,Copy,FileCode2} from 'lucide-react'
import {marked,type Token} from 'marked'
import type {Evidence} from './model'

export function Brand(){return <div className="brand"><span className="brandicon"><ShieldCheck size={24}/></span>RepoGuard</div>}
export function Dialog({title,close,children,side=false}:{title:string;close:()=>void;children:ReactNode;side?:boolean}){
 const ref=useRef<HTMLDialogElement>(null)
 useEffect(()=>{const el=ref.current!;el.showModal();return()=>el.close()},[])
 return <dialog ref={ref} className={side?'drawer':''} onCancel={close} onClick={e=>{if(e.target===ref.current)close()}}><div className="dialoginside"><header><h2>{title}</h2><button className="icon" onClick={close} aria-label="Close dialog"><X/></button></header>{children}</div></dialog>
}
export function CopyText({text}:{text:string}){const btn=useRef<HTMLButtonElement>(null);return <button className="subtle" ref={btn} onClick={async()=>{try{await navigator.clipboard.writeText(text);btn.current!.innerText='Copied'}catch{btn.current!.innerText='Copy unavailable'}}}><Copy size={14}/> Copy</button>}
function color(line:string){
 return line.split(/(#[^\n]*|\/\/[^\n]*|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\b(?:def|return|class|import|from|const|let|function|async|await|if|else|export|True|False|None)\b)/g).map((v,i)=><span key={i} className={i%2?(v.startsWith('#')||v.startsWith('//')?'comment':/^["']/.test(v)?'str':'kw'):undefined}>{v}</span>)
}
export function SourceCode({text,start=1,highlight}:{text:string;start?:number;highlight?:Evidence}){
 const ref=useRef<HTMLDivElement>(null)
 useEffect(()=>{ref.current?.querySelector('.highlight')?.scrollIntoView({block:'nearest'})},[highlight])
 return <div className="codebox" ref={ref}><pre>{text.split(/\r?\n/).map((l,i)=><div key={i} className={highlight&&i+start>=highlight.first&&i+start<=highlight.last?'highlight':''}><span className="ln">{start+i}</span>{color(l)}{'\n'}</div>)}</pre></div>
}
function tokens(list:Token[]):ReactNode{return list.map((t,i)=>{
 const nested='tokens' in t && Array.isArray(t.tokens)?tokens(t.tokens):null
 switch(t.type){
 case 'heading':return <h3 key={i}>{nested}</h3>
 case 'paragraph':return <p key={i}>{nested}</p>
 case 'strong':return <strong key={i}>{nested}</strong>
 case 'em':return <em key={i}>{nested}</em>
 case 'codespan':return <code key={i}>{t.text}</code>
 case 'code':return <section key={i}><CopyText text={t.text}/><SourceCode text={t.text}/></section>
 case 'list':{const Tag=t.ordered?'ol':'ul';return <Tag key={i}>{t.items.map((item: {tokens:Token[]},j:number)=><li key={j}>{tokens(item.tokens)}</li>)}</Tag>}
 case 'table':return <div key={i} className="scroll"><table><thead><tr>{t.header.map((cell:{tokens:Token[]},j:number)=><th key={j}>{tokens(cell.tokens)}</th>)}</tr></thead><tbody>{t.rows.map((row:{tokens:Token[]}[],k:number)=><tr key={k}>{row.map((cell,j)=><td key={j}>{tokens(cell.tokens)}</td>)}</tr>)}</tbody></table></div>
 case 'br':return <br key={i}/>
 default:return <span key={i}>{nested??('text' in t?String(t.text):t.raw)}</span>
 }
})}
export function Markdown({text}:{text:string}){return <div className="markdown">{tokens(marked.lexer(text))}</div>}
export function Citation({item,open}:{item:Evidence;open:()=>void}){return <button className="citation" onClick={open}><FileCode2 size={15}/>{item.path}<small>L{item.first}–{item.last}</small></button>}
