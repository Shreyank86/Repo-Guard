import {useState} from 'react'
import {Link,useParams} from 'react-router-dom'
import {z} from 'zod'
import {Brand} from './ui'
export function Auth({enter}:{enter:()=>void}){
 const {flow='sign-in'}=useParams();const [message,setMessage]=useState('')
 const reset=flow==='reset',forgot=flow==='forgot',signup=flow==='sign-up'
 const title=reset?'Reset password':forgot?'Forgot password':signup?'Create account':'Sign in'
 return <main className="auth"><Brand/><section className="panel"><div className="kicker">Account preview</div><h1>{title}</h1><p>Cognito will be connected with the backend. Use example details to preview this screen.</p><form onSubmit={e=>{e.preventDefault();setMessage(forgot?'Recovery email delivery requires Cognito.':reset?'Password changes require Cognito.':signup?'Account registration requires Cognito.':'Account sign-in requires Cognito.')}}>
 {!reset&&<label>Email<input type="email" required placeholder="developer@example.com" onBlur={e=>{if(e.target.value&&!z.email().safeParse(e.target.value).success)setMessage('Enter a valid email address.')}}/></label>}
 {reset&&<label>Reset code<input required autoComplete="off"/></label>}
 {!forgot&&<label>{reset?'New password':'Password'}<input type="password" required minLength={signup||reset?8:1} autoComplete="off" placeholder="Example password"/></label>}<button className="btn primary">{title}</button></form>{message&&<p role="status">{message}</p>}
 <div className="authlinks">{!forgot&&!reset&&<Link to="/account/forgot">Forgot password?</Link>}{forgot&&<Link to="/account/reset">Enter reset code</Link>}<Link to={signup||forgot||reset?'/account/sign-in':'/account/sign-up'}>{signup||forgot||reset?'Sign in':'Create account'}</Link></div><hr/><button className="btn" onClick={enter}>Enter local preview</button></section></main>
}
