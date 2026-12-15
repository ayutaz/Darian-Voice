const clamp=(x,l,h)=>Math.max(l,Math.min(h,x))
const half=u=>(u&32768?-1:1)*((u&1023)+(u&31744?1024:0))*2**(Math.max(1,u>>10&31)-25)

export function gaussian(seed=73) {
    let x=seed|0 || 1,spare
    const uniform=()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return ((x>>>0)+.5)/4294967296}
    return ()=>{
        if(spare!=null){const z=spare;spare=null;return z}
        const radius=Math.sqrt(-2*Math.log(uniform())),a=2*Math.PI*uniform()
        spare=radius*Math.sin(a)
        return radius*Math.cos(a)
    }
}

export function inhale(engine,weights,before,after,seed,amount){
    function gap(x,back){
        let i=0
        while(i<x.length&&Math.abs(x[back?x.length-1-i:i])<.003)i++
        return Math.max(0,i-330)
    }
    const lead=gap(before,true),tail=gap(after,false)
    const rng=gaussian(Math.imul(seed+173,0x85ebca6b)),z=weights.slice(0,70)
    for(let j=1;j<7;j++){
        const u=clamp(rng(),-1.74,1.74)*.91
        for(let k=0;k<70;k++)z[k]+=u*weights[j*70+k]
    }
    const n=Math.min(clamp(Math.round(Math.exp(z[69])),12,31),Math.floor((lead+tail)/256))
    if(n<10)return
    function at(i,u,n){
        let a=clamp(u,0,n-1),v=Math.floor(a)
        return z[i+v]*(1+v-a)+z[i+Math.min(n-1,v+1)]*(a-v)
    }
    const x=new Float32Array(n*85)
    for(let i=0;i<n;i++){
        const t=(i+.5)/n,w=clamp((t-.125)/.375,0,2),e=at(0,t*8,9)-5.38
        const j=Math.floor(w)
        for(let k=0;k<80;k++){
            const band=l=>at(9+20*l,(k-1.5)/4,20)
            const level=band(j)*(1+j-w)+band(Math.min(2,j+1))*(w-j)
            x[i*85+k]=(level+e+6)/2.3
        }
        x.set([-.4,-1,-1,-1,(e+4)*.5],85*i+80)
    }
    const v=engine.wave(x,Float32Array.from({length:n*256},rng),.31,null,false,true)
    const sum=(s,a)=>s+a*a
    const norm=y=>Math.sqrt(y.reduce(sum,0)/y.length)
    const gain=amount*norm(before)/Math.max(norm(v),1e-5)
    const pivot=lead-Math.round(.52*(lead+tail-v.length))
    for(let i=0;i<v.length;i++){
        const w=Math.sin(1.570796*clamp(Math.min(i,v.length-1-i)/570,0,1))
        const j=i-pivot
        const d=gain*w*w*v[i]
        if(j<0)before[before.length+j]+=d
        else after[j]+=d
    }
    return true
}

function average(x,width,col,span) {
    const a=x.slice(),n=x.length/width
    for(let i=0;i<n;i++){
        const start=Math.max(0,i-span),end=Math.min(n,i+span+1)
        let v=0
        for(let j=start;j<end;j++)v+=a[j*width+col]
        x[i*width+col]=v/(end-start)
    }
}

function nasal(t,l,x){
    let j=t.length-1,end=x.length/85
    while(j>0&&t[j]<17)end-=l[j--]
    if(t[j]<32||t[j]>34)return
    let floor=Infinity
    for(let i=end-Math.min(l[j],18);i<end;i++){
        const a=i*85
        let hi=0
        for(let k=40;k<80;k++)hi+=x[a+k]/40
        floor=Math.min(floor,hi)
        const voiced=clamp((x[a+81]+.09)*1.4,0,1)
        const gain=voiced*clamp(hi-floor-.17,0,.89)
        for(let k=0;k<80;k++)x[a+k]-=gain*clamp((k-7)/27,0,1)
    }
}

function take(table,seed,variation){
    const draw=gaussian(Math.imul(seed+63,0x9e3779b9))
    const z=Array.from({length:16},()=>clamp(draw(),-1.9,1.9)*variation)
    return Array.from({length:26},(_,i)=>z.reduce((x,u,j)=>x+table[16*i+j]*u,0))
}

function shape(t,l,delta,p){
    const n=Math.max(1,t.filter(v=>v>=17).length)
    function at(k,r){
        const x=6*clamp((r-.03)/.94,0,1)
        const a=Math.floor(x),b=Math.min(6,a+1)
        return (1-x+a)*delta[k+a]+(x-a)*delta[k+b]
    }
    let rank=0,pos=0,rest=0
    for(let i=0;i<t.length;pos+=l[i++]){
        if(t[i]<17)continue
        if(p){
            for(let j=0;j<l[i];j++){
                const r=(rank+(j+.5)/l[i])/n
                p[5*(pos+j)]+=.74*clamp(at(5,r),-.51,.51)
                p[5*(pos+j)+4]+=.62*clamp(at(12,r),-.24,.24)
            }
        }else{
            const v=l[i]*Math.exp(.95*clamp(at(19,(rank+.5)/n),-.21,.21))+rest
            l[i]=clamp(Math.round(v),2,70)
            rest=clamp(v-l[i],-.5,.5)
        }
        rank++
    }
}

function timing(t,s,l,connected){
    let final=false
    for(let i=t.length-2;i>0;i--){
        if(t[i]<17)final=t[i]>=5&&t[i]<=10
        if(t[i]===3&&l[i]<14)l[i]=0
        if(t[i]<43)continue
        const rate=s[i]===1?(final?1.14:1.09):s[i]?1:.92
        l[i]=Math.max(2,Math.round(l[i]*rate))
    }
    if(!connected)return
    let start=1
    for(let i=1;i<t.length-1;i++){
        if(t[i]>=17)continue
        if(t[i]===3&&!s.slice(start,i).some(Boolean)){
            let rest=0
            for(let j=start;j<i;j++){
                const n=l[j]*(t[j]>=43?.86:.9132)+rest
                l[j]=Math.max(2,Math.round(n))
                rest=n-l[j]
            }
        }
        if(t[i]>=5&&t[i]<=10&&i<t.length-2&&l[i]>4)l[i]=Math.max(4,Math.round(.78*l[i]))
        start=i+1
    }
}

function emphasize(t,s,l,p,[spread,contrast,accent,rise]){
    const len=p.length/5
    let sum=0,w=0,pos=0
    const marks=new Float32Array(len)
    for(let i=0;i<len;i++){
        const k=clamp(p[5*i+2]+.3,0,1)
        sum+=p[5*i]*k
        w+=k
    }
    for(let i=0;i<t.length;pos+=l[i++]){
        if(t[i]<43||!s[i])continue
        const a=accent*(s[i]===1?1:.38),c=pos+l[i]*.35,n=clamp(l[i]*.85,5,10)
        for(let j=Math.max(0,pos-20);j<Math.min(len,pos+l[i]+24);j++){
            const u=(j-c)/n
            marks[j]+=a*(Math.exp(-.5*u*u)-.72*Math.exp(-.5*(u-1.6)**2))
        }
    }
    const mid=sum/Math.max(1,w),q=p.slice()
    average(q,5,0,6)
    for(let i=0;i<len;i++){
        const a=i*5
        const lead=q[Math.min(len-1,i+2)*5+4]-q[Math.max(0,i-2)*5+4]
        const motion=marks[i]+rise*lead+contrast*(p[a]-q[a])
        p[a]=mid+clamp(spread*(p[a]-mid)+motion,-1.58,1.78)
        p[a+4]+=.16*marks[i]
    }
}

export function describe(t,s) {
    const n=t.length,x=new Float32Array(n*36),total=t.filter(q=>q>=17).length
    const space=i=>t[i]<17
    const punctuation=i=>[1,2,5,6,7,8,9,10,15,16].includes(t[i])
    const strong=i=>s[i]>0&&t[i]>=43
    let count=0
    for(let i=0;i<n;i++){
        const boundary=(match,dir)=>{
            let j=i
            while(j>0&&j<n-1&&!match(j))j+=dir
            return j
        }
        const q=t[i],a=boundary(space,-1),b=boundary(space,1)
        const c=boundary(punctuation,-1),d=boundary(punctuation,1)
        count+=+(q>=17)
        const row=[q>=17,q>=43,strong(i),q===3,q===5,q===7,q===8,
            t[d]===7,t[d]===8,t[d]===5,t[c]===5,[17,19,21,23,25,27,29,31,39].includes(q),q>=32&&q<=38,
            (i-a)/(b-a+1),(b-i)/(b-a+1),(i-c)/(d-c+1),(d-i)/(d-c+1),(count+.5)/(total+1),
            Math.log1p(b-a)/3,Math.log1p(d-c)/4]
        for(const z of [i-a,b-i,i-c,d-i,i-boundary(strong,-1),boundary(strong,1)-i,i,n-1-i])
            row.push(Math.exp(-z*.45),Math.exp(-z*.08))
        x.set(row,i*36)
    }
    return x
}

export class Engine {
    constructor(wasm,metadata){
        this.info=metadata
        this.fn=new WebAssembly.Instance(new WebAssembly.Module(wasm),{
            env:{expf:Math.exp,cosf:Math.cos,sinf:Math.sin}
        }).exports
        this.fn.memory.grow(768)
        this.mem=this.fn.memory.buffer
        this.pos=Number(this.fn.__heap_base)
        this.w={}
        this.base=this.alloc(this.fn.bank_size())
        const peaks=this.write(metadata.peaks)
        this.fn.bank(peaks.byteOffset,this.base.byteOffset)
    }

    alloc(n){
        if(!Number.isSafeInteger(n)||n<0||this.pos+4*n>this.mem.byteLength)
            throw Error('Please use a shorter passage.')
        const a=new Float32Array(this.mem,this.pos,n)
        this.pos+=4*n
        return a
    }

    write(x){
        const z=this.alloc(x.length)
        z.set(x)
        return z
    }

    weights(data,bits,layout){
        let p=0
        const fp=()=>{p+=2;return half(data[p-2]|data[p-1]<<8)}
        for(const [key,size] of layout){
            const y=this.alloc(Math.abs(size))
            if(key)this.w[key]=y
            if(size<0){
                for(let i=0;i<y.length;i++)y[i]=fp()
            }else{
                const groups=Math.ceil(size/64),scales=Float32Array.from({length:groups},fp)
                for(let i=0;i<size;i++){
                    const offset=p+(i*bits>>3)
                    const v=(data[offset]|data[offset+1]<<8)>>(i*bits&7)
                    y[i]=((v&((1<<bits)-1))-(1<<(bits-1)))*scales[i>>6]
                }
                p+=groups*8*bits
            }
        }
        if(p!==data.length)throw Error('Voice length does not match the model.')
        const proj=this.w["v.proj"]
        if(proj)this.fn.fold(this.base.byteOffset,proj.byteOffset,proj.length/642)
        this.start=this.pos
    }

    linear(x,name,a){
        const p=this.w[name],b=p.length/a
        const y=this.alloc(x.length*b/a)
        this.fn.project(x.byteOffset,p.byteOffset,y.byteOffset,x.length/a,a,b)
        return y
    }

    norm(x,name){
        const p=this.w[name],c=p.length,y=this.alloc(x.length)
        this.fn.norm(x.byteOffset,p.byteOffset,y.byteOffset,x.length/c,c)
        return y
    }

    blocks(x,prefix,dilations){
        const pos=this.pos
        for(let i=0;;i++){
            const name=prefix+'.'+i,p=this.w[name+'.norm']
            if(!p)break
            const c=p.length,proj=this.info.shared?.[name]??name
            const qkv=this.w[proj+'.qkv']
            if(qkv){
                if(x.length/c>640)throw Error('Please split the sentence.')
                this.fn.attend(x.byteOffset,p.byteOffset,this.alloc(x.length*4).byteOffset,x.length/c,c,qkv.byteOffset)
            }else{
                this.fn.mix(x.byteOffset,p.byteOffset,this.alloc(x.length).byteOffset,x.length/c,c,dilations[i]??1,this.w[proj+'.up'].byteOffset)
            }
            this.pos=pos
        }
        return x
    }

    mlp(x,name,a){
        const z=this.linear(x,name+'.0',a)
        for(let i=0;i<z.length;i++)z[i]/=1+Math.exp(-z[i])
        return this.linear(z,name+'.2',z.length*a/x.length)
    }

    head(x,name,c){return this.linear(this.norm(x,name+'.0'),name+'.1',c)}

    plan(t,s,{profile,style=0,speed=1,pause=1,steps=6,temperature=.7,seed=73,ending,phrases,expression,variation=.62}={}){
        this.pos=this.start
        if(t.length>640||t.length!==s.length||!(speed>0))throw Error('Check the text and speed.')
        const {c}=this.info
        const h=this.linear(this.write(describe(t,s)),'r.info',36)
        const w=this.w
        const delta=w['r.takes']&&variation?take(w['r.takes'],seed,variation):null
        if(delta)profile=profile.map((v,i)=>v+[.75,.86,.51,.65,.55][i]*clamp(delta[i],-.73,.73))
        const turns=this.linear(this.write(profile),'r.profile',5)
        for(let i=0;i<t.length;i++){
            for(let j=0;j<c;j++){
                h[c*i+j]+=w['r.phone'][t[i]*c+j]+.31*w['r.stress'][s[i]*c+j]+.21*w['r.style'][style*c+j]+.47*turns[j]
            }
        }
        const ctx=this.norm(this.blocks(h,'r.encode',[]),'r.post')
        const dur=this.mlp(ctx,'r.duration',c)
        if(w['r.guide'])this.contours(t,ctx,dur,steps,temperature,seed)
        const lengths=Array.from(t,(id,i)=>{
            const n=Math.expm1(clamp(dur[i*2]*.65+2.1,0,5))/speed
            if(i===0||i===t.length-1)return i===0?16:20
            return id>=17?clamp(Math.round(n),2,60):dur[2*i+1]>0?clamp(Math.round(pause*n),1,90):0
        })
        if(ending!=null){
            lengths[t.length-2]=0
            for(let j=t.length-3;j>0;j--){
                if(t[j]>=43){
                    lengths[j]=Math.max(8,Math.round(lengths[j]*1.09))
                    break
                }
                if(t[j]>=17)lengths[j]=Math.max(lengths[j],j===t.length-3?8:4)
            }
        }
        if(phrases)for(let i=1;i<t.length-2;i++){
            if(t[i]<17&&lengths[i]>6)lengths[i]=Math.max(5,Math.round(.68*lengths[i]))
        }
        if(expression)timing(t,s,lengths,ending!=null)
        if(delta)shape(t,lengths,delta)
        if(expression&&t.length>3){
            if(ending!=null&&t[1]===18&&(t[2]===35||t[2]===36))lengths[1]=Math.max(8,lengths[1])
            const hold=(i,n)=>lengths[i]=Math.max(lengths[i],Math.round(n/speed))
            if(t[1]===31||t[1]===26)hold(1,5)
            if(t[1]>=35&&t[1]<=38)hold(1,7)
            if(t[1]>=17&&t[1]<43&&t[2]>=43&&t[3]<17)hold(2,6)
            for(let i=1;i<t.length-1;i++)if(t[i]===44&&t[i-1]<17&&t[i+1]<17)hold(i,5)
        }
        const size=lengths.reduce((a,b)=>a+b,0)
        if(size>2400)throw Error('Please split the sentence into shorter parts.')
        const clock=this.alloc(8*size)
        let frame=0
        for(const n of lengths)for(let j=0;j<n;j++){
            const u=(j+.5)/n
            clock.set([u,u*u,Math.log1p(n)*.4,Math.exp(-.5*(j+.5)),Math.exp(-.5*(n-j-.5)),Math.abs(u-.5),Math.sin(Math.PI*u),Math.cos(Math.PI*u)],frame++*8)
        }
        const z=this.mlp(clock,'r.time',8)
        frame=0
        for(let i=0;i<t.length;i++)for(let j=0;j<lengths[i];j++,frame++)
            for(let k=0;k<c;k++)z[c*frame+k]+=ctx[i*c+k]
        this.blocks(z,'r.before',[1,2,4,8,1])
        const pros=this.head(z,'r.prosody',c)
        average(pros,5,0,3)
        if(ending!=null)this.ending(t,lengths,pros,ending,expression?1.55:1)
        if(phrases)this.inflect(t,lengths,pros,phrases)
        if(expression)emphasize(t,s,lengths,pros,expression)
        if(delta)shape(t,lengths,delta,pros)
        const x=this.spectrum(z,pros)
        if(steps>0){
            if(w['r.tint'])this.pulse(z,x,pros,steps,temperature,seed)
            else if(w['r.origin'])this.refine(z,x,steps,temperature,seed)
            if(this.info.detail)this.detail(x,steps,temperature,seed)
        }
        if(expression&&ending!=null)nasal(t,lengths,x)
        const link=w['r.bridge.1']?this.head(z,'r.bridge',c).slice():null
        return {x:x.slice(),lengths,link}
    }

    ending(t,lengths,pros,aim,width){
        let k=0,sum=0,n=0,last=0,first=0
        for(let i=0;i<t.length;i++){
            if(t[i]>=43){
                if(!n)first=k
                for(let j=k;j<k+lengths[i];j++){sum+=pros[5*j];n++}
                last=k+lengths[i]-2
            }
            k+=lengths[i]
        }
        if(!n)return
        const center=sum/n,delta=clamp(center+aim-pros[5*last],-.6,.88)
        for(let j=first;j<k;j++){
            const d=j-last,arc=.82*delta*Math.exp(-.5*(d/11)**2)
            pros[5*j]=center+width*Math.tanh((pros[5*j]-center+arc)/width)
            if(d>-10)pros[5*j+4]+=.15*Math.exp(-.5*(d/10)**2)
        }
    }

    inflect(t,lengths,p,phrases){
        let start=0,pos=0,last=0,index=0
        for(let i=0;i<t.length;i++){
            if(t[i]>=43)last=pos+lengths[i]-2
            if(t[i]>=5&&t[i]<=10){
                const target=phrases[index++]??.23
                if(last>start&&pos-start>6){
                    let sum=0,n=0
                    for(let j=start;j<last+2;j++){
                        const w=clamp(p[5*j+2]+.3,0,1)
                        sum+=p[5*j]*w
                        n+=w
                    }
                    const center=sum/Math.max(n,1)
                    const diff=clamp(center+target-p[5*last],-.75,1.25)
                    for(let j=start;j<pos;j++){
                        const r=j-last,tail=Math.exp(-.5*(r/9)**2)
                        p[5*j]=center+1.25*Math.tanh((p[5*j]-center+.91*diff*tail)/1.2)
                        if(r>-14)p[5*j+4]+=.08*tail
                    }
                }
                start=pos+lengths[i]
            }
            pos+=lengths[i]
            if(i===0)start=pos
        }
    }

    spectrum(z,pros){
        const {c,partial}=this.info,size=pros.length/5
        const code=this.alloc(26*size)
        for(let i=0;i<size;i++)for(let j=0;j<13;j++){
            const a=pros[5*i]*partial[j]
            code[26*i+j]=Math.cos(a)
            code[26*i+j+13]=Math.sin(a)
        }
        const a=this.linear(pros,'r.pcond',5),b=this.mlp(code,'r.f0code',26)
        for(let i=0;i<a.length;i++)a[i]+=z[i]+b[i]
        const spectrum=this.head(this.blocks(a,'r.after',[1,2,4,2,1,4,1,1]),'r.out',c)
        const x=this.alloc(85*size)
        for(let i=0;i<size;i++){
            for(let j=0;j<80;j++)x[85*i+j]=spectrum[i*80+j]+.54*pros[i*5+4]
            x.set(pros.subarray(i*5,i*5+5),i*85+80)
        }
        return x
    }

    pulse(z,x,pros,steps,temperature,seed){
        const {c,scale}=this.info,dim=scale.length,k=dim-5
        const frames=x.length/85,n=Math.ceil(frames/3)
        const h=this.linear(x,'r.origin',85)
        const cond=this.alloc(c*n),state=this.alloc(dim*n),random=gaussian(seed)
        cond.fill(0)
        for(let i=0;i<frames;i++){
            const j=Math.floor(i/3),d=Math.min(3,frames-j*3)
            for(let t=0;t<c;t++)cond[j*c+t]+=(z[i*c+t]+h[i*c+t])/d
        }
        for(let i=0;i<state.length;i++)state[i]=temperature*random()
        this.integrate(cond,state,dim,steps,'r.basis','r.motion','r.head')
        for(let i=0;i<state.length;i++)state[i]=clamp(state[i],-3.6,3.6)
        const q=this.alloc(frames*dim)
        for(let i=0;i<frames;i++){
            const t=clamp((i-1)/3,0,n-1),j=Math.floor(t),r=t-j
            for(let a=0;a<dim;a++){
                const value=state[j*dim+a]*(1-r)+state[Math.min(n-1,j+1)*dim+a]*r
                q[dim*i+a]=value
            }
        }
        const extra=this.linear(q,'r.tint',dim)
        for(let i=0;i<z.length;i++)extra[i]+=z[i]
        for(let i=0;i<q.length;i++)q[i]*=scale[i%dim]
        for(let i=0;i<frames;i++)for(let a=0;a<5;a++){
            const v=pros[i*5+a]+q[i*dim+k+a]
            pros[i*5+a]=a>0&&a<4?clamp(v,-1.15,1.05):v
        }
        average(pros,5,0,2)
        x.set(this.spectrum(extra,pros))
        const basis=Float32Array.from({length:80*k},(_,i)=>{
            const j=i%k
            return Math.cos((Math.floor(i/k)+.5)*Math.PI*j/80)/Math.sqrt(j?40:80)
        })
        for(let i=0;i<frames;i++)for(let a=0;a<80;a++){
            let delta=-.54*q[i*dim+dim-1]
            for(let j=0;j<k;j++)delta+=basis[a*k+j]*q[i*dim+j]
            x[85*i+a]+=delta
        }
    }

    detail(p,steps,temperature,seed){
        const {c,depth,scale,peaks}=this.info.detail
        const n=p.length/85,random=gaussian(seed+673)
        const y=this.alloc(p.length)
        for(let i=0;i<y.length;i++)y[i]=random()*temperature
        const raw=y.slice()
        for(let j=80;j<85;j++)average(y,85,j,j===80?4:1)
        for(let i=0;i<y.length;i++){
            const k=i%85
            if(k===80)y[i]*=2.95
            if(k>80)y[i]=.33*raw[i]+1.58*y[i]
        }
        const cond=this.linear(p,'r.detail.cond',85)
        const dt=Math.PI*.5/steps,co=Math.cos(dt),si=Math.sin(dt)
        const pos=this.pos
        const dilations=Array.from({length:depth},(_,i)=>2**(i%3))
        for(let k=0;k<steps;k++){
            const t=dt*k,phase=this.alloc(16)
            for(let i=0;i<8;i++){
                phase[i]=Math.sin(t*2*(i+1))
                phase[i+8]=Math.cos(t*2*(i+1))
            }
            const time=this.mlp(phase,'r.detail.clock',16)
            const frame=this.alloc(n*36)
            for(let i=0;i<n;i++){
                const a=i*85+80
                const f=150*Math.exp(clamp(p[a]+Math.sin(t)*y[a]*.24,-2.4,2.8)/2.4)
                for(let j=0;j<36;j++)frame[i*36+j]=Math.cos(peaks[j]/f)
            }
            const h=this.linear(y,'r.detail.state',85)
            const tone=this.linear(frame,'r.detail.tone',36)
            for(let j=0;j<h.length;j++)h[j]+=cond[j]+time[j%c]+tone[j]
            const v=this.head(this.blocks(h,'r.detail.blocks',dilations),'r.detail.head',c)
            for(let i=0;i<y.length;i++)y[i]=y[i]*co+v[i]*si
            this.pos=pos
        }
        for(let i=0;i<p.length;i++){
            const j=i%85
            p[i]+=.82*clamp(y[i],-4,4)*scale[j]
            if(j>80&&j<84)p[i]=clamp(p[i],-1.15,1.05)
        }
        average(p,85,80,1)
    }

    integrate(cond,state,dim,steps,clock,body,head,rotate=false){
        const c=cond.length*dim/state.length
        const pos=this.pos
        for(let k=0;k<steps;k++){
            const t=k/steps,phase=this.alloc(16)
            for(let j=0;j<8;j++){
                const a=t*Math.PI*(j+1)
                phase[j]=Math.sin(a)
                phase[j+8]=Math.cos(a)
            }
            const time=this.mlp(phase,clock,16)
            const h=this.linear(state,'r.state',dim)
            for(let i=0;i<h.length;i++)h[i]+=cond[i]+time[i%c]
            this.blocks(h,body,Array.from({length:this.info.depth},(_,i)=>2**(i%3)))
            const v=this.head(h,head,c)
            const a=rotate?Math.cos(Math.PI/(2*steps)):1+(2*t-1)/steps
            const b=rotate?Math.sin(Math.PI/(2*steps)):1/steps
            for(let j=0;j<state.length;j++)state[j]=a*state[j]+b*v[j]
            this.pos=pos
        }
    }

    contours(t,ctx,dur,steps,temperature,seed){
        const c=this.info.c,pos=this.pos
        const mean=this.mlp(ctx,'r.mean',c)
        const scale=this.info.contours??[.29,.54,.22,.46,.52,.4],n=scale.length
        if(steps&&this.w['r.base']){
            const random=gaussian(seed),x=this.alloc(t.length*n)
            for(let i=0;i<x.length;i++)x[i]=temperature*random()
            this.integrate(this.linear(ctx,'r.base',c),x,n,steps,'r.clock','r.coupling','r.drift',n>6)
            for(let i=0;i<t.length;i++)if(t[i]>=17){
                dur[i*2]+=clamp(x[i*n],-2.9,2.9)*scale[0]*.82/.65
                for(let j=1;j<n;j++)mean[i*(n-1)+j-1]+=clamp(x[i*n+j],-2.9,2.9)*scale[j]
            }
        }
        const a=this.linear(mean,'r.guide',n-1)
        for(let i=0;i<t.length;i++)if(t[i]>=17)
            for(let j=0;j<c;j++)ctx[i*c+j]+=a[i*c+j]
        this.pos=pos
    }

    refine(z,x,steps,temperature,seed){
        const random=gaussian(seed)
        const origin=this.linear(x,'r.origin',85),state=this.alloc(x.length)
        const noise=Float32Array.from({length:x.length},random)
        for(let i=0;i<x.length;i++){
            const k=i%85,span=(k<80?1:k===80?8:2)*85
            let sum=0,n=0
            for(let j=i-span;j<=i+span;j+=85)if(j>=0&&j<x.length){sum+=noise[j];n++}
            state[i]=temperature*(k<80 ? .75*noise[i]+.5075*sum/n:k===80?3.9*sum/n:.15*noise[i]+2*sum/n)
        }
        for(let j=0;j<origin.length;j++)origin[j]+=z[j]
        this.integrate(origin,state,85,steps,'r.basis','r.motion','r.head')
        const scale=[.6,.42,.43,.48,.32]
        for(let i=0;i<x.length;i++){
            const k=i%85
            x[i]+=state[i]*(k<80 ? .48:scale[k-80])
            if(k>80&&k<84)x[i]=clamp(x[i],-1.2,1.1)
        }
        average(x,85,80,2)
    }

    wave(features,noise,phase,link,suppress=false,noiseOnly=false){
        this.pos=this.start
        const n=features.length/85,c=this.info.vc
        if(noise.length!==n*256)throw Error('Inconsistent signal length.')
        const x=this.write(features)
        const h=this.linear(x,'v.pre',85)
        if(link){
            if(link.length!==h.length)throw Error('Mismatched waveform bridge.')
            for(let i=0;i<h.length;i++)h[i]+=link[i]
        }
        this.blocks(h,'v.temporal',[1,2,4,1])
        const expanded=this.linear(this.norm(h,'v.temporal.'+this.info.temporal),'v.expand',c)
        this.blocks(expanded,'v.fine',[])
        const hidden=this.norm(expanded,'v.fine.'+this.info.fine)
        for(let i=0;i<x.length;i++){
            const j=i%85
            x[i]=j<80?x[i]*2.3-6:j===80?x[i]/2.4+Math.log(150):j===84?x[i]*2-4:(x[i]+1)*.5
        }
        if(suppress)for(let i=0;i<x.length;i+=85){
            const room=clamp((-x[i+84]-4.15)/1.9,0,1)
            const unvoiced=room*clamp((.8-x[i+81])*1.5,0,1)
            x[i+82]-=1.7*unvoiced
            for(let j=0;j<80;j++)x[i+j]-=.98*room*unvoiced
        }
        if(noiseOnly)for(let i=82;i<x.length;i+=85)x[i]=-9
        const samples=this.alloc(noise.length)
        this.fn.synth(x.byteOffset,hidden.byteOffset,this.w['v.proj'].byteOffset,c,this.alloc(8*642).byteOffset,
            this.base.byteOffset,this.write(noise).byteOffset,
            phase,this.alloc(noise.length).byteOffset,samples.byteOffset,n,+!!this.info.cycle)
        return samples.slice()
    }

    render(t,s,options){
        const {x,link}=this.plan(t,s,options)
        const rng=gaussian((options.seed??73)^0x39a79)
        const noise=new Float32Array(x.length/85*256)
        for(let i=0;i<noise.length;i++)noise[i]=rng()
        return this.wave(x,noise,.31,link,true)
    }
}
