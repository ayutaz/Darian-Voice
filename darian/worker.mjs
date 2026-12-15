let engine,english,models,lexicon
function decode(s){
    if(Uint8Array.fromBase64)return Uint8Array.fromBase64(s)
    const b=atob(s),a=new Uint8Array(b.length)
    for(let i=0;i<a.length;i++)a[i]=b.charCodeAt(i)
    return a
}

function render({text,style,speed,seed,index}){
    const meta=models[index]
    if(engine.info!==meta){
        engine.pos=lexicon.end
        engine.w={...lexicon.w}
        engine.weights(meta.body,meta.bits,meta.layout)
        engine.info=meta
    }
    const queue=words(text),parts=[]
    function chunk(n){
        const part=queue.slice(0,n)
        if(n<queue.length&&!punctuation.includes(part.at(-1)))part.push(",")
        return english.tokens(part)
    }
    let elapsed=0,finished=false
    while(queue.length){
        if(meta.sampling.sentences&&punctuation.includes(queue[0])){queue.shift();continue}
        let cut=queue.length
        if(meta.sampling.sentences){
            const i=queue.findIndex((t,j)=>j>0&&".?!".includes(t))
            if(i>0)cut=i+1
        }
        if(cut>27){
            cut=24
            for(let i=26;i>=9;i--)if(punctuation.includes(queue[i])){cut=i+1;break}
        }
        let pair=chunk(cut)
        while(cut>1&&pair[0].length>174){
            cut=Math.ceil(cut/2)
            pair=chunk(cut)
        }
        const segment=queue.splice(0,cut)
        if(segment.every(t=>punctuation.includes(t)))continue
        const settings={profile:meta.profiles[style],style:meta.styles.indexOf(style),speed,
            seed:seed+17*parts.length,...meta.sampling}
        const question=/^(where|when|how|why|what|who|which)$/i
        if(style==="auto"){
            const mark=pair[0].at(-2),wh=question.test(segment[0]),prev=parts.length>0
            const short=segment.length<=5,lead=short&&queue.length
            const read=mark===8?"excited":mark===7&&!wh?"curious":lead?"amused":prev?"relieved":"neutral"
            const {neutral,excited}=meta.profiles
            const mix=mark===8?(queue.length?.64:.36):mark===7?(wh?.04:.145):lead?.36:prev?.11:0
            const [p,s,e,r,t]=neutral.map((v,i)=>v+mix*(excited[i]-v))
            settings.profile=[p+(prev?-.055:.03),s+(short?.39:.3),e+.06,r+(short?-.19:.09),t-.08]
            settings.style=meta.styles.indexOf(read)
            settings.ending={6:!prev&&queue.length?-.22:prev?-.33:-.42,7:wh?-.38:.55,8:-.1}[mark]
            settings.breath=.011
        }else if(settings.phrases){
            let first=segment[0]
            settings.phrases=[]
            for(let i=0;i<segment.length;i++){
                const mark=segment[i]
                if(!punctuation.includes(mark)||mark===segment[i-1])continue
                settings.phrases.push({".":-.54,"?":question.test(first)?-.51:.7,"!":-.25}[mark]??.23)
                first=segment[i+1]
            }
        }else if(settings.cadence){
            const wh=question.test(segment[0])
            const mark=pair[0].at(-2)
            settings.ending={6:-.42,7:wh?-.46:.69,8:-.2}[mark]
            if(settings.expression){
                const [pitch,span,energy,rate,tone]=settings.profile
                const lift=mark===8?.19:mark===7&&!wh?.2:0,short=segment.length<=6
                settings.profile=[pitch+lift+(parts.length?-.11:.03),span+(short?.39:.3),
                    energy+.06,rate+(short?-.22:.09),tone-.08]
            }
        }
        let wave=engine.render(...pair,settings)
        if(settings.expression){
            if(parts.length&&wave.subarray(0,1280).every(v=>Math.abs(v)<.001))wave=wave.subarray(1280)
            if(!settings.cadence&&queue.length&&wave.subarray(-2304).every(v=>Math.abs(v)<.001))wave=wave.subarray(0,-2304)
        }
        const amount=settings.breath??.018,air=engine.w['r.breath']
        if(amount&&air&&finished&&elapsed>=42960&&wave.length>=22080&&
            inhale(engine,air,parts.at(-1),wave,settings.seed,amount))elapsed=-33000
        elapsed+=wave.length
        finished=".?!".includes(segment.at(-1))
        parts.push(wave)
    }
    const size=parts.reduce((n,x)=>n+x.length,0)
    const out=new Float32Array(size)
    let pos=0,peak=0
    for(const part of parts){
        out.set(part,pos)
        pos+=part.length
        for(const v of part)peak=Math.max(peak,Math.abs(v))
    }
    if(!(peak>.0001)||!Number.isFinite(peak))throw Error("Try a different sentence.")
    for(let i=0;i<size;i++)out[i]*=.85/Math.max(.1,peak)
    return out
}

self.onmessage=async event=>{
    const {init,id}=event.data
    try{
        if(init){
            models=init.models
            engine=new Engine(await inflate(decode(init.wasm)),{peaks:models[0].peaks})
            english=await English.open(engine,decode(init.table),init.language)
            lexicon={w:engine.w,end:engine.start}
            await Promise.all(models.map(async m=>{m.body=await inflate(decode(m.body))}))
            for(const {body,base} of models){
                if(base==null)continue
                const source=models[base].body
                if(source.length!==body.length)throw Error("Incompatible voice weights")
                for(let i=0;i<body.length;i++)body[i]^=source[i]
            }
            self.postMessage({ready:true,notice:english.notice})
        }else{
            const start=performance.now(),x=render(event.data)
            self.postMessage({id,x,ms:performance.now()-start,auto:event.data.auto,key:event.data.key},[x.buffer])
        }
    }catch(error){self.postMessage({id,error:error.message})}
}
