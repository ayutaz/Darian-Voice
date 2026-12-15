const punctuation=",.?!;:"
const small="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" ")
const tens="zero ten twenty thirty forty fifty sixty seventy eighty ninety".split(" ")

function number(n){
    if(n<20)return small[n]
    if(n<100)return tens[Math.floor(n/10)]+(n%10?" "+small[n%10]:"")
    for(const [base,label] of [[1e12,"trillion"],[1e9,"billion"],[1e6,"million"],[1000,"thousand"],[100,"hundred"]]){
        if(n>=base)return number(Math.floor(n/base))+" "+label+(n%base?" "+number(n%base):"")
    }
}

function numeric(match){
    const raw=match.replaceAll(",","").toLowerCase()
    const cardinal=s=>+s>=1e15?Array.from(s.replace(/^0+/,""),d=>small[d]).join(" "):number(+s)
    if(raw.startsWith("$")){
        const [whole,cents=""]=raw.slice(1).split(".")
        const n=+whole,m=+(cents+"00").slice(0,2)
        const a=cardinal(whole)+(n===1?" dollar":" dollars"),b=number(m)+(m===1?" cent":" cents")
        return !m?a:!n?b:a+" and "+b
    }
    if(raw.includes(":")){
        const [h,m]=raw.split(":")
        return number(+h)+(m==="00"?" o'clock":(m[0]==="0"?" oh ":" ")+number(+m))
    }
    if(raw.includes(".")){
        const [a,b]=raw.split(".")
        return cardinal(a)+" point "+Array.from(b,d=>small[d]).join(" ")
    }
    if(/[a-z]$/.test(raw)){
        const ord={one:"first",two:"second",three:"third",five:"fifth",eight:"eighth",nine:"ninth",twelve:"twelfth"}
        return cardinal(raw.slice(0,-2)).replace(/[a-z]+$/,w=>ord[w]??(w.endsWith("y")?w.slice(0,-1)+"ieth":w+"th"))
    }
    if(raw.startsWith("0")&&raw.length>1)return Array.from(raw,d=>small[d]).join(" ")
    const n=+raw
    if(n>=1100&&n<2000||n>=2010&&n<2100){
        const r=n%100
        return number(Math.floor(n/100))+(r?(r<10?" oh ":" ")+number(r):" hundred")
    }
    return cardinal(raw)
}

export function words(text){
    const replacements={"’":"'","‘":"'","—":",","–":",","…":".","&":" and ","%":" percent ","+":" plus "}
    const titles={mr:"mister",mrs:"missus",dr:"doctor",st:"saint",ms:"miz",jr:"junior",sr:"senior",prof:"professor"}
    const clean=text.replace(/[’‘—–…&%+]/g,c=>replacements[c])
        .replace(/(?<![\w.])\.(?=\d)/g,"0.").replace(/(?<!\w)[−-](?=\$?\d)/g," minus ")
        .normalize("NFKD").replace(/[^\x00-\x7F]/g,"")
        .replace(/\b(mrs?|dr|ms|jr|sr|prof|st)\./gi,(_,s)=>titles[s.toLowerCase()]+" ")
        .replace(/\b(?:[a-z]\.){2,}/gi,v=>v.slice(0,-1).split(".").map(c=>c.toLowerCase()==="a"?"ay":c).join(" ")+" ")
        .replace(/(\d)\s*([ap])m\b/gi,(_,n,c)=>n+(c.toLowerCase()==="a"?" ay m":" p m"))
        .replace(/\d{1,2}:[0-5]\d|\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?\d+(?:\.\d+|(?:st|nd|rd|th)\b)?/gi,s=>" "+numeric(s)+" ")
    const t=clean.match(/[a-z]+(?:'[a-z]+)*|[,.;:?!]/gi)??[]
    if(!t.some(w=>/[a-z]/i.test(w)))throw Error("Enter some words to read.")
    if(!punctuation.includes(t.at(-1)))t.push(".")
    return t
}

export async function inflate(data){
    const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream("deflate"))
    return new Uint8Array(await new Response(stream).arrayBuffer())
}

function dictionary(raw){
    const buf=new DataView(raw.buffer,raw.byteOffset)
    const n=buf.getUint32(0,true),lex=new Map()
    let i=12+n*2,j=i+buf.getUint32(4,true),k=j+2*n
    let word="",last=[]
    for(let r=0;r<2*n;r+=2){
        const a=raw[12+r],m=raw[13+r],b=raw[j+r],h=raw[j+r+1]
        word=word.slice(0,a)+String.fromCharCode(...raw.subarray(i,i+m))
        last=last.slice(0,b).concat(...raw.subarray(k,k+h))
        lex.set(word,last)
        i+=m
        k+=h
    }
    return {lex,notice:new TextDecoder().decode(raw.subarray(k))}
}

export class English {
    static async open(engine,data,cfg){
        const en=new English()
        en.model=engine
        en.cfg=cfg
        engine.weights(data.subarray(11,11+cfg.bytes),cfg.bits,cfg.layout)
        Object.assign(en,dictionary(await inflate(data.subarray(11+cfg.bytes))))
        en.cache=new Map()
        return en
    }

    lookup(w){
        if(this.lex.has(w))return this.lex.get(w)
        if(this.cache.has(w))return this.cache.get(w)
        if(w.length>128)throw Error("Please split the long word.")
        const {alphabet,labels,c}=this.cfg
        const e=this.model,t="^"+w+"$"
        e.pos=e.start
        const h=e.alloc(t.length*c)
        for(let i=0;i<t.length;i++){
            const k=alphabet.indexOf(t[i])
            if(k<0)throw Error("Unsupported letter.")
            h.set(e.w["g.emb"].subarray(k*c,(k+1)*c),i*c)
        }
        e.blocks(h,"g.body",[1,1,2])
        const pred=e.head(h,"g.proj",c)
        const out=[]
        let last=0
        for(let i=0;i<pred.length;i+=labels.length){
            let a=0
            for(let j=1;j<labels.length;j++)if(pred[i+j]>pred[i+a])a=j
            if(a&&a!==last)out.push(labels[a])
            last=a
        }
        if(this.cache.size>4096)this.cache.clear()
        this.cache.set(w,out.length?out:this.letters(w))
        return this.cache.get(w)
    }

    letters(w){return [...w].flatMap(c=>c==="a"?[139]:this.lex.get(c)??[])}

    say(raw,prev,next){
        const w=raw.toLowerCase()
        if(raw===raw.toUpperCase()&&w.length>1&&w.length<=5&&(!/[aeiouy]/.test(w)||this.cfg.initials.includes(w)))
            return this.letters(w)
        if(w==="read"&&!["had","has","have","already","just"].includes(prev))return [36,129,20]
        const {verbs,nouns,helpers,objects}=this.cfg
        const start=!prev||punctuation.includes(prev)
        if(Object.hasOwn(verbs,w)&&(helpers.includes(prev)||(start&&objects.includes(next))))return verbs[w]
        if(Object.hasOwn(nouns,w))return nouns[w]
        const v=this.lookup(w)
        if(this.cfg.weak.includes(w)&&(next||["a","the","i"].includes(w))){
            if((w==="to"||w==="the")&&next&&this.lookup(next)[0]%80>=43)return w==="the"?[26,47]:[19,56]
            return Object.hasOwn(this.cfg.reduce,w)?this.cfg.reduce[w]:v.map(q=>q%80)
        }
        return v
    }

    tokens(parts){
        const t=[1],s=[0]
        for(let i=0;i<parts.length;i++){
            const w=parts[i],p=punctuation.indexOf(w)
            if(p>=0){
                if(t.at(-1)!==p+5){t.push(p+5);s.push(0)}
                continue
            }
            const prev=(parts[i-1]??"").toLowerCase(),next=(parts[i+1]??"").toLowerCase()
            const join=w.toLowerCase()==="the"&&["in","of","to","on","at","for","with","from","and"].includes(prev)
            if(t.at(-1)>=17&&!join){t.push(3);s.push(0)}
            for(const q of this.say(w,prev,punctuation.includes(next)?"":next)){t.push(q%80);s.push(Math.floor(q/80))}
        }
        return [t.concat(2),s.concat(0)]
    }
}
