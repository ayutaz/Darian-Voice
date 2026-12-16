// Japanese prosody symbols to Darian reader inputs.
//
// A C++ port of darian_jp.frontend.prosody.encode. It reads a space-separated
// prosody symbol string (ESPnet / piper-plus scheme, as produced by
// darian_jp.frontend.g2p or written by hand):
//
//     ^ k o [ N n i ch i w a _ ky o ] o w a # i [ i t e N k i d e s U n e $
//
// and builds the token IDs, the stress (pitch) IDs and the 36 reader features
// exactly as the Python frontend does, for every feature set. Text to
// phonemes (Open JTalk and its dictionary) is not part of this file: it stays
// in Python, so the engine takes phoneme input only.
//
// The header has no dependencies beyond the C library, uses no heap, and keeps
// all state in one Utterance object (about 90 KB at the default capacity), so
// it builds for desktop, WebAssembly and microcontrollers alike.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef DARIAN_JP_TOKENS
#define DARIAN_JP_TOKENS 640
#endif

namespace japanese {

constexpr int NFEAT=36;
constexpr int Tokens=DARIAN_JP_TOKENS;  // including the start and end tokens
constexpr int Items=4*Tokens;           // input symbols, pitch marks included
constexpr int START=1,END=2,BOUNDARY=3,PAUSE=5,PERIOD=6,QUESTION=7,EXCLAMATION=8,FIRST_PHONE=17;
constexpr int RISE=100,FALL=101;        // item codes of "[" and "]" (not tokens)

// Feature sets, in the order of darian_jp.frontend.prosody.FEATURE_SETS.
enum Fset{PHONE=0,ACCENT=1,MORA=2,FULL=3};
// Feature column ranges of each set (GROUPS in prosody.py).
constexpr int group_begin[]={0,10,16,22},group_end[]={10,16,22,36};

enum Status{OK=0,UNKNOWN=-1,TOO_LONG=-2,BAD_FSET=-3};

inline const char* message(int status){
    switch(status){
        case UNKNOWN:return "Unknown Japanese prosody symbol";
        case TOO_LONG:return "Too many Japanese prosody symbols";
        case BAD_FSET:return "Unknown feature set";
        default:return "";
    }
}

inline int feature_set(const char* name){
    static const char* const names[]={"phone","accent","mora","full"};
    for(int i=0;i<4;i++)if(!strcmp(name,names[i]))return i;
    return BAD_FSET;
}

struct Symbol{const char* name;uint8_t a,b;};

// darian_jp.frontend.phonemes: CONSONANTS, VOWELS and SPLIT.
static const Symbol symbols[]={
    {"p",17,0},{"b",18,0},{"t",19,0},{"d",20,0},{"k",21,0},{"g",22,0},{"f",23,0},{"v",24,0},
    {"ts",25,0},{"ky",26,0},{"s",27,0},{"z",28,0},{"sh",29,0},{"gy",30,0},{"h",31,0},{"m",32,0},
    {"n",33,0},{"ny",34,0},{"hy",35,0},{"ry",36,0},{"by",37,0},{"py",38,0},{"ch",39,0},{"j",40,0},
    {"r",41,0},{"my",42,0},
    {"a",43,0},{"i",44,0},{"u",45,0},{"e",46,0},{"o",47,0},{"A",48,0},{"I",49,0},{"U",50,0},
    {"E",51,0},{"O",52,0},{"N",53,0},{"cl",54,0},{"y",55,0},{"w",56,0},
    {"ty",19,55},{"dy",20,55},{"fy",23,55},{"vy",24,55},{"kw",21,56},{"gw",22,56},
    {"_",PAUSE,0},{"pau",PAUSE,0},{"#",BOUNDARY,0},{"$",PERIOD,0},{".",PERIOD,0},{"?",QUESTION,0},
    {"!",EXCLAMATION,0},{"[",RISE,0},{"]",FALL,0},{"^",START,0},{"sil",0,0},
};

inline bool ending(int code){return code>=PERIOD&&code<=EXCLAMATION;}
inline bool nucleus_id(int token){return token>=43&&token<=54;}  // a i u e o A I U E O N cl

// Length in bytes of the whitespace character at s (0 if none), following
// Python's str.split(): ASCII spaces and controls, NEL, NBSP and the Unicode
// space separators.
inline int space(const unsigned char* s){
    unsigned c=s[0];
    if(c==' '||(c>='\t'&&c<='\r')||(c>=0x1c&&c<=0x1f))return 1;
    if(c==0xc2&&(s[1]==0x85||s[1]==0xa0))return 2;
    if(c==0xe1&&s[1]==0x9a&&s[2]==0x80)return 3;  // U+1680
    if(c==0xe2&&s[1]==0x80&&((s[2]>=0x80&&s[2]<=0x8a)||s[2]==0xa8||s[2]==0xa9||s[2]==0xaf))return 3;
    if(c==0xe2&&s[1]==0x81&&s[2]==0x9f)return 3;  // U+205F
    if(c==0xe3&&s[1]==0x80&&s[2]==0x80)return 3;  // U+3000
    return 0;
}

struct Phrase{
    int morae,nucleus,rise,mark,marks,high,sentence,group;
};

struct Utterance{
    int n=0,phrases=0,marks=0,morae=0,last=0;  // zero initialized: static instances stay in .bss
    int16_t token[Tokens],mora[Tokens],phrase[Tokens];
    bool nucleus[Tokens];
    Phrase ph[Items];
    uint8_t kind[Items];
    int16_t at[Items];
    uint8_t high[Tokens];
    char unknown[32];  // the offending symbol after an UNKNOWN status
    int16_t items[Items+1],pending[Tokens];

    // Parse a symbol string. Returns the token count, or a negative Status.
    int parse(const char* text){
        int count=0;
        n=phrases=marks=morae=0;
        last=PERIOD;
        unknown[0]=0;
        auto s=(const unsigned char*)text;
        while(*s){
            if(int k=space(s)){s+=k;continue;}
            auto word=s;
            while(*s&&!space(s))s++;
            size_t len=s-word;
            const Symbol* hit=nullptr;
            for(auto& x:symbols)if(strlen(x.name)==len&&!memcmp(x.name,word,len)){hit=&x;break;}
            if(!hit){
                size_t keep=len<sizeof unknown-1?len:sizeof unknown-1;
                memcpy(unknown,word,keep);
                unknown[keep]=0;
                return UNKNOWN;
            }
            if(!hit->a)continue;  // "sil" is dropped
            if(count+2>Items)return TOO_LONG;
            items[count++]=hit->a;
            if(hit->b)items[count++]=hit->b;
        }
        int first=count&&items[0]==START?1:0;
        if(count==first||!ending(items[count-1]))items[count++]=PERIOD;

        int current=-1,group=0,sentence=0,waiting=0;
        auto add=[&](int t,int q,int m,bool nuc){
            token[n]=t;phrase[n]=q;mora[n]=m;nucleus[n]=nuc;
            return ++n<Tokens;  // keep room for the end token
        };
        auto open=[&]()->Phrase&{
            if(current<0){
                current=phrases++;
                ph[current]=Phrase{0,0,0,marks,0,0,sentence,group};
            }
            return ph[current];
        };
        add(START,-1,-1,false);
        for(int k=first;k<count;k++){
            int item=items[k];
            bool final=k==count-1;
            if(item==RISE||item==FALL){
                if(marks==Items)return TOO_LONG;
                Phrase& p=open();
                kind[marks]=item;
                at[marks++]=p.morae;
                p.marks++;
                continue;
            }
            if(item==START){  // "^" after the first symbol
                strcpy(unknown,"^");
                return UNKNOWN;
            }
            if(item==BOUNDARY||item==PAUSE||ending(item)){
                current=-1;
                if(item==PAUSE)group++;
                if(ending(item))last=item;
                if(!add(item,-1,-1,false))return TOO_LONG;
                if(ending(item)&&!final){sentence++;group++;}
                continue;
            }
            Phrase& p=open();
            int idx=n;
            if(nucleus_id(item)){
                if(!add(item,current,p.morae,true))return TOO_LONG;
                for(int j=0;j<waiting;j++)mora[pending[j]]=p.morae;
                waiting=0;
                p.morae++;
            }else{
                if(!add(item,current,-1,false))return TOO_LONG;
                pending[waiting++]=idx;
            }
        }
        // A consonant without a following nucleus joins the last mora of its phrase.
        for(int j=0;j<waiting;j++){
            int m=ph[phrase[pending[j]]].morae-1;
            mora[pending[j]]=m>0?m:0;
        }
        token[n]=END;phrase[n]=-1;mora[n]=-1;nucleus[n]=false;
        n++;
        for(int q=0;q<phrases;q++)pitch(ph[q]);
        return n;
    }

    // Resolve the high/low pitch of each mora from the rise and fall marks
    // (prosody._pitch). Marks are stored in mora order, so no sort is needed.
    void pitch(Phrase& p){
        p.nucleus=p.rise=0;
        bool fall=false,rise=false;
        for(int j=p.mark;j<p.mark+p.marks;j++){
            if(kind[j]==FALL&&at[j]>0&&!fall){p.nucleus=at[j];fall=true;}
            if(kind[j]==RISE&&!rise){p.rise=at[j];rise=true;}
        }
        int level=p.marks&&kind[p.mark]==FALL?1:0;
        p.high=morae;
        for(int m=0,e=p.mark;m<p.morae;m++){
            while(e<p.mark+p.marks&&at[e]<=m){level=kind[e]==RISE?1:0;e++;}
            high[morae++]=level;
        }
    }

    int level(const Phrase& p,int m)const{return m>=0&&m<p.morae?high[p.high+m]:0;}

    // Python compares accent phrases with == (dict equality) in group.index(p).
    bool same(const Phrase& a,const Phrase& b)const{
        if(a.morae!=b.morae||a.marks!=b.marks||a.sentence!=b.sentence||a.group!=b.group)return false;
        for(int j=0;j<a.marks;j++)
            if(kind[a.mark+j]!=kind[b.mark+j]||at[a.mark+j]!=at[b.mark+j])return false;
        return true;
    }

    // Fill tokens[n], stress[n] and features[n*36] for feature set fset.
    int encode(int fset,int* tokens,int* stress,float* f)const{
        if(fset<PHONE||fset>FULL)return BAD_FSET;
        memset(f,0,sizeof(float)*n*NFEAT);
        bool question=last==QUESTION,exclaim=last==EXCLAMATION;
        int count=phrases;
        for(int i=0;i<n;i++){
            int t=token[i];
            float* v=f+i*NFEAT;
            tokens[i]=t;
            stress[i]=0;
            v[0]=t>=FIRST_PHONE;
            v[1]=nucleus[i];
            v[2]=t>=43&&t<=47;
            v[3]=t>=48&&t<=52;
            v[4]=t==53;
            v[5]=t==54;
            v[6]=t==PAUSE;
            v[7]=t==BOUNDARY;
            v[8]=t>=PERIOD&&t<=EXCLAMATION;
            v[9]=t==START||t==END;
            int q=phrase[i];
            if(q<0)continue;
            const Phrase& p=ph[q];
            int m=mora[i],total=p.morae>1?p.morae:1;
            int h=level(p,m);
            stress[i]=h?1:2;
            v[10]=h;
            v[11]=p.nucleus==m+1;
            v[12]=p.rise==m&&m>0;
            v[13]=p.nucleus==0;
            v[14]=level(p,m+1);
            v[15]=m>0?level(p,m-1):0;
            v[16]=float((m+0.5)/total);
            v[17]=float((total-m-0.5)/total);
            v[18]=float(log1p(double(total))/3);
            v[19]=float(exp(-0.45*m));
            v[20]=float(exp(-0.45*(total-1-m)));
            v[21]=!nucleus[i];
            int place=-1,size=0,sum=0,first=-1,final=-1;
            for(int r=0;r<phrases;r++){
                const Phrase& o=ph[r];
                if(o.sentence==p.sentence){
                    if(first<0)first=r;
                    final=r;
                }
                if(o.group!=p.group)continue;
                if(place<0&&same(o,p))place=size;
                size++;
                sum+=o.morae;
            }
            v[22]=float((q+0.5)/count);
            v[23]=float((count-q-0.5)/count);
            v[24]=p.nucleus?float(tanh((m+1-p.nucleus)/3.)):0.f;
            v[25]=float(double(p.nucleus)/total);
            v[26]=question;
            v[27]=exclaim;
            v[28]=float((place+0.5)/size);
            v[29]=float(log1p(double(sum))/4);
            v[33]=first==q;
            v[34]=final==q;
        }
        // Distances to the nearest edge (pause, start, end, sentence end) and
        // to the next sentence end. Start and end are always edges.
        auto edge=[&](int t){return t==PAUSE||t==START||t==END||(t>=PERIOD&&t<=EXCLAMATION);};
        auto stop=[&](int t){return t==END||(t>=PERIOD&&t<=EXCLAMATION);};
        for(int j=0,left=0;j<n;j++){
            if(edge(token[j]))left=j;
            int right=j,next=j;
            while(!edge(token[right]))right++;
            while(!stop(token[next]))next++;
            float* v=f+j*NFEAT;
            v[30]=float(exp(-(j-left)*0.08));
            v[31]=float(exp(-(right-j)*0.08));
            v[32]=float(exp(-(next-j)*0.45));
            v[35]=float((j+0.5)/n);
        }
        for(int g=fset+1;g<4;g++)
            for(int i=0;i<n;i++)
                for(int k=group_begin[g];k<group_end[g];k++)f[i*NFEAT+k]=0;
        if(fset<ACCENT)for(int i=0;i<n;i++)stress[i]=0;
        return n;
    }
};

}  // namespace japanese
