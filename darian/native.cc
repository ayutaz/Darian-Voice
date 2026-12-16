#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include "speech.h"

double now(){
    timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}

long memory(){
    rusage u{};
    getrusage(RUSAGE_SELF,&u);
#ifdef __APPLE__
    return u.ru_maxrss/1024;
#else
    return u.ru_maxrss;
#endif
}

static bool header(FILE* f,int n){
    static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
    uint32_t bytes=n*2;
    unsigned char head[]="RIFF    WAVEfmt \020\0\0\0\001\0\001\0\300\135\0\0\200\273\0\0\002\0\020\0data    ";
    uint32_t chunk=bytes+36;
    memcpy(head+4,&chunk,4);
    memcpy(head+40,&bytes,4);
    return fwrite(head,1,44,f)==44;
}

static bool samples(FILE* f,const float* audio,int n){
    int16_t block[512];
    for(int i=0;i<n;){
        int len=bound(n-i,0,countof(block));
        for(int j=0;j<len;j++)block[j]=int16_t(lrintf(32767*bound(audio[i+j],-1.f,1.f)));
        if(fwrite(block,2,len,f)!=size_t(len))return false;
        i+=len;
    }
    return !fflush(f);
}

#ifdef DARIAN_JAPANESE
#include "japanese_cli.h"
#else
int usage(){
    fputs("darian [-o file.wav | --raw | --bench] [--speed 0.5..2] [--seed N] [text]\n",stderr);
    return 2;
}

int main(int argc,char** argv){
    double start=now(),speed=1.;
    uint32_t seed=Seed;
    const char *path=nullptr,*text=nullptr;
    bool bench=false,raw=false;
    for(int i=1;i<argc;i++){
        const char* arg=argv[i];
        if(!strcmp(arg,"--license")){puts(notice);return 0;}
        if(!strcmp(arg,"--bench"))bench=true;
        else if(!strcmp(arg,"--raw"))raw=true;
        else if(!strcmp(arg,"-o")&&i+1<argc)path=argv[++i];
        else if(!strcmp(arg,"--speed")&&i+1<argc){
            char* end;
            arg=argv[++i];
            if(strspn(arg,"0123456789.")!=strlen(arg))return usage();
            speed=strtod(arg,&end);
            if(*end||speed<.5||speed>2)return usage();
        }else if(!strcmp(arg,"--seed")&&i+1<argc){
            arg=argv[++i];
            if(!*arg||strlen(arg)>10||strspn(arg,"0123456789")!=strlen(arg))return usage();
            auto n=strtoull(arg,nullptr,10);
            if(n>UINT32_MAX)return usage();
            seed=uint32_t(n);
        }else if(!text&&!strcmp(arg,"--")&&i+1<argc)text=argv[++i];
        else if(!text&&*arg!='-')text=arg;
        else return usage();
    }
    if(int(bench)+int(raw)+int(path!=nullptr)>1)return usage();
    if(!bench&&!path&&isatty(STDOUT_FILENO))return usage();
#ifdef DARIAN_DEVICE
    if(!bench&&!raw&&!path)return usage();
    constexpr auto extra="\tfirst_audio_ms";
#else
    static float data[24000*120];
    setup();
    constexpr auto extra="";
#endif
    if(bench){
        printf("startup_ms\t%.3f\naudio_s\trender_ms\trealtime_x\tcpu_ms\tpeak_KiB%s\n",(now()-start)*1000,extra);
        fflush(stdout);
    }
    char line[8192];
    int lines=0;
    while(text||fgets(line,sizeof line,stdin)){
        if(!text&&!strchr(line,'\n')&&!feof(stdin))return usage();
        if(!text&&!line[strspn(line," \t\n\r")])continue;
        auto cpu=clock();
        double t=now();
#ifdef DARIAN_DEVICE
        int n=0;
        double first=-1;
        FILE* f=raw?stdout:nullptr;
        bool ok=true;
        auto emit=[&](const float* p,int len){
            if(bench){
                for(int i=0;first<0&&i<len;i++)if(fabsf(p[i])>.002f)first=1000*(now()-t);
            }else if(ok){
                if(!f){
                    f=fopen(path,"wbx");
                    ok=f&&!fseek(f,44,SEEK_SET);
                }
                if(ok)ok=samples(f,p,len);
            }
            n+=len;
        };
        if(!stream(text?text:line,emit,speed,seed))n=0;
        if(path&&f){
            ok=ok&&n&&!fseek(f,0,SEEK_SET)&&header(f,n);
            if(fclose(f))ok=false;
        }
        if(!ok){fputs("Could not write audio.\n",stderr);return 1;}
#else
        int n=render(text?text:line,data,countof(data),speed,seed);
#endif
        double wall=now()-t;
        if(!n){fputs("Enter a shorter line of English text.\n",stderr);return 1;}
        if(bench){
            double ms=1000.*(clock()-cpu)/CLOCKS_PER_SEC;
            printf("%.5f\t%.4f\t%.2f\t%.4f\t%ld",n/24000.,wall*1000,n/(24000*wall),ms,memory());
#ifdef DARIAN_DEVICE
            printf("\t%.4f",first);
#endif
            putchar('\n');
            fflush(stdout);
        }
#ifndef DARIAN_DEVICE
        else{
            FILE* f=path?fopen(path,"wbx"):stdout;
            if(!f){perror(path);return 1;}
            bool ok=(raw||header(f,n))&&samples(f,data,n);
            if(path&&fclose(f))ok=false;
            if(!ok){fputs("Could not write audio.\n",stderr);return 1;}
        }
#endif
        lines++;
        if(text||(!raw&&!bench))break;
    }
    return lines&&!ferror(stdin)?0:1;
}
#endif
