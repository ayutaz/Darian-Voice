// Command line of Japanese builds. native.cc includes this file in place of
// the English main() when voice.h defines DARIAN_JAPANESE.
//
// Input is a Japanese prosody symbol string (see japanese.h), not text.

int usage(){
    fputs("darian-ja [-o file.wav | --raw | --bench | --dump | --dump-frames] [--speed 0.5..2] [--pause 0..4]\n"
          "          [--seed N] [--fset phone|accent|mora|full] [--phonemes SYMBOLS | SYMBOLS]\n"
          "Without SYMBOLS, each line of standard input is one utterance.\n",stderr);
    return 2;
}

static bool decimal(const char* arg,double lo,double hi,double& out){
    if(!*arg||strspn(arg,"0123456789.")!=strlen(arg))return false;
    char* end;
    out=strtod(arg,&end);
    return !*end&&out>=lo&&out<=hi;
}

// One JSON object per utterance: the reader inputs, the durations and, with
// frames, the reader output (f x 85 normalized features, before the vocoder).
static void dump(const Phrase& a,int f,bool frames){
    printf("{\"tokens\":[");
    for(int i=0;i<a.n;i++)printf("%s%d",i?",":"",a.t[i]);
    printf("],\"stress\":[");
    for(int i=0;i<a.n;i++)printf("%s%d",i?",":"",a.s[i]);
    printf("],\"features\":[");
    for(int i=0;i<a.n;i++){
        printf("%s[",i?",":"");
        for(int j=0;j<japanese::NFEAT;j++)printf("%s%.9g",j?",":"",a.feat[i*japanese::NFEAT+j]);
        putchar(']');
    }
    printf("],\"durations\":[");
    for(int i=0;i<a.n;i++)printf("%s%d",i?",":"",a.l[i]);
    printf("],\"frames\":%d",f);
    if(frames){
        printf(",\"reader\":[");
        for(int i=0;i<f;i++){
            printf("%s[",i?",":"");
            for(int j=0;j<85;j++)printf("%s%.9g",j?",":"",x[i*85+j]);
            putchar(']');
        }
        putchar(']');
    }
    puts("}");
}

int main(int argc,char** argv){
    double start=now(),speed=1.,pause=1.;
    uint32_t seed=Seed;
    int fset=jp_fset;
    const char *path=nullptr,*text=nullptr;
    bool bench=false,raw=false,json=false,frames=false;
    for(int i=1;i<argc;i++){
        const char* arg=argv[i];
        if(!strcmp(arg,"--license")){puts(notice);return 0;}
        if(!strcmp(arg,"--bench"))bench=true;
        else if(!strcmp(arg,"--raw"))raw=true;
        else if(!strcmp(arg,"--dump"))json=true;
        else if(!strcmp(arg,"--dump-frames"))json=frames=true;
        else if(!strcmp(arg,"-o")&&i+1<argc)path=argv[++i];
        else if(!strcmp(arg,"--speed")&&i+1<argc){
            if(!decimal(argv[++i],.5,2,speed))return usage();
        }else if(!strcmp(arg,"--pause")&&i+1<argc){
            if(!decimal(argv[++i],0,4,pause))return usage();
        }else if(!strcmp(arg,"--seed")&&i+1<argc){
            arg=argv[++i];
            if(!*arg||strlen(arg)>10||strspn(arg,"0123456789")!=strlen(arg))return usage();
            auto n=strtoull(arg,nullptr,10);
            if(n>UINT32_MAX)return usage();
            seed=uint32_t(n);
        }else if(!strcmp(arg,"--fset")&&i+1<argc){
            fset=japanese::feature_set(argv[++i]);
            if(fset<0)return usage();
        }else if(!text&&(!strcmp(arg,"--phonemes")||!strcmp(arg,"--"))&&i+1<argc)text=argv[++i];
        else if(!text&&*arg!='-')text=arg;
        else return usage();
    }
    if(int(bench)+int(raw)+int(path!=nullptr)+int(json)>1)return usage();
    if(!bench&&!json&&!path&&isatty(STDOUT_FILENO))return usage();
    static float data[F*256];
    static char line[65536];
    setup();
    if(bench){
        printf("startup_ms\t%.3f\naudio_s\trender_ms\trealtime_x\tcpu_ms\tpeak_KiB\n",(now()-start)*1000);
        fflush(stdout);
    }
    int lines=0;
    while(text||fgets(line,sizeof line,stdin)){
        if(!text&&!strchr(line,'\n')&&!feof(stdin))return usage();
        if(!text&&!line[strspn(line," \t\n\r")])continue;
        auto cpu=clock();
        double t=now();
        Phrase a;
        int f=plan_phonemes(a,text?text:line,speed,pause,seed,fset);
        int n=f<0?f:json?0:voice_phonemes(a,f,data,countof(data));
        double wall=now()-t;
        if(n<0){
            if(n==japanese::UNKNOWN)fprintf(stderr,"%s: %s\n",failure(n),utterance.unknown);
            else fprintf(stderr,"%s.\n",failure(n));
            return 1;
        }
        if(json){
            dump(a,f,frames);
            fflush(stdout);
        }else if(bench){
            double ms=1000.*(clock()-cpu)/CLOCKS_PER_SEC;
            printf("%.5f\t%.4f\t%.2f\t%.4f\t%ld\n",n/24000.,wall*1000,n/(24000*wall),ms,memory());
            fflush(stdout);
        }else{
            FILE* out=path?fopen(path,"wbx"):stdout;
            if(!out){perror(path);return 1;}
            bool ok=(raw||header(out,n))&&samples(out,data,n);
            if(path&&fclose(out))ok=false;
            if(!ok){fputs("Could not write audio.\n",stderr);return 1;}
        }
        lines++;
        if(text||(!raw&&!bench&&!json))break;
    }
    return lines&&!ferror(stdin)?0:1;
}
