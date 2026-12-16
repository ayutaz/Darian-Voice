// C interface for phoneme input builds; see darian_c.h.
#include "speech.h"
#include "darian_c.h"

#ifndef DARIAN_JAPANESE
#error "darian_c.cc needs a phoneme input voice.h (python -m darian_jp.native)"
#endif

static_assert(DARIAN_ERROR_SYMBOL==japanese::UNKNOWN&&DARIAN_ERROR_LENGTH==japanese::TOO_LONG);
static_assert(DARIAN_ERROR_FSET==japanese::BAD_FSET&&DARIAN_ERROR_FRAMES==FRAMES_EXCEEDED);
static_assert(DARIAN_ERROR_CONTROL==BAD_CONTROL);

struct darian_engine {int users;};
static darian_engine engine{0};
static bool ready=false;

extern "C" {

void darian_default_options(darian_options* o){
    if(o)*o=darian_options{1.,1.,Seed,-1};
}

darian_engine* darian_create(void){
    if(!ready){
        setup();
        ready=true;
    }
    engine.users++;
    return &engine;
}

int darian_synthesize_phonemes(darian_engine* e,const char* symbols,const darian_options* options,darian_audio* audio){
    if(!audio)return DARIAN_ERROR_ARGUMENT;
    audio->samples=nullptr;
    audio->count=0;
    if(e!=&engine||!engine.users||!symbols)return DARIAN_ERROR_ARGUMENT;
    darian_options o;
    darian_default_options(&o);
    if(options)o=*options;
    if(o.fset<0)o.fset=jp_fset;
    Phrase a;
    int f=plan_phonemes(a,symbols,o.speed,o.pause,o.seed,o.fset);
    if(f<0)return f;
    auto out=(float*)malloc(sizeof(float)*f*256);
    if(!out)return DARIAN_ERROR_MEMORY;
    int n=voice_phonemes(a,f,out,f*256);
    if(n<0){
        free(out);
        return n;
    }
    audio->samples=out;
    audio->count=n;
    return DARIAN_OK;
}

void darian_free_audio(darian_audio* audio){
    if(!audio)return;
    free(audio->samples);
    audio->samples=nullptr;
    audio->count=0;
}

void darian_destroy(darian_engine* e){
    if(e==&engine&&engine.users>0)engine.users--;
}

const char* darian_error_message(int status){
    switch(status){
        case DARIAN_OK:return "OK";
        case DARIAN_ERROR_MEMORY:return "Out of memory";
        case DARIAN_ERROR_ARGUMENT:return "Invalid argument";
        default:return failure(status);
    }
}

}
