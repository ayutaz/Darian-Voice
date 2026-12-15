#include "speech.h"

static char input[4096];

extern "C" {
char* line(){return input;}
int limit(){return sizeof(input)-1;}
const char* credit(){return notice;}
#ifdef DARIAN_DEVICE
__attribute__((import_module("env"),import_name("emit"))) void emit(const float*,int);
uint32_t start(){return Seed;}
#else
static float pcm[24000*64];
uint32_t start(){setup();return Seed;}
float* audio(){return pcm;}
#endif
int speak(unsigned bytes,double speed,uint32_t seed){
    if(!bytes||bytes>=sizeof(input)||speed<.5||speed>2)return 0;
    input[bytes]=0;
#ifdef DARIAN_DEVICE
    int size=0;
    bool ok=stream(input,[&](const float* p,int n){emit(p,n);size+=n;},speed,seed);
    return ok?size:0;
#else
    return render(input,pcm,countof(pcm),speed,seed);
#endif
}
}
