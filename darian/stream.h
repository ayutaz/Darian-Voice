template<class Sink>
struct Stream {
    static constexpr int mask=N-1;
    int frames;
    Random rng;
    Sink& sink;
    bool trim;
    int next=0,sent=0;
    uint32_t acc=uint32_t(.31f*0x1p32f)+0x80000000u;
    float carrier[N],noise[N],out[N]={};
    static_assert(countof(z)>=1280+spectral_size);
    float* const scratch=z+1280;

    void fill(int end){
        if(end>frames*H)end=frames*H;
        for(int i=next;i<end;i+=2){
            int k=i&mask;
            float y=rng.sample(),z=rng.sample();
            Bin pair=polar(6.28318530718f*z,sqrtf(-2*logf(y)));
            noise[k]=pair.a;
            noise[k+1]=pair.b;
        }
        excite<mask>(x,frames,acc,carrier,next,end,false);
        next=end;
    }
    void flush(int end){
        while(sent<end){
            int start=sent&mask,n=end-sent;
            if(n>N-start)n=N-start;
            if(trim&&sent<1280){
                if(n>1280-sent)n=1280-sent;
                memcpy(z+sent,out+start,n*sizeof(float));
                if(sent+n==1280){
                    int i=0;
                    while(i<1280&&fabsf(z[i])<.001f)i++;
                    if(i<1280)for(int j=0;j<1280;j+=128)sink(z+j,128);
                }
            }else sink(out+start,n);
            memset(out+start,0,n*sizeof(float));
            sent+=n;
        }
    }
};

template<class Sink>
bool stream(const char* text,Sink sink,double speed=1.,uint32_t seed=Seed){
    return phrases(text,speed,seed,[&](const Phrase& a,int f,int) __attribute__((noinline)){
        static_assert(!windowed||(stride>0&&W%16==0));
        Stream<Sink> io{f,Random(a.seed^0x39a79u),sink,a.prev};
        double floor=1e9;
        for(int offset=0;;offset+=stride){
            int size=io.frames=bound(f-offset,0,spanFrames);
            bool last=offset+size==f;
            if(f>spanFrames)floor=a.decode(f,offset,floor);
            controls(size,false);
            int first=offset?edge:0,stop=last?size:size-edge;
            filters(x,tmp,v_proj,V,h,&basis,io,size,false,2*first,2*stop);
            if(last)return true;
            io.next-=stride*H;
            io.sent-=stride*H;
        }
    });
}
