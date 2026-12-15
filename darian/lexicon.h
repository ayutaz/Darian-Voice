struct Lexicon {
    unsigned offset;
    int get(int slot){
        int q=roots[slot];
        while(q>=256){
            unsigned k=offset++;
            q=branch[q-256][(uint8_t(dict[k>>3])>>(k&7))&1];
        }
        return q;
    }
    void next(char* out,int slot){
        int i=get(slot),n=get(slot+1);
        for(int j=0;j<n;j++)out[i++]=char(get(slot+2));
        out[i]=0;
    }
};

const char* lex(const char* word){
    unsigned lo=0,hi=countof(links);
    char key[129];
    static char phones[256];
    while(lo+1<hi){
        unsigned i=(lo+hi)/2;
        Lexicon{links[i]}.next(key,0);
        if(strcmp(word,key)<0)hi=i;
        else lo=i;
    }
    Lexicon b{links[lo]};
    for(unsigned i=0;i<span&&i+lo*span<entries;i++){
        b.next(key,0);
        int match=strcmp(word,key);
        if(match<0)return nullptr;
        b.next(phones,3);
        if(!match)return phones;
    }
    return nullptr;
}
