groupshared uint patchBest;
uint grayAt(uint start, int index) {
    return (src[start + (index >> 2)] >> ((index & 3)*8)) & 255;
}
// One group per point, packed grayscale planes followed by int4 queries.
void parallax(uint id, uint lane) {
    int width = int(sobel==4u?(src[0]&65535u):src[0]), height = int(src[1]);
    uint plane = (width*height+3)/4;
    uint start = 2;
    uint base = 2+2*plane+4*id;
    if(sobel==3u){
        start=4+(id/src[3])*plane;
        base=4+src[2]*plane+4*id;
    }
    uint current=start+plane;
    if(sobel==4u){
        uint stride=2+plane+4*level;
        uint slot=((src[0]>>16)==(src[stride]>>16))?stride:0u;
        width=int(src[0]&65535u);
        start=2+stride-slot;
        current=2+slot;
        base=current+plane+4*id;
    }
    int x = int(src[base]), y = int(src[base+1]);
    int u = int(src[base+2]), v = int(src[base+3]);
    bool valid = x>=3 && y>=3 && x<width-3 && y<height-3 &&
                 u>=7 && v>=7 && u<width-7 && v<height-7;
    if(lane==0) patchBest=0xffffffff;
    GroupMemoryBarrierWithGroupSync();
    if(valid && lane<81) {
        int dx=int(lane%9)-4, dy=int(lane/9)-4;
        uint cost=12*(abs(dx)+abs(dy));
        for(int j=-3;j<=3;j++)for(int i=-3;i<=3;i++)if(i!=0||j!=0){
            int a=int(grayAt(start,(v+dy+j)*width+u+dx+i));
            int b=int(grayAt(current,(y+j)*width+x+i));
            cost+=min(40,abs(a-b));
        }
        InterlockedMin(patchBest,cost*128+lane);
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0){
        int k=valid?int(patchBest%128):40;
        dst[id*2]=uint(u+k%9-4);
        dst[id*2+1]=uint(v+k/9-4);
    }
}
