// Build with the same headers and libraries as nvbridge.cu, without -shared.
#include "../native/nvbridge.cu"
#include <cstdio>
int main(int argc,char** argv){
    if(argc!=2)return 1;
    Bridge b;b.dx12=b.direct=true;b.init(argv[1]);
    cudaEvent_t a,z;
    check(cudaEventCreate(&a));check(cudaEventCreate(&z));
    std::puts("frame,generic_us,pq_us");
    for(int i=0;i<24 && b.next();++i){
        auto m=b.meta;
        require(m.bits==10 && m.matrix==9 && !m.full && m.transfer==16,"Expected limited BT.2020 PQ");
        int w=m.width,h=m.height;
        unsigned short* out;
        size_t bytes=size_t(w)*h*3;
        check(cudaMalloc(&out,2*bytes));
        float us[2];
        for(int j=0;j<2;++j){
            int k=(i+j)%2;
            auto run=[&]{
                if(k)pack420<true><<<dim3((w+63)/64,(h+15)/16),dim3(32,8)>>>(0,out+bytes/2,w,w,h,16,m,b.color,nullptr,0);
                else pack420<false><<<dim3((w+31)/32,(h+31)/32),dim3(16,16)>>>(0,out,w,w,h,16,m,b.color,nullptr,0);
            };
            run();check(cudaEventRecord(a));
            for(int r=0;r<20;++r)run();
            check(cudaEventRecord(z));check(cudaEventSynchronize(z));
            check(cudaEventElapsedTime(&us[k],a,z));us[k]*=50;
        }
        std::vector<unsigned char> data(2*bytes);
        check(cudaMemcpy(data.data(),out,2*bytes,cudaMemcpyDeviceToHost));
        require(!memcmp(data.data(),data.data()+bytes,bytes),"P010 mismatch");
        check(cudaFree(out));
        std::printf("%d,%.3f,%.3f\n",i,us[0],us[1]);
    }
    check(cudaEventDestroy(a));check(cudaEventDestroy(z));
}
