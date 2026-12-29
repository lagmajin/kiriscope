#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
using namespace cv;
using Clock=std::chrono::steady_clock;
extern "C" __declspec(dllexport) const char* versionNext(){
    setNumThreads(1);
    return CV_VERSION;
}
extern "C" __declspec(dllexport) double compareNext(int op,int w,int h,int frames,
        uchar* data,double* input,double* result,int* metrics){
    try{
        Mat src(h,w,CV_8U,data),src2(h,w,CV_8U,data+w*h);
        Mat plane(h,w,CV_64F,input), output, temp;
        auto kernel=getStructuringElement(MORPH_RECT,{5,5});
        Matx33d sharp(0,-1,0,-1,5,-1,0,-1,0);
        auto orb=ORB::create(500,1.2f,4,16,0,2,ORB::FAST_SCORE,31,20);
        auto start=Clock::now();
        switch(op){
        case 0: resize(src,output,{w/2+1,h/2+1});break;
        case 1: filter2D(src,output,-1,sharp);break;
        case 2: dilate(src,output,kernel,{-1,-1},1,BORDER_REPLICATE);break;
        case 3: erode(src,output,kernel,{-1,-1},1,BORDER_REPLICATE);break;
        case 4: dft(plane,output,DFT_COMPLEX_OUTPUT);break;
        case 5:
            if((w|h)&1){
                // Independent orthonormal reference for odd lengths.
                auto basis=[](int n){
                    Mat a(n,n,CV_64F);
                    for(int k=0;k<n;k++)for(int j=0;j<n;j++)
                        a.at<double>(k,j)=std::sqrt((k?2.:1.)/n)*std::cos(CV_PI*(j+.5)*k/n);
                    return a;
                };
                Mat a=basis(h),b=basis(w);
                start=Clock::now();
                output=a*plane*b.t();
            }else dct(plane,output);
            break;
        case 6:{
            std::vector<KeyPoint> a,b;
            Mat da,db;
            orb->detectAndCompute(src,noArray(),a,da);
            orb->detectAndCompute(src2,noArray(),b,db);
            std::vector<DMatch> matches;
            BFMatcher(NORM_HAMMING,true).match(da,db,matches);
            double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            metrics[0]=(int)a.size();metrics[1]=(int)b.size();
            metrics[2]=(int)matches.size();metrics[3]=0;
            metrics[4]=metrics[5]=0;
            for(auto m:matches){
                auto delta=b[m.trainIdx].pt-a[m.queryIdx].pt-Point2f(7,4);
                if(delta.dot(delta)<=4)metrics[3]++;
                if(m.distance<=64){
                    metrics[4]++;
                    if(delta.dot(delta)<=4)metrics[5]++;
                }
            }
            return us;
        }
        case 10:blur(src,output,{7,7},{-1,-1},BORDER_REPLICATE);break;
        case 11:threshold(src,output,127,255,THRESH_BINARY);break;
        case 7:case 8:case 9:{
            int c=op==7?1:op-5;
            for(int i=0;i<frames;i++){
                Mat frame(h,w,CV_MAKETYPE(CV_8U,c),data+i*w*h*c);
                GaussianBlur(frame,temp,{7,7},1,1,BORDER_REPLICATE);
                if(i==0)temp.copyTo(output);
                else addWeighted(output,0.25,temp,0.75,0,output);
                output.copyTo(Mat(h,w,frame.type(),data+(i+frames)*w*h*c));
            }
            break;
        }
        default:return -1;
        }
        double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if(op<7 || op>9){
            Mat out64(output.size(),CV_MAKETYPE(CV_64F,output.channels()),result);
            output.convertTo(out64,CV_64F);
        }
        return us;
    }catch(...){return -1;}
}
