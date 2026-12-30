/* Four independent straight layers in a fixed rectangle, no inter-net constraints.
   Integer units of 4um and floor(10^8 * length), no floating-point geometry. */
#include <stdint.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
typedef int64_t Tick;
#define AX 400000000LL
#define FEE 2500000000LL
#define MIN 7200000000LL
#define HUGE 1200000000000LL
static int Abs(int x){return x>=0?x:-x;}
static int min(int x,int y){return x<y?x:y;}
static int max(int x,int y){return x>y?x:y;}
static const int dx[]={1,1,0,-1,-1,-1,0,1},dy[]={0,1,1,1,0,-1,-1,-1};
static Tick oct(int u,int v,const Tick* D){
    int x=Abs(u),y=Abs(v);return AX*Abs(x-y)+D[min(x,y)];
}
static Tick len(int A,int B,const Tick* D){return A*AX + D[B];}
static Tick single(int W,int H,const int* c4,const int* mic,const Tick*D,
                   Tick lo,Tick hi, Tick target, int* out){
    int ax=c4[0],ay=c4[1],bx=mic[0],by=mic[1];
    Tick raw=oct(bx-ax,by-ay,D);
    if(raw<lo)raw=lo;
    if(raw<MIN)raw=MIN;
    if(raw>hi)return HUGE;
    Tick best=raw+FEE;
    if(best<=target)return best;
    for(int r=0;r<8;r++){
        int d1=r&1;
        for(int k=d1?5:7;k<=c4[2+r];k++){
            int x=ax+k*dx[r],y=ay+k*dy[r];
            int xa=d1?0:k,xd=d1?k:0;
            Tick m1=len(xa,xd,D);
            if(m1+4400000000LL>=best)break;
            if(m1+oct(bx-x,by-y,D)>=best)continue;
            for(int s=0;s<8;s++){
                int d4=s&1;
                for(int l=d4?4:5;l<=mic[2+s];l++){
                    int qx=bx+l*dx[s],qy=by+l*dy[s];
                    int A=xa+(d4?0:l),B=xd+(d4?l:0);
                    Tick base=len(A,B,D);
                    if(base+2400000000LL>=best)break;
                    int u=qx-x,v=qy-y;
                    /* Nondecreasing with l by triangle inequality, except a
                       possible single tick from separate floor operations. */
                    if(base+oct(u,v,D)>best)break;
                    for(int g=0;g<4;g++){
                        int ux=dx[g],uy=dy[g];
                        for(int h=0;h<4;h++){
                            int vx=dx[h],vy=dy[h];
                            int det=ux*vy-uy*vx;
                            if(det){
                                int a=u*vy-v*vx,b=v*ux-u*uy;
                                if(Abs(det)==2&&((a|b)&1))continue;
                                a/=det;b/=det;
                                int ac=Abs(a),bc=Abs(b);
                                if(ac<3||bc<3)continue;
                                int mx=x+ux*a,my=y+uy*a;
                                if(mx<0||my<0||mx>W||my>H)continue;
                                int diag=(g&1?ac:0)+(h&1?bc:0);
                                Tick val=len(A+ac+bc-diag,B+diag,D);
                                if(val>=lo && val<=hi && val<best){
                                    best=val;
                                    out[0]=x;out[1]=y;out[2]=mx;out[3]=my;out[4]=qx;out[5]=qy;
                                    if(best<=target)return best;
                                }
                            }else{
                                if(u*uy!=v*ux)continue;
                                /* Parallel M2 and M3: middle via on the
                                   line through x,y. Include opposite rays. */
                                int a=ux?u/ux:v/uy;
                                int m=Abs(a),sg=a<0?-1:1;
                                if(m>=6){
                                    Tick val=len(A+(g&1?0:m),B+(g&1?m:0),D);
                                    if(val>=lo && val<=hi && val<best){
                                        best=val;
                                        out[0]=x;out[1]=y;out[2]=x+ux*3*sg;out[3]=y+uy*3*sg;out[4]=qx;out[5]=qy;
                                        if(best<=target)return best;
                                    }
                                }
                                for(int n=3;;n++){
                                    int k=m+2*n;
                                    Tick val=len(A+(g&1?0:k),B+(g&1?k:0),D);
                                    if(val>=best||val>hi)break;
                                    int mx=x-ux*n*sg,my=y-uy*n*sg;
                                    if(mx<0||mx>W||my<0||my>H){
                                        mx=qx+ux*n*sg;my=qy+uy*n*sg;
                                        if(mx<0||mx>W||my<0||my>H)break;
                                    }
                                    if(val>=lo){
                                        best=val;
                                        out[0]=x;out[1]=y;out[2]=mx;out[3]=my;out[4]=qx;out[5]=qy;
                                        if(best<=target)return best;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return best;
}
API void compute(int W,int H,int N,const int* c4,const int* mic,const Tick* D,
                 const Tick* lo,const Tick* hi,const Tick* target,Tick* res,int* via){
    for(int i=0;i<N;i++)res[i]=single(W,H,c4+i*10,mic+i*10,D,lo[i],hi[i],target[i],via+i*6);
}
