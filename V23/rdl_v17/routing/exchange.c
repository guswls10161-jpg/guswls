#include "repair.c"
/* Test two-way C4 permutations. Each wire keeps its own axial/diagonal
   budget. A zero-loss swap may leave one missing wire, but only if the
   new pair can be routed jointly in isolation. */
API int exchange_pass(Cell *map,int W,int H,int n,Job *jobs,int *ids,int *seeds,
                      Route *out,int *active,int *failed,int *scratch,int nfail,
                      int *calls,int *changes){
    Board board={W,H,W+19,(W+19)*(H+19),map};
    Board *B=&board;
    End *x=(End*)scratch,*y=x+8192;
    int *near=malloc(sizeof(int)*n);
    if(!near)return -1;
    int count=0;
    *calls=0;
    for(int m=0;m<nfail;m++){
        uint32_t seed=seeds[m];
        int i=ids[m],unsolved=i;
        Job a=jobs[i];
        changes[m]=-1;
        for(int l=0;l<n;l++){
            int k=(l+seed%n)%n;
            if(!active[k])continue;
            Job b=jobs[k];
            if(abs(b.start.x-a.finish.x)>a.ax+a.di||abs(b.start.y-a.finish.y)>a.ax+a.di||
               abs(a.start.x-b.finish.x)>b.ax+b.di||abs(a.start.y-b.finish.y)>b.ax+b.di)continue;
            Job u=a,v=b;u.start=b.start;v.start=a.start;
            paint(B,out+k,-1);
            int nb=0;
            for(int j=0;j<n;j++){
                if(j==k||!active[j])continue;
                int r=3+a.ax+a.di+b.ax+b.di+jobs[j].ax+jobs[j].di;
                if(abs(a.start.x-jobs[j].start.x)>r||abs(a.start.y-jobs[j].start.y)>r)continue;
                near[nb++]=j;paint(B,out+j,-1);
            }
            Route t,z;
            ++*calls;
            int good=diverse(B,&u,mix(seed+k),x,y,&t);
            if(good){
                paint(B,&t,1);++*calls;
                good=diverse(B,&v,mix(seed+k+i),x,y,&z);
                paint(B,&t,-1);
            }
            for(int j=0;j<nb;j++)paint(B,out+near[j],1);
            if(!good){paint(B,out+k,1);continue;}
            ++*calls;
            if(!diverse(B,&u,mix(seed+k),x,y,&t)){
                paint(B,out+k,1);continue;
            }
            jobs[i]=u;jobs[k]=v;out[i]=t;active[i]=1;
            paint(B,out+i,1);active[k]=0;
            changes[m]=k;
            ++*calls;
            if(diverse(B,&v,mix(seed+k+i),x,y,out+k)){
                active[k]=1;paint(B,out+k,1);unsolved=-1;
            }else unsolved=k;
            break;
        }
        if(unsolved>=0)failed[count++]=unsolved;
    }
    free(near);
    return count;
}
