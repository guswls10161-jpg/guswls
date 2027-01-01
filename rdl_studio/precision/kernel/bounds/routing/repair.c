/* Local repair of wire collisions. The trial wire is routed in a cleared
   region and only conflicting neighbors are subsequently moved. Reject a
   repair if it increases the total number of missing wires. */
#include "rays15.c"
#include <string.h>
static inline int hit(Board *B,Route *r){
    for(int l=0;l<4;l++){
        Cell *m=B->map+B->stride*l;
        Point a=r->p[l],b=r->p[l+1];
        if(l>0 && m[indexof(B,a)].via)return 1;
        if(l<3 && m[indexof(B,b)].via)return 1;
        if(r->bend==l){
            if(!clear(B,m,a,r->turn))return 1;
            a=r->turn;
        }
        int dx=b.x-a.x,dy=b.y-a.y;
        int j=indexof(B,a),step=sg(dx)+B->w*sg(dy),n=abs(dx?dx:dy);
        for(int t=0;t<=n;t++,j+=step)if(m[j].wire&32767)return 1;
    }
    return 0;
}
static inline uint32_t mix(uint32_t s){
    s ^= s >> 16; s*=0x7feb352d; s^=s>>15;s*=0x846ca68b;s^=s>>16;
    return s;
}
static int diverse(Board *B,Job *job,uint32_t seed,End *x,End *y,Route *r){
    r->p[0]=job->start;r->p[4]=job->finish;r->bend=-1;
    int nx=ends(B,x,job,1,seed&7),ny=ends(B,y,job,0,(seed>>3)&7);
    if(!ny||!nx)return 0;
    int first=(seed>>10)%nx,last=mix(seed)%ny,limit=7+((seed>>7)&3);
    if((seed&15)<4)limit=2048;
    for(int pass=0;pass<2;pass++){
        for(int z=0;z<nx;z++){
            End v=x[(z+first)%nx];
            if((v.ax+v.di>limit)!=(pass!=0))continue;
            for(int k=0;k<ny;k++){
                End w=y[(k+last)%ny];
                int a=job->ax-v.ax-w.ax,d=job->di-v.di-w.di;
                if(a<0||d<0)continue;
                int s=(seed>>10)&32767;
                if(job->bend==0?exact(B,v.p,w.p,a,d,s,r):bending(B,v.p,w.p,a,d,s,r))return 1;
            }
        }
    }
    return 0;
}
API int repair_pass(Cell *map,int W,int H,int n,Job *jobs,int *ids,int *seeds,
                    Route *out,int *active,int *failed,int *scratch,int nfail,int *calls){
    Board board={W,H,W+19,(W+19)*(H+19),map};
    Board *B=&board;
    End *x=(End*)scratch,*y=x+8192;
    int *close=malloc(sizeof(int)*n);
    Route *backup=malloc(sizeof(Route)*n);
    if(!close||!backup){free(close);free(backup);return -1;}
    int count=0;
    *calls=0;
    for(int i=0;i<nfail;i++){
        int j=ids[i];
        uint32_t seed=seeds[i];
        if(active[j])continue;
        Job *job=jobs+j;
        int radius=job->ax+job->di+3,nb=0;
        for(int l=0;l<n;l++){
            int k=(l+seed%n)%n;
            if(!active[k])continue;
            int r=radius+jobs[k].ax+jobs[k].di;
            if(abs(job->start.x-jobs[k].start.x)>r||abs(job->start.y-jobs[k].start.y)>r)continue;
            close[nb++]=k;
            paint(B,out+k,-1);
        }
        ++*calls;
        if(!diverse(B,job,seed,x,y,out+j)){
            for(int m=0;m<nb;m++)paint(B,out+close[m],1);
            failed[count++]=j;continue;
        }
        paint(B,out+j,1);active[j]=1;
        int nmove=0;
        for(int m=0;m<nb;m++){
            int k=close[m];
            if(hit(B,out+k)){
                backup[nmove]=out[k];
                close[nmove++]=k;active[k]=0;
            }else paint(B,out+k,1);
        }
        int next=-1,reject=0;
        for(int m=0;m<nmove;m++){
            int k=close[m];
            ++*calls;
            if(diverse(B,jobs+k,mix(seed+k),x,y,out+k)){
                paint(B,out+k,1);active[k]=1;
            }else if(next<0)next=k;
            else {reject=1;break;}
        }
        if(reject){
            paint(B,out+j,-1);active[j]=0;
            for(int m=0;m<nmove;m++){
                int k=close[m];
                if(active[k])paint(B,out+k,-1);
                out[k]=backup[m];paint(B,out+k,1);active[k]=1;
            }
            failed[count++]=j;
        }else if(next>=0)failed[count++]=next;
    }
    free(close);free(backup);
    return count;
}
