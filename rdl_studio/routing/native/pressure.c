/* ACORN-inspired route pressure, applied inside the native four-layer ray
   enumerator. A pressure-blind envelope samples the SAME geometric candidates
   in both modes. Search pressure never enters the official objective. */
#include "flex.c"
typedef struct { float wire,via; } Heat;
static inline void spread(Heat*m,int w,int idx,int v,float val){
    for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){
        int d=x*x+y*y;
        Heat *s=&m[idx+y*w+x];
        if(d<(v?7:4)) s->wire+=val;
        if(d<(v?9:7)) s->via+=val;
    }
}
API void deposit(int W,int H,Heat*field,Route*r,float amount){
    Board b={W,H,W+19,(W+19)*(H+19),NULL};
    for(int l=0;l<4;l++){
        Heat*m=field+l*b.stride;
        Point a=r->p[l],q=r->p[l+1];
        if(l>0)spread(m,b.w,indexof(&b,a),1,amount);
        if(l<3)spread(m,b.w,indexof(&b,q),1,amount);
        for(int j=0;j<=(r->bend==l);j++){
            Point b2=(r->bend==l&&j==0)?r->turn:q;
            int dx=b2.x-a.x,dy=b2.y-a.y;
            int idx=indexof(&b,a),step=sg(dx)+b.w*sg(dy),n=abs(dx?dx:dy);
            for(int t=0;t<=n;t++,idx+=step)spread(m,b.w,idx,0,amount);
            a=b2;
        }
    }
}
static inline double pressure(Board*b,Heat*field,Route*r){
    double h=0.;
    for(int l=0;l<4;l++){
        Heat*m=field+l*b->stride;
        Point a=r->p[l],q=r->p[l+1];
        if(l>0)h+=2.*m[indexof(b,a)].via;
        if(l<3)h+=2.*m[indexof(b,q)].via;
        int dx=q.x-a.x,dy=q.y-a.y;
        int idx=indexof(b,a),step=sg(dx)+b->w*sg(dy),n=abs(dx?dx:dy);
        for(int t=0;t<=n;t++,idx+=step)h+=m[idx].wire;
    }
    return h>1e-4?h:0.;
}
/* The candidate set is determined only by geometry, the incumbent, seed,
   and number of attempts. We stop at 48 valid samples or complete exhaustion.
   The open route aspiration window is 28 micrometres. */
API int sample(Cell *map,int W,int H,Job *job,Route *out,int *scratch,
               int seed,double low,double high,double lambda,Heat*field,
               int on,double *details){
    Board ref={W,H,W+19,(W+19)*(H+19),map},*B=&ref;
    End *x=(End*)scratch,*y=x+8192;
    Job sweep=*job;
    sweep.ax=(int)(high/4.)+1;
    sweep.di=(int)(high/DI)+1;
    int nx=ends(B,x,&sweep,1,seed&7),ny=ends(B,y,&sweep,0,(seed>>3)&7);
    if(!nx||!ny)return 0;
    Route r={0},base={0},negotiated={0};
    r.p[0]=job->start;r.p[4]=job->finish;r.bend=-1;
    double best=1.e15,score=1.e15,chosenHeat=0.,baseHeat=0.;
    int kept=0,probes=0,pressured=0;
    low-=1.e-7;high+=1.e-7;
    for(int s=0;s<nx;s++){
        End v=x[s]; double first=L(v.ax,v.di),tax=lambda*(first-28.);
        if(first+44.>high||first+44.+tax>best+28.||low+tax>best+28.)continue;
        if(first+L1(v.p,job->finish)>high||first+L1(v.p,job->finish)+tax>best+28.)continue;
        for(int t=0;t<ny;t++){
            End w=y[t];double head=first+L(w.ax,w.di);
            if(head+24.>high||head+24.+tax>best+28.)continue;
            Point p=v.p,q=w.p;
            int dx=abs(p.x-q.x),dy=abs(p.y-q.y);
            int u=dx>dy?dx:dy,h=dx>dy?dy:dx;
            if(head+L(u-h,h)>high||head+L(u-h,h)+tax>best+28.)continue;
#define ADD(A,D) do { \
    int ax=(A),diag=(D); \
    double len=L(ax,diag)+head, val=len+tax; \
    if(ax<0||diag<0||ax+diag<6||len<low||len>high||val>best+28.)break; \
    probes++; if(!exact(B,p,q,ax,diag,seed+kept*73,&r))break; \
    double heat=pressure(B,field,&r); \
    if(heat>0.)pressured++; \
    if(val<best-1.e-8){best=val;base=r;baseHeat=heat;} \
    double penalized=val+0.70*heat; \
    if(penalized<score-1.e-8){score=penalized;negotiated=r;chosenHeat=heat;} \
    if(++kept>=48)goto done; \
} while(0)
            ADD(u-h,h);
            if(u!=h){
                ADD(u-h,u);
                if(((u+h)&1)==0)ADD(0,u);
            }
            if(h){ADD(u+h,0);ADD(u+h,h);}
            ADD(u+h,u);
            if(!h||h==u)for(int z=0;z<2;z++){
                if(z?h!=u:h!=0)continue;
                double inc=z?DI:4.;
                int back=(int)ceil(((low-head)/inc-u)/2.);
                if(back<3)back=3;
                for(int k=back;k<=back+4;k++){
                    int budget=u+2*k;
                    if(inc*budget+head>high||inc*budget+head+tax>best+28.)break;
                    ADD(z?0:budget,z?budget:0);
                }
            }
#undef ADD
        }
    }
done:
    details[0]=probes; details[1]=kept;details[2]=pressured;
    details[3]=baseHeat;details[4]=chosenHeat;
    *out=on?negotiated:base;
    return kept>0;
}

/* Local search with explicit, immutable endpoints per call. Use the same
   occupancy and four-layer geometric rules as the physical solver. */
API void place(Cell *map,int W,int H,Route *r,int val){
    Board b={W,H,W+19,(W+19)*(H+19),map};
    paint(&b,r,val);
}
