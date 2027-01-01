/* Fixed endpoints: widen each failed net's length window. All quantities
   used for candidate ranking are in micrometres. The returned routes
   require independent full-geometry and integer checks by the caller. */
#include "rays.c"
#include <math.h>
#define DI 5.6568542494923801952
static inline double L(int a,int d){return a*4.+d*DI;}
static inline double L1(Point a,Point b){
    int dx=abs(a.x-b.x),dy=abs(a.y-b.y);
    return L(abs(dx-dy),dx<dy?dx:dy);
}
static inline double weighted(double len,double first,double lambda){
    return len+lambda*(first-28.);
}
static inline void test_budget(Board *b, Point p, Point q, int a,int d,
            double head, double low, double high, double tax,
            int seed, Route *r, double *best){
    if(a<0||d<0||a+d<6)return;
    double len=L(a,d)+head, val=len+tax;
    if(len<low||len>high||val>=*best-1e-8)return;
    if(exact(b,p,q,a,d,seed,r)){*best=val;r->bend=-1;}
}

/* Probe both orders of the two middle straight segments. For given ray
   endpoints, their displacements give finitely many axis/diagonal splits.
   Parallel rays may backtrack on the adjacent layer. */
static int relax(Board *B, Job *job, int seed, End *x, End *y, Route *r,
                 double low, double high, double lambda, double bound){
    Job sweep=*job;
    sweep.ax=(int)(high/4.)+1;
    sweep.di=(int)(high/DI)+1;
    int nx=ends(B,x,&sweep,1,seed&7),ny=ends(B,y,&sweep,0,(seed>>3)&7);
    if(!nx||!ny)return 0;
    r->p[0]=job->start;r->p[4]=job->finish;r->bend=-1;
    double best=bound;
    low-=1.e-7;high+=1.e-7;
    for(int s=0;s<nx;s++){
        End v=x[s];
        double first=L(v.ax,v.di), tax=lambda*(first-28.);
        if(first+44.>high || first+44.+tax>=best-1.e-8 || low+tax>=best-1.e-8)continue;
        if(first+L1(v.p,job->finish)>high+1.e-8 || first+L1(v.p,job->finish)+tax>=best-1.e-8)continue;
        for(int t=0;t<ny;t++){
            End w=y[t];
            double head=first+L(w.ax,w.di);
            if(head+24.>high||head+24.+tax>=best-1.e-8)continue;
            Point p=v.p,q=w.p;
            int dx=abs(p.x-q.x),dy=abs(p.y-q.y);
            int u=dx>dy?dx:dy,h=dx>dy?dy:dx;
            if(head+L(u-h,h)>high||head+L(u-h,h)+tax>=best-1.e-8)continue;
#define TRY(a,d) test_budget(B,p,q,(a),(d),head,low,high,tax,seed,r,&best)
            TRY(u-h,h);
            if(u!=h){
                TRY(u-h,u);
                if(((u+h)&1)==0)TRY(0,u);
            }
            if(h){
                TRY(u+h,0);
                TRY(u+h,h);
            }
            TRY(u+h,u);
            if(!h||h==u){
                for(int z=0;z<2;z++){
                    if(z?h!=u:h!=0)continue;
                    double inc=z?DI:4.;
                    int back=(int)ceil(((low-head)/inc-u)/2.);
                    if(back<3)back=3;
                    for(int k=back;k<=back+4;k++){
                        int budget=u+2*k;
                        if(inc*budget+head>high||inc*budget+head+tax>=best-1.e-8)break;
                        TRY(z?0:budget,z?budget:0);
                    }
                }
            }
#undef TRY
            if(best<=low+2e-7)return best<bound;
        }
    }
    return best<bound;
}

static inline double measure(Route *r){
    double value=0.;
    for(int i=0;i<4;i++){
        Point p=r->p[i],q=r->p[i+1];
        value+=i==r->bend?L1(p,r->turn)+L1(r->turn,q):L1(p,q);
    }
    return value;
}

/* Each call processes a single net. Preserve an existing feasible wire
   unless the score decreases. Never swap C4 endpoints between jobs. */
API int flex_wire(Cell *map,int W,int H,Job *job,Route *r,int *scratch,
       int seed,int active,double low,double high,double lambda,int allow_exact,
       double *metric){
    Board b={W,H,W+19,(W+19)*(H+19),map};
    End *x=(End*)scratch,*y=x+8192;
    double bound=1.e20;
    if(active){
        paint(&b,r,-1);
        bound=weighted(measure(r)+(r->bend>=0?25.:0.),L1(r->p[0],r->p[1]),lambda);
    }
    Route trial={0};
    int success=0;
    if(allow_exact){
        double len=L(job->ax,job->di);
        if(len>=low-1e-7&&len<=high+1e-7&&job->bend<=1&&job->ax>=0&&job->di>=0 &&
            pick(&b,job,seed,x,y,&trial)){
            if(weighted(len+25.*job->bend,L1(trial.p[0],trial.p[1]),lambda)<bound-1.e-8)success=1;
        }
    }
    if(!success)success=relax(&b,job,seed,x,y,&trial,low,high,lambda,bound);
    if(success){
        *r=trial;
        metric[0]=measure(r);
        metric[1]=L1(r->p[0],r->p[1]);
        metric[2]=(r->bend>=0?1.:0.);
    }
    if(active||success)paint(&b,r,1);
    return success;
}
