/* Physical lift. Exact axis and diagonal tick counts, no objective tables.
   Straight layers and monotone single bends in M2/M3; incomplete search.
   All four layers use 4 um grid points with nine padding cells on each side. */
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
typedef struct {int x,y;} Point;
typedef struct {unsigned short wire,via;} Cell;
typedef struct {Point p; int idx,ax,di;} End;
typedef struct {Point start,finish; int ax,di,bend;} Job;
typedef struct {Point p[5],turn;int bend;} Route;
typedef struct {int width,height,w,stride;Cell *map;} Board;
static const int DX[]={1,1,0,-1,-1,-1,0,1},DY[]={0,1,1,1,0,-1,-1,-1};
static inline int sg(int a){return (a>0)-(a<0);}
static inline int indexof(Board *B,Point a){return (a.y+9)*B->w+a.x+9;}
static inline int inside(Board *B,Point p){return p.x>=0&&p.y>=0&&p.x<=B->width&&p.y<=B->height;}
static inline Point plus(Point a,Point b,int n){Point t={a.x+b.x*n,a.y+b.y*n};return t;}
static inline int direction(Point d,int w){return sg(d.x)+sg(d.y)*w;}
static inline void mark(Cell *m,int w,int k,int via,int val){
    for(int y=-2;y<=2;y++){
        Cell *c=m+k+y*w;
        for(int x=-2;x<=2;x++){
            int t=x*x+y*y;
            if(t<(via?7:4)) c[x].wire+=val;
            if(t<(via?9:7)) c[x].via+=val;
        }
    }
}
static inline void stroke(Board *B,Cell *m,Point a,Point b,int val){
    int dx=b.x-a.x,dy=b.y-a.y;
    int j=indexof(B,a),step=sg(dx)+B->w*sg(dy),len=abs(dx?dx:dy);
    for(int t=0;t<=len;t++,j+=step)mark(m,B->w,j,0,val);
}
static void paint(Board *B,Route *r,int val){
    for(int l=0;l<4;l++){
        Cell *m=B->map+B->stride*l;
        Point a=r->p[l],b=r->p[l+1];
        if(l>0)mark(m,B->w,indexof(B,a),1,val);
        if(l<3)mark(m,B->w,indexof(B,b),1,val);
        if(r->bend==l){stroke(B,m,a,r->turn,val);a=r->turn;}
        stroke(B,m,a,b,val);
    }
}
static inline int clear(Board *B,Cell *m,Point a,Point b){
    int dx=b.x-a.x,dy=b.y-a.y;
    int j=indexof(B,a),step=sg(dx)+B->w*sg(dy),n=abs(dx?dx:dy);
    for(int t=0;t<=n;t++,j+=step)if(m[j].wire)return 0;
    return 1;
}
static inline int middle(Board *B,Point p,Point q,Point m,Route *r){
    if(!inside(B,m))return 0;
    Cell *m2=B->map+B->stride,*m3=m2+B->stride;
    int idx=indexof(B,m);
    if(m2[idx].via||m3[idx].via)return 0;
    if(!clear(B,m2,p,m)||!clear(B,m3,q,m))return 0;
    r->p[1]=p; r->p[2]=m;r->p[3]=q;
    return 1;
}
static inline int exact(Board *B,Point p,Point q,int a,int d,int seed,Route *r){
    int x=q.x-p.x,y=q.y-p.y,u=abs(x),v=abs(y);
    if(a<0||d<0||u>a+d||v>a+d||a+d<6)return 0;
    int min=u<v?u:v,max=u>v?u:v;
    if(max-min+min*1.4142135623730951>a+d*1.4142135623730951+1e-9)return 0;
    /* Nonparallel rays: check both possible layer orders. */
    if(a && d){
        if(a<3||d<3)return 0;
        for(int t=0;t<4;t++){
            int k=1+2*((t+(seed>>7))&3);
            int dx=d*DX[k],dy=d*DY[k],ax=x-dx,ay=y-dy;
            if((ax&&ay)||abs(ax)+abs(ay)!=a)continue;
            for(int z=0;z<2;z++){
                Point m=((z+(seed>>6))&1)?(Point){p.x+dx,p.y+dy}:(Point){p.x+ax,p.y+ay};
                if(middle(B,p,q,m,r))return 1;
            }
        }
        return 0;
    }
    if(a && u && v){
        if(u+v!=a||min<3)return 0;
        for(int z=0;z<2;z++){
            Point m=((z+(seed>>6))&1)?(Point){p.x,q.y}:(Point){q.x,p.y};
            if(middle(B,p,q,m,r))return 1;
        }
        return 0;
    }
    if(d && u!=v){
        if((x+y)&1||max!=d||max-min<6)return 0;
        int l=(x+y)/2,h=(x-y)/2;
        for(int z=0;z<2;z++){
            Point m=((z+(seed>>6))&1)?(Point){p.x+l,p.y+l}:(Point){p.x+h,p.y-h};
            if(middle(B,p,q,m,r))return 1;
        }
        return 0;
    }
    /* Parallel or opposite rays, including p=q. */
    int n=a+d;
    if(n<max||((n-max)&1))return 0;
    if(n==max){
        int off=(seed*71)%(n-5);
        for(int k=0;k<n-5;k++){
            int l=3+(off+k)%(n-5);
            Point m={p.x+sg(x)*l,p.y+sg(y)*l};
            if(middle(B,p,q,m,r))return 1;
        }
    }else{
        int back=(n-max)/2;
        if(back<3)return 0;
        for(int z=0;z<(max?2:8);z++){
            if(!max && (z&1)!=(d!=0))continue;
            Point m=!max?(Point){p.x+DX[z]*back,p.y+DY[z]*back}:
                ((z+seed)&1)?(Point){p.x-sg(x)*back,p.y-sg(y)*back}:
                              (Point){q.x+sg(x)*back,q.y+sg(y)*back};
            if(middle(B,p,q,m,r))return 1;
        }
    }
    return 0;
}
static int ends(Board *B,End *out,Job *job,int first,int phase){
    Point start=first?job->start:job->finish;
    Cell *layer=B->map+(first?0:3)*B->stride;
    Cell *inner=B->map+(first?1:2)*B->stride;
    int count=0;
    for(int row=0;row<8;row++){
        int k=(row+phase)&7,d=k&1;
        int mn=first?(d?5:7):(d?4:5),mx=d?job->di:job->ax;
        Point direc={DX[k],DY[k]};
        for(int j=1;j<=mx;j++){
            Point p=plus(start,direc,j);
            if(!inside(B,p))break;
            int idx=indexof(B,p);
            if(layer[idx].wire & (j<mn?32767:65535)) break;
            if(j<mn||layer[idx].via||inner[idx].via)continue;
            if(count>=8192)return count;
            out[count++]=(End){p,idx,d?0:j,d?j:0};
        }
    }
    return count;
}
static inline int bending(Board *B,Point p,Point q,int a,int d,int seed,Route *r){
    int dx=q.x-p.x,dy=q.y-p.y,u=abs(dx),v=abs(dy);
    if(abs(u-v)!=a||(u<v?u:v)!=d||a==0||d==0)return 0;
    Cell *m2=B->map+B->stride,*m3=m2+B->stride;
    Point diag={sg(dx),sg(dy)},axis={u>v?sg(dx):0,v>u?sg(dy):0};
    for(int t=0;t<2;t++){
        int dd=(t+(seed>>6))&1,full=dd?d:a,small=dd?a:d;
        Point major=dd?diag:axis,minor=dd?axis:diag;
        if(full<4)continue;
        for(int s=1;s<=full-3;s++){
            int split=1+((seed+s-1)%(full-3));
            for(int orientation=0;orientation<4;orientation++){
                int mode=(orientation+(seed>>8))&3,reverse=mode&1;
                Point b=reverse?q:p,e=reverse?p:q;
                int h=reverse?-1:1;
                Point corner=mode&2?plus(b,minor,h*small):plus(b,major,h*split);
                Point m=mode&2?plus(corner,major,h*split):plus(corner,minor,h*small);
                int k=indexof(B,m),x=m.x-b.x,y=m.y-b.y;
                Cell *bend=reverse?m3:m2,*straight=reverse?m2:m3;
                if(x*x+y*y<9||m2[k].via||m3[k].via)continue;
                if(!clear(B,bend,b,corner)||!clear(B,bend,corner,m)||!clear(B,straight,m,e))continue;
                r->p[1]=p;r->p[2]=m;r->p[3]=q;r->turn=corner;r->bend=reverse?2:1;
                return 1;
            }
        }
    }
    return 0;
}
static int pick(Board *B,Job *job,int seed,End *x,End *y,Route *r){
    r->p[0]=job->start;r->p[4]=job->finish;r->bend=-1;
    int nx=ends(B,x,job,1,seed),ny=ends(B,y,job,0,seed>>3);
    if(!ny||!nx)return 0;
    /* Prefer short first-layer paths to honor the global M1 budget. */
    for(int pass=0;pass<2;pass++){
        for(int z=0;z<nx;z++){
            End v=x[z];
            if((v.ax+v.di>(7+(seed&3)))!=(pass!=0))continue;
            for(int k=0;k<ny;k++){
                End w=y[k];
                int a=job->ax-v.ax-w.ax,d=job->di-v.di-w.di;
                if(a<0||d<0)continue;
                if(job->bend==0?exact(B,v.p,w.p,a,d,seed,r):bending(B,v.p,w.p,a,d,seed,r))return 1;
            }
        }
    }
    return 0;
}
/* Reuse successful segments between local repair passes.  Active routes
   are removed explicitly at the end of each call by the Python wrapper. */
API int route_pass(Cell *map,int W,int H,int n, Job *jobs,int *ids,int *seeds,Route *out,int *active,int *failed,int *scratch){
    Board b={W,H,W+19,(W+19)*(H+19),map};
    End *x=(End*)scratch,*y=x+8192;
    int count=0;
    for(int i=0;i<n;i++){
        int j=ids[i];
        if(active[j]){paint(&b,out+j,-1);active[j]=0;}
    }
    for(int i=0;i<n;i++){
        int j=ids[i];
        if(pick(&b,jobs+j,seeds[i],x,y,out+j)){
            paint(&b,out+j,1);active[j]=1;
        }else failed[count++]=j;
    }
    return count;
}
API void remove_routes(Cell *map,int W,int H,int n,Route *out,int *active){
    Board b={W,H,W+19,(W+19)*(H+19),map};
    for(int i=0;i<n;i++)if(active[i]){paint(&b,out+i,-1);active[i]=0;}
}
