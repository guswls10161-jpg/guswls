#include "../solver/flex/flex.c"
/* Local search with explicit, immutable endpoints per call. Use the same
   occupancy and four-layer geometric rules as the V24 physical solver. */
API void place(Cell *map,int W,int H,Route *r,int val){
    Board b={W,H,W+19,(W+19)*(H+19),map};
    paint(&b,r,val);
}
API int probe(Cell *map,int W,int H,Job *job,Route *r,int *scratch,
              int seed,double lo,double hi,double lambda){
    Board b={W,H,W+19,(W+19)*(H+19),map};
    double m[3];
    int ok=flex_wire(map,W,H,job,r,scratch,seed,0,lo,hi,lambda,0,m);
    if(ok)paint(&b,r,-1);
    return ok;
}
