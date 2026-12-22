// Circle sweep over open sectors. Weights of remaining candidates are
// maintained by price prefix. No angle grid and no calls to the FE model.
#include <vector>
#include <cmath>
#include <algorithm>
#include <set>
using namespace std;
constexpr double PI = 3.14159265358979323846;
struct Event { double t; int id, order; };
struct Prefix {
    vector<int> v;
    explicit Prefix(int n) : v(n+1) {}
    void add(int i,int a) { for (++i;i<(int)v.size();i+=i&-i) v[i]+=a; }
    int sum(int stop) { int s=0; for (int i=stop;i>0;i-=i&-i) s+=v[i]; return s; }
};
extern "C" void sweep(int S,int n,const double* Q,const double* w,const int* depth,
                       const int* price, int count, double* out) {
    vector<Event> events;
    vector<unsigned char> flags(2*S*n,0);
    for (int i=0;i<2*S*n;i++){
        const double* q=Q+3*i;
        double r=hypot(q[1],q[2]);
        if (abs(q[0])>=r){ flags[i]=(q[0]>0); continue; }
        double mid=atan2(q[2],q[1]), half=acos(-q[0]/r);
        auto wrap=[](double v){return v<0?v+2*PI:v;};
        double l=wrap(mid-half), u=wrap(mid+half);
        flags[i]=(l>u);
        events.push_back({l,i,1});
        events.push_back({u,i,-1});
    }
    sort(events.begin(),events.end(),[](const Event& a,const Event& b){return a.t<b.t;});
    vector<Prefix> tree(S,Prefix(n));
    vector<set<int>> safe(S);
    auto change=[&](int key,int sign){
        int s=key/n, j=key%n;
        int v=flags[2*key] ? 0 : depth[j]-flags[2*key+1];
        if(v<0) v=0;
        tree[s].add(j,sign*(count?(v>0):v));
        if (!flags[2*key] && depth[j]==1 && flags[2*key+1]){
            if (sign<0) safe[s].erase(j); else safe[s].insert(j);
        }
    };
    auto total=[&](int s){return w[s]*tree[s].sum(safe[s].empty()?n:price[*safe[s].begin()]);};
    for (int key=0;key<S*n;key++) change(key,1);
    double cost=0,prev=0,best=1e100,width=-1,angle=0;
    for (int s=0;s<S;s++) cost+=total(s);
    auto record=[&](double t){
        double gap=t-prev;
        if(gap>1.e-10 && (cost<best-1.e-10 || (abs(cost-best)<=1.e-10 && gap>width))){
            best=cost; width=gap; angle=(prev+t)*.25;
        }
        prev=t;
    };
    for (auto ev:events){
        record(ev.t);
        int key=ev.id/2, s=key/n;
        cost-=total(s);
        change(key,-1);
        flags[ev.id]=(ev.order>0);
        change(key,1);
        cost+=total(s);
    }
    record(2*PI);
    out[0]=best; out[1]=angle; out[2]=width*.5;
}
