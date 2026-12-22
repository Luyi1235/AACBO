from .experiment import save,CASES
import sys

MAIN = ('point','upper','cheapest','pair','ordered','nominal','width','fixed',
        'point_angle','point_count','point_local','point_worst','point_grid')
EXTRA = ('joint','naive','count','angle','worst','grid','local')
CHECK = ('point','upper','cheapest','point_worst','point_angle','point_grid')


def jobs(name):
    if name=='main':
        return [(c,s,1,.65,MAIN,1) for s in range(410000,410032) for c in CASES]
    if name=='bayes':
        return [(c,s,1,.65,EXTRA,8) for s in range(410000,410008) for c in CASES]
    if name=='stress':
        return [(c,s,h,b,CHECK,1) for s in range(510000,510008)
                for c in CASES for h,b in [(1,.35),(1,.8),(2,.65)]]
    raise ValueError(name)


if __name__=='__main__':
    for n in sys.argv[3:]:
        save(sys.argv[1],n,jobs(n),int(sys.argv[2]))
