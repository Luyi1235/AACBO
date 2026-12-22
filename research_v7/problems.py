"""Linear FE hosts. The planner is given reference bounds, never the host matrix."""
from functools import lru_cache
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.ndimage import gaussian_filter
from .menu import Menu


@dataclass
class Host:
    factor: object
    port: np.ndarray
    ndof: int
    stiffness: object

    def __call__(self, f):
        rhs = np.zeros(self.ndof)
        rhs[self.port] = f
        return self.factor.solve(rhs)[self.port]

    def audit_only(self):
        return np.stack([self(f) for f in np.eye(len(self.port))], axis=1)


@lru_cache(maxsize=12)
def mesh(case, scale):
    # Squares with a common diagonal. Affine, three-node elements.
    mech = case.startswith('hanger')
    nx, ny = ((44, 12) if mech else (32, 24))
    nx, ny = nx*scale, ny*scale
    width = 4. if mech else 1.
    X,Y = np.meshgrid(np.arange(nx+1),np.arange(ny+1))
    points = np.c_[X.ravel(),Y.ravel()]*(width/nx)
    I = np.arange(len(points)).reshape(ny+1,nx+1)
    a, b, c, d = [g.ravel() for g in (I[:-1,:-1],I[:-1,1:],I[1:,:-1],I[1:,1:])]
    triangles = [np.c_[a,b,d],np.c_[a,d,c]]
    n = 2 if mech else 1
    nu = .3
    D = np.array([[1.,nu,0.],[nu,1.,0.],[0.,0.,(1.-nu)/2]])/(1.-nu**2)
    def element(nodes):
        xy = points[nodes[0]]
        grad = np.linalg.inv(np.column_stack([np.ones(3),xy]))[1:]
        if mech:
            B = np.zeros((3,6))
            B[0,0::2], B[1,1::2] = grad
            B[2,0::2], B[2,1::2] = grad[::-1]
            element = B.T@D@B
        else:
            element = grad.T@grad
        area = abs(np.linalg.det(xy[1:]-xy[0]))/2
        dof = (nodes[:,:,None]*n+np.arange(n)).reshape(len(nodes),-1)
        return dof, area*element
    ops = list(map(element,triangles))
    if mech:
        fixed = I[-1] if case=='hanger' else I[:,[0,-1]].ravel()
        ports = I[0,4*scale*np.arange(1,11)]
    else:
        fixed = I[:,0] if case == 'heat' else I[[0,-1]].ravel()
        ports = I[np.ix_(scale*np.array([6,12,18]),scale*np.array([6,12,20,26]))].ravel()
    def expand(indices):
        return (n*indices[:,None]+np.arange(n)).ravel()
    free = np.setdiff1d(np.arange(n*len(points)),expand(fixed))
    return nx,ny,ops,free,np.searchsorted(free,expand(ports)),points[ports]


def assemble(case, scale, field):
    nx,ny,ops,free,ports,_ = mesh(case,scale)
    if field.shape != (ny,nx) or field.min() <= 0:
        raise ValueError('Positive material coefficients required')
    matrix = None
    for dof, ke in ops:
        k = len(ke)
        ix = np.repeat(dof,k,axis=1).ravel()
        jx = np.tile(dof,(1,k)).ravel()
        size = (nx+1)*(ny+1)*(k//3)
        M = coo_matrix(((field.ravel()[:,None]*ke.ravel()).ravel(),(ix,jx)),shape=(size,size)).tocsc()
        matrix = M if matrix is None else matrix+M
    K = matrix[free,:][:,free].tocsc()
    return Host(splu(K),ports,len(free),K)


@lru_cache(maxsize=12)
def reference(case, scale):
    nx,ny,*_ = mesh(case,scale)
    host = assemble(case,scale,np.ones((ny,nx)))
    R = host.audit_only()
    np.testing.assert_allclose(R,R.T,rtol=1.e-9,atol=1.e-10)
    return (R+R.T)/2


def designs(case, scale):
    xy = mesh(case,scale)[-1]
    F, cost, names = [], [], []
    if case.startswith('hanger'):
        P = np.array([0.,-1.])
        for left in range(5):
            for right in range(5,10):
                for h in (.5,1.,1.5):
                    arms = xy[[left,right]]-np.array([2.,-h])
                    length = np.linalg.norm(arms,axis=1)
                    unit = arms/length[:,None]
                    tension = np.linalg.solve(unit.T,-P)
                    forces = np.zeros_like(xy)
                    forces[[left,right]] = -tension[:,None]*unit
                    # Two pin-jointed ties with common area and fixed total volume.
                    EA = 10./length.sum()
                    local = np.dot(tension**2,length)/EA
                    F.append(forces.ravel())
                    cost.append(local)
                    names.append((left,right,h))
    else:
        # Two fixed chip powers. Enforce minimum separation in the layout.
        for i,j in combinations(range(len(xy)),2):
            if np.linalg.norm(xy[i]-xy[j]) < .26:
                continue
            for fraction in (.35,.65):
                load = np.zeros(len(xy))
                load[[i,j]] = fraction, 1.-fraction
                F.append(load)
                cost.append(0.)
                names.append((i,j,fraction))
    return np.array(F),np.array(cost),names


def instance(case, seed, scale=1, contrast=.65):
    if case not in ('hanger','hanger_sides','heat','heat_ends'):
        raise ValueError(case)
    nx, ny, *rest = mesh(case,scale)
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(ny,nx))
    smooth = gaussian_filter(noise, scale*(2.5 if case.startswith('hanger') else 3.))
    field = 1.+contrast*np.tanh(smooth/smooth.std())
    host = assemble(case,scale,field)
    R = reference(case,scale)
    F, c, names = designs(case,scale)
    return Menu(F,c,R/(1.+contrast),R/(1.-contrast)),host,names
