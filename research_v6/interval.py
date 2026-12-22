"""Verify a proposed switch on an entire arc of possible gauge angles."""
import numpy as np
from research_v5.value import gain


def extreme(m, s_lo, s_hi, c, b, upper):
    """Bound integral_{0..b} Phi((min(t,c)-m)/s) dt for an interval of s."""
    split = np.where(c < m, b, np.clip(m, 0., b))
    left, right = (s_hi, s_lo) if upper else (s_lo, s_hi)
    return gain(m, left, c, split)+gain(m, right, c, b)-gain(m, right, c, split)


def enclosure(m, v, cross, cap, b, mean, factor, measured, angle, radius):
    """Each row is one reading & one successor. factor @ factor.T is gauge covariance."""
    w = np.array([np.cos(angle), np.sin(angle)])
    delta = 2*np.sin(radius/2)
    dw = delta*np.linalg.norm(factor, 2)
    s = np.linalg.norm(w@factor)
    s0, s1 = max(np.linalg.svd(factor, compute_uv=False)[-1], s-dw), s+dw
    t = measured-w@mean
    dt = delta*np.linalg.norm(mean, axis=0)
    r = cross@w
    dr = delta*np.linalg.norm(cross, axis=1)
    mid = r*t
    half = np.abs(t)*dr+np.abs(r)*dt+dr*dt
    lo, hi = mid-half, mid+half
    mu0 = m+np.minimum(lo/s0**2, lo/s1**2)
    mu1 = m+np.maximum(hi/s0**2, hi/s1**2)
    lower = v-((abs(r)+dr)/s0)**2
    upper = v-(np.maximum(abs(r)-dr, 0.)/s1)**2
    sd0, sd1 = np.sqrt(np.maximum(0., lower)), np.sqrt(np.maximum(0., upper))
    low = extreme(mu1, sd0, sd1, cap, b, False)
    high = extreme(mu0, sd0, sd1, cap, b, True)
    # Avoid certifying any cell using a numerical SD floor.
    return np.where(lower > 1e-20, low, 0.), np.where(lower > 1e-20, high, b)


def continuous(p, proposal, m, v, D, cap, b, mean, factor, measured, theta,
               radius=np.pi/12, depth=7):
    """Bisect ambiguous cells. Unresolved comparisons default to the ordinary action."""
    ok = (p != proposal)
    cross = D@factor.T

    def visit(indices, angle, half, steps):
        idx = indices[ok[indices]]
        if not len(idx):
            return
        def limits(policy):
            y = policy[idx]
            return enclosure(m[idx, y], v[y], cross[y], cap[y], b[idx], mean[:, idx],
                             factor, measured[idx], angle, half)
        lo, hi = limits(proposal)
        ref_lo, ref_hi = limits(p)
        # Only accept switches with a positive margin in every cell.
        ok[idx[hi < ref_lo]] = False
        unresolved = idx[(lo <= ref_hi+1.e-11) & ok[idx]]
        if not steps:
            ok[unresolved] = False
        elif len(unresolved):
            visit(unresolved, angle-half/2, half/2, steps-1)
            visit(unresolved, angle+half/2, half/2, steps-1)
    visit(np.flatnonzero(ok), theta, radius, depth)
    return np.where(ok, proposal, p)
