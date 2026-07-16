"""Custom FICR-surrogate LightGBM objectives for the pooled turbine model.

Target y = capacity factor (cf) per turbine, clipped to [0, clip].
Residual r = pred - actual (cf units). FICR bands are 6% / 8% of capacity;
in cf units the residual IS the error rate, so bands sit at |r|=0.06, 0.08.

Two surrogate families are provided:

1) SMOOTH-HINGE (dead-zone) -- the workhorse.
   FICR pays a flat reward inside the 6% band and cares progressively less as
   error grows past 8%.  We mirror this with a smooth hinge that is ~0 inside a
   band and grows ~linearly (L1-like) outside it:
       hinge_b(r) = s * softplus((|r|_s - b)/s)   -> (|r|_s - b) for |r|>>b, ->0 inside
   Penalty  P(r) = c6*hinge_{0.06}(r) + c8*hinge_{0.08}(r).
   Between 6-8% only the c6 arm is active (gentle slope); past 8% both arms add
   (steep slope) -- matching FICR's 4->3->0 structure.  This is an epsilon-
   insensitive (SVR-style) loss with a dead-zone = the pay band.  Crucially the
   gradient PERSISTS far from the band (unlike a saturating reward), so it still
   drives the overall magnitude like an L1 fit.
   Actual-weighting: each sample's penalty is scaled by aw=(y_true)^aw_pow so
   high-generation hours dominate, exactly as FICR normalises by actual output.
   Hessian is analytically positive everywhere (floored for stability).

2) SATURATING-REWARD (sigmoid) -- kept for reference; it directly encodes the
   bounded FICR reward but its gradient vanishes away from the band, so it needs
   a strong regression anchor to fix magnitude.
"""
import numpy as np

E_ABS = 0.005
H_FLOOR = 1e-3


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def _hinge(r, b, s):
    """h=s*softplus((|r|_s-b)/s); returns (dh/dr, d2h/dr2). Both smooth, hess>0."""
    ra = np.sqrt(r * r + E_ABS * E_ABS)
    u = (ra - b) / s
    sig = _sig(u)                       # = softplus'(u)
    r_ra = r / ra
    dh = sig * r_ra
    d2h = sig * (1.0 - sig) / s * (r_ra * r_ra) + sig * (E_ABS * E_ABS / ra ** 3)
    return dh, d2h


def _band_sig(r, b, s):
    """Saturating penalty S=sigmoid((|r|_s-b)/s); returns (dS,d2S)."""
    ra = np.sqrt(r * r + E_ABS * E_ABS)
    p = _sig((ra - b) / s)
    pp = p * (1.0 - p)
    r_ra = r / ra
    dS = pp / s * r_ra
    d2S = (1.0 - 2.0 * p) * pp / (s * s) * (r_ra * r_ra) + pp / s * (E_ABS * E_ABS / ra ** 3)
    return dS, d2S


def _pinball(r, alpha, es=0.01, pin_hess=1.0):
    """Smooth pinball for the alpha-quantile, r=pred-actual. pinball=0.5|r|-(a-.5)r.
    grad from smooth-abs |r|_s=sqrt(r^2+es^2); hess constant (GBDT L1 trick)."""
    ra = np.sqrt(r * r + es * es)
    grad = 0.5 * (r / ra) - (alpha - 0.5)
    hess = np.full_like(r, pin_hess)
    return grad, hess


def make_combo_obj(alpha=0.70, beta=1.0, s=0.02, b1=0.06, b2=0.08, c1=0.25, c2=0.75,
                   single=False, aw_pow=1.0, aw_floor=0.0, kind="hinge",
                   pin_es=0.01, pin_hess=1.0, hmin=None):
    """Primary smooth-pinball(alpha) anchor + beta * actual-weighted FICR band term.

    beta=0 reduces to a smooth quantile regression (should track recipe A).
    beta>0 adds the dead-zone FICR sharpening (hinge) or saturating reward (sig).
    """
    band = _hinge if kind == "hinge" else _band_sig
    hf = H_FLOOR if hmin is None else hmin
    if single:
        b2 = b1; c1, c2 = 1.0, 0.0

    def obj(y_true, y_pred):
        r = y_pred - y_true
        pg, ph = _pinball(r, alpha, pin_es, pin_hess)
        grad = pg; hess = ph
        if beta != 0.0:
            aw = np.power(np.clip(y_true, 0.0, None) + aw_floor, aw_pow)
            d1g, d1h = band(r, b1, s)
            if c2 != 0.0:
                d2g, d2h = band(r, b2, s)
            else:
                d2g = d2h = 0.0
            grad = grad + beta * aw * (c1 * d1g + c2 * d2g)
            hess = hess + beta * aw * (c1 * d1h + c2 * d2h)
        hess = np.maximum(hess, hf)
        return grad, hess
    return obj


def make_ficr_obj(kind="hinge", s=0.02, b1=0.06, b2=0.08, c1=0.25, c2=0.75,
                  single=False, aw_pow=1.0, aw_floor=0.0, lam=0.0,
                  huber_delta=0.10):
    """objective(y_true,y_pred)->(grad,hess) for LGBMRegressor(objective=...).

    kind    'hinge' (dead-zone, default) or 'sig' (saturating reward).
    s       band transition / softness width (cf units).
    b1,b2   band edges; c1,c2 their penalty weights.
    single  penalise only the 6% band (weight 1.0).
    aw_pow  actual-weight exponent: aw=(y_true+aw_floor)^aw_pow.
    lam     weight of pseudo-Huber anchor (needed for kind='sig'; optional hinge).
    """
    band = _hinge if kind == "hinge" else _band_sig
    if single:
        b2 = b1; c1, c2 = 1.0, 0.0

    def obj(y_true, y_pred):
        r = y_pred - y_true
        aw = np.power(np.clip(y_true, 0.0, None) + aw_floor, aw_pow)
        d1g, d1h = band(r, b1, s)
        if c2 != 0.0:
            d2g, d2h = band(r, b2, s)
        else:
            d2g = d2h = 0.0
        dP = c1 * d1g + c2 * d2g
        d2P = c1 * d1h + c2 * d2h
        grad = aw * dP
        hess = aw * d2P
        if lam != 0.0:
            d = huber_delta
            q = np.sqrt(1.0 + (r / d) ** 2)
            grad = grad + lam * (r / q)
            hess = hess + lam * (1.0 / q ** 3)
        hess = np.maximum(hess, H_FLOOR)
        return grad, hess
    return obj
