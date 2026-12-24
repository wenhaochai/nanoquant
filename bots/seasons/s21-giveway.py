"""v137: Tapered Deep Trench (44 lvl) + Zero Long Lean + Merton Strong Short Lean + CRRA sigma."""
from __future__ import annotations
from collections import deque
import math
import random
from operator import mul as _MUL, gt as _GT
import numpy as np
from scipy.special import erf as _ERF
from scipy.linalg.lapack import dposv as _POSV

_EXP = math.exp
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_GL_X = np.array([0.3225476896193923, 1.7457611011583465, 4.536620296921128, 9.395070912301133], dtype=np.float64)
_GL_W = np.array([0.6031541043416336, 0.3574186924377997, 0.0388879085150054, 0.0005392947055613], dtype=np.float64)
_GL_W_M = _GL_W * _INV_SQRT2PI
_R2 = math.sqrt(2.0)
# rows of the state: mu_F, mu_L, pFF, pFL, pLL, s^2, ones. For m edges one product gives, at the 4 nodes: edge - mu (m times), 2 var (4 times), cF, cF, cL, cL
def _basis(m):
    b = np.zeros((4 * m + 32, 7), dtype=np.float64)
    for e in range(m):
        b[4 * e:4 * e + 4, 0] = -1.0; b[4 * e:4 * e + 4, 1] = -_GL_X
    for k in range(4):
        r = 4 * m + 4 * k
        b[r:r + 4, 2] = 2.0; b[r:r + 4, 3] = 4.0 * _GL_X; b[r:r + 4, 4] = 2.0 * _GL_X * _GL_X; b[r:r + 4, 5] = 2.0
        r += 16
        if k < 2: b[r:r + 4, 2] = 1.0; b[r:r + 4, 3] = _GL_X
        else: b[r:r + 4, 3] = 1.0; b[r:r + 4, 4] = _GL_X
    return b
# node sums: probability (9 times), d1 d1 d2 d2, d1 d2 dFF dFL dLL; the last column is the constant part of the probability
def _nodes(eps):
    n = np.zeros((18, 25), dtype=np.float64); om = 1.0 - eps
    n[0:9, 0:4] = om * _GL_W
    for r, k in zip(range(9, 18), (1, 1, 2, 2, 1, 2, 3, 4, 5)):
        n[r, 4 * k:4 * k + 4] = -om * (_R2 if k < 3 else 2.0 * _R2) * _GL_W_M
    return n, n[0:9, 24], om, 0.5 * eps
_DOT = np.dot; _NMUL = np.multiply; _NADD = np.add; _NSUB = np.subtract; _NSQRT = np.sqrt; _NEXP = np.exp; _NREC = np.reciprocal; _NNEG = np.negative
_SCALES = (3, 12, 50, 200, 800)
_INV_SQRT_SCALES = tuple(1.0 / math.sqrt(h) for h in _SCALES)
_INV_SCALES = tuple(1.0 / h for h in _SCALES)
_SHORT_ALPHA = 0.50
_WEIGHT = 0.67
_TOP = 10
_KEEP = math.exp(-12.0)      # models below this share of the best one are dropped


def _log_pts(lo: float, hi: float, n: int):
    llo, lhi = math.log(lo), math.log(hi)
    return [math.exp(llo + (i + 0.5) / n * (lhi - llo)) for i in range(n)]


def _rival_side(px, qt, lv, whole=False):
    """Best rival price and size, and the depth curve, own lots taken off. Stops at 180 lots."""
    total = 0
    p0 = None
    q0 = 0
    o0 = o1 = o2 = 0.0
    i = 0
    last = 0
    for p, q in zip(px, qt):
        q -= lv[p]
        if q <= 0:
            continue
        if p0 is None:
            p0 = p; q0 = q
        last = p
        total += q
        if total >= 10:
            d = p - p0
            v = 7.0 if d > 7 else (-7.0 if d < -7 else float(d))
            if i == 0:
                o0 = v; i = 1
            if i == 1 and total >= 36:
                o1 = v; i = 2
            if i == 2 and total >= 90:
                o2 = v; i = 3
            if i == 3 and total >= 180:
                return p0, q0, o0, o1, o2, v
    if not whole:
        return None
    if p0 is None:
        return None, 0, 0.0, 0.0, 0.0, 0.0
    dlast = last - p0
    val = 7.0 if dlast > 7 else (-7.0 if dlast < -7 else float(dlast))
    if i == 0:
        return p0, q0, val, val, val, val
    if i == 1:
        return p0, q0, o0, val, val, val
    if i == 2:
        return p0, q0, o0, o1, val, val
    return p0, q0, o0, o1, o2, val


_PRIOR_G = (4775.3, 2620.8, 394.19, 46.585, -73.105, 199.51, 85.441, 167.7, -16.358, 281.34, 299.3, 646, 8687.3, 1607.1, 6346.9, 486.42, 816.08, 1504, 6937.8, 525.11, -51.868, 2057.3, 4076.2, 1221.3, -15.174, -46.722, 296.11, 158.01, 849.37, -1.6655, 576.98, 717.44, 286.01, 4832.2, 1091.2, 3514.1, 312.29, 350.65, 1041.3, 3988.6, 414.97, -48.746, 1212.5, 4518.4, -143.8, -183.85, 108.03, 149.35, 3790.3, -886.36, 2300.7, 2620.4, 279.05, 715.46, 1046.2, 392.53, -135.25, 615.48, 1114.7, 460.67, 1194.8, -374.29, 113.18, 592.42, 468.33, 306.04, 94.526, 5.971, 373.29, -12.981, -91.929, -7.5344, 90.325, 19.05, 29.251, -5.1644, -73.009, -9.0938, 98.163, -33.923, 338.99, 10.676, 1940.3, 1409.6, 394.61, 152.17, 1115.2, -16.778, -182.15, -4.957, -111.72, -3.9842, -88.855, -107.48, -214.78, -63.263, 10.446, -128.48, 746.85, -93.134, 4554.8, 1370.5, 412.86, 1651.9, 24.068, -81.997, -37.778, 446.92, 139.26, 331.98, -112.59, -452.33, -14.946, 502.05, -254.07, 844.62, 56.025, 3272.6, 321.04, 1316.2, -16.808, -49.144, -117.64, 221.43, 74.667, 177.83, 26.208, -481.41, -11.677, 201.08, -284.19, 522.8, 55.802, 4775.3, -40.04, 2944.6, 2390.8, 642.37, 81.536, 1074.8, -53.34, -132.82, 1464.4, 1361.1, 389.44, 1859.8, 8.2175, -23.538, 5847, -60.761, -565.93, 66.777, -49.085, -34.418, -17.66, -78.897, -215.04, 38.838, 141.94, -92.331, 2001.8, -52.409, 3255, 2600.6, 1099.3, 113.1, 1117.5, -88.567, -282.7, 2513.8, 1969.8, 503.59, 2900.3, -36.147, -70.605, 2733.6, 479.31, 461.04, 1088.9, 181.6, -236.77, 1106.4, 1630.4, 394.35, 1923.3, -258.88, 3.5966, 2584.8, 625.59, 273.62, 378.93, -2630, 3524.6, 675.56, 962.12, 2093, -13.185, -1129.6, 17461, 3209.7, 10762, 987.9, 223.78, 2328.8, 12800, 178.57, -96.51, 3978.3, 1048.9, 1903, 114.33, 439.31, 1025, 2418.3, 801.94, -23.552, 697.65, 11340, 897.22, -211.2, 2355.7, 9247.1, -138.26, -68.312, 2864.8, 5311.6, -1582.7, 223.17, 744.04, -642.52, -1.0942, 2896.5, 7960.9, 1087, 1277.2, 4814.9, -134.35, -590.46, 3003.4, 2171.4, 2163.2, -29.847, 670.44, 11547, 826.05, 17.966, 3268.3, 4231.1, -72.635, -190.29, 982.43, -27.129, 2896.5)
_W_STAT = np.array((0.12557, -0.016096, 0.055978, -0.17252, 0.017162, -0.062388, -0.013382, -0.043376, 0.084782, -0.17984, -0.014121, -0.10023, 0.10933, 0.62712, 0.089296, 0.085819, 0.11516, -0.24415, 0.11178, 0.20882, 0.25303, 0.28446), dtype=np.float64)


class Bot:
    def __init__(self, **kwargs):
        self.ready = False
        self.part = 0.0
        self.impact, self.speed = 1.65, 1.5
        self.still = self.jumps = self.danger = 0.0

    def _init_all(self, api) -> None:
        self.fc = float(api.fv0); self.fd = 1; self.fn = 0; self.fs = 0
        self.cx = [0.0] * 23; self.cxx = 0.0; self.cxy = 0.0; self.cs = 0.7
        self.fg = 1.0; self.fr = 0; self.fw = 0; self.fz = 0; self.foff = 0; self.fnext = 0; self.fgap = 3000; self.coast = 0; self.o_push = 0; self.idle = 0; self.dice = random.Random(); self.wait = self.dice.randint(6, 30); self.cost90 = 5.0; self.flow_side = 0
        self.ro = self.e_o2 = self.e_o8 = self.e_d2 = self.e_d8 = 0.0; self.h_m = []; self.h_c = []
        self.pmin = int(api.price_min)
        self.pmax = int(api.price_max)
        self.qmax = int(api.qty_max)
        self.max_ops = int(api.max_ops)
        self.max_agg = int(api.max_aggressive_lots)
        self.bust_level = float(api.bust_level)
        self.npc_max = int(api.npc_max_lots)
        self.max_open = 98

        fv0 = float(api.fv0)
        self.mid = fv0
        self.fast = fv0
        self.slow = fv0
        self.sm = fv0
        self.med = fv0
        self.sp = 5.0
        self.gap_s = 0.0
        self.one_sided = False
        self.held = 0.0
        self.short_held = 0.0
        self.stale = {}
        self.own = {}
        self.lvb = [0] * (self.pmax + 1)      # own lots by price
        self.lva = [0] * (self.pmax + 1)
        self.fst = set(); self.sent = []; self.top_a = self.pmax; self.top_b = self.pmin
        self.n_cancel = 0
        self.prior_b = self.prior_a = None
        self.hist = []; self.hiz = []

        self.coeffs = [0.5, 0.16, 0.0, 0.65, 0.0]
        self.prior = np.diag([8800.0, 19200.0, 10400.0, 1400.0, 11600.0])
        self.xx = np.zeros((5, 5), dtype=np.float64)
        self.xy = np.zeros(5, dtype=np.float64)
        self.prhs = self.prior @ np.array(self.coeffs, dtype=np.float64)

        self.mid_r = fv0
        self.mids = [fv0] * 5
        self.signs = [0.0] * 5
        self.oldpos = 0
        self.prev_s = 0
        self.prev_dmid = 0.0
        self.prev_imb1 = 0.0

        prior = np.zeros(15, dtype=np.float64)
        prior[:7] = (1.15, 0.12, -0.24, 0.25, 0.15, 0.15, 0.05)
        self.w_fix = np.array((0.049791, -0.0046611, 0.12422, -0.040076, -0.031043, -0.018466, 0.01884, -0.072537, 0.049324, -0.062912, -0.27598, 0.22477, 0.10479, 0.82202, 0.01643, 0.10521, -0.11235, -0.11297, 0.075673, 0.10216, 0.22634, 0.22605), dtype=np.float64)
        self.w_sh = self.w_fix.copy()
        self.w_sh[:15] += 0.1904 * prior
        self.w_sh_list = self.w_sh.tolist()

        # Adapt all coefficients from the initial forecast as a ridge prior
        self.ac = np.diag([400.] * 11 + [150.] * 11)
        self.cc = self.ac @ self.w_sh
        # fitted on days among strangers: fixed part + share of the online ridge
        self.w_mix = np.array((-0.11849, 0.025979, 0.051289, 0.075304, 0.020794, 0.016013, 7.9556e-05, -0.055574, 0.06497, 0.31023, -0.34212, 0.32662, 0.019128, 0.081646, 0.0099529, 0.30367, -0.017732, 0.056499, 0.083891, -0.040691, -0.18641, -0.0097362), dtype=np.float64)
        self.w_sh = self.w_mix + 0.8417 * self.w_sh
        self.w_sh_list = self.w_sh.tolist()
        self.ac0 = self.ac * .008
        self.w_p0 = np.array((0.068245, 0.047888, -0.011643, 0.067868, 0.08635, 0.02164, 0.024039, 0.026706, 0.047544, 0.12356, -0.63671, 0.058153, 0.10024, 0.97734, 0.0195, 0.046839, 0.0082761, 0.077883, 0.12332, -0.019552, 0.078233, 0.094309), dtype=np.float64); self.w_p = self.w_p0.copy()
        g0 = np.zeros((22, 22)); g0[np.triu_indices(22)] = _PRIOR_G
        self.a0 = g0 + np.triu(g0, 1).T; self.a_xx = np.zeros((22, 22)); self.b_xe = np.zeros(22); self.p_y = []
        self.w_sh_list = (0.5 * (self.w_sh + self.w_p)).tolist()
        self.cc0 = self.cc * .008
        self.far_y = []
        self.sh_u = [None] * 23
        self.sh_m = [0.0] * 23
        self.predicted = [0.0] * 23
        self.mae = 1.8
        self.sh_len = 0
        self.sh_head = 0
        self.u_list = []
        self.y_list = []

        self.g_mid = fv0; self.g_v = 0.7; self.g_8 = 0.6; self.g_last = fv0
        self.prev_ioc_b = 0.5
        self.prev_ioc_a = 0.5
        self.prev_spec_b = None
        self.prev_spec_a = None

        sigmas = _log_pts(api.sigma_range[0], api.sigma_range[1], 3)
        ss = _log_pts(api.s_range[0], api.s_range[1], 3)
        bs = _log_pts(api.b_range[0], api.b_range[1], 2)
        Ds = _log_pts(api.D_range[0], api.D_range[1], 2)
        grid = [(sg, s_, b_, D_) for sg in sigmas for s_ in ss for b_ in bs for D_ in Ds]
        grid.extend((sg, s_, api.b_range[1], api.D_range[0]) for sg in sigmas for s_ in ss)
        K = len(grid)
        self.K = K
        m_sig2 = np.array([g[0] * g[0] for g in grid], dtype=np.float64)
        m_s = np.array([g[1] for g in grid], dtype=np.float64)
        m_b = np.array([g[2] for g in grid], dtype=np.float64)
        m_D = np.array([g[3] for g in grid], dtype=np.float64)
        m_rho = 1.0 - 2.0 / m_D
        m_rho2 = m_rho * m_rho
        self.g_c = np.array([m_sig2, m_b * m_b, m_D * m_sig2, np.log(m_s)])
        self.g_dec = np.ones((7, K), dtype=np.float64)
        self.g_dec[1] = m_rho; self.g_dec[3] = m_rho; self.g_dec[4] = m_rho2
        self.g_add = np.zeros((7, K), dtype=np.float64)
        self.g_add[2] = m_sig2; self.g_add[4] = (m_b * m_b) * (1.0 - m_rho2)
        self.g_st = np.zeros((7, K), dtype=np.float64)
        self.g_st[6] = 1.0
        self.g_st[0] = fv0; self.g_st[2] = 1e-4; self.g_st[4] = m_b * m_b; self.g_st[5] = m_s * m_s
        self.g_w = np.full(K, 1.0 / K)
        self.var_between = 0.0
        self.last_cash = api.cash; self.last_pos = api.position
        self.may_self = False
        self.lob = {}; self.loa = {}
        self._alloc_gl_bufs(K)

        qbar0 = math.sqrt(api.qbar_range[0] * api.qbar_range[1])
        self.qbar_min = float(api.qbar_range[0])
        self.qbar_max = float(api.qbar_range[1])
        self.q_n = 4.0
        self.q_s = 4.0 * max(qbar0 - 0.5, 1.0)
        self.qbar_hat = qbar0
        self.F_hat = fv0
        self.prev_F_hat = fv0
        self.f_ema4 = fv0
        self.f_ema12 = fv0
        self.L_hat = 0.0
        self.l_ema12 = 0.0
        self.var_F = 100.0
        self.sig2_hat = 0.5
        self.b2_hat = 300.0
        self.Dsig2_hat = 225.0
        self.ls_hat = 3.4539
        self.merit = 0.0
        s2 = self.sig2_hat; rt = math.sqrt(s2)
        sg = rt / 0.70710678
        if sg < 0.80: sg = 0.80
        elif sg > 1.30: sg = 1.30
        vr = 2.0 * s2
        if vr < 1.0: vr = 1.0
        elif vr > 1.85: vr = 1.85
        sv = 1.0 + 1.5 * (s2 - 0.50) if s2 > 0.50 else 1.0
        if sv > 1.8: sv = 1.8
        sp = s2
        if sp < 0.25: sp = 0.25
        elif sp > 1.0: sp = 1.0
        br = max(self.b2_hat, 1.0) / 300.0
        self.slw = (rt, sg, math.sqrt(max(s2, 0.1) / 0.46), vr, max(0.65, min(1.45, br ** 0.30)), 0.4200 * max(0.45, min(1.5, br ** -0.35)) / math.sqrt(sp), sv)

        self.aux = deque()
        self.xx_aux = 15000.0
        self.xy_aux = 0.0
        self.ready = True

    def _alloc_gl_bufs(self, K: int) -> None:
        st = self.g_st
        self.g_mf = st[0]; self.g_pff = st[2]; self.g_pfl = st[3]; self.g_pll = st[4]
        r = np.ones((25, K), dtype=np.float64)          # node values: probability, 2 first, 3 second moments, ones
        h = r[0:24].reshape(6, 4 * K)
        d = np.empty((18, K), dtype=np.float64)
        xx = np.empty((3, K), dtype=np.float64)
        self.g_b = [None]
        self.g_nod = (_nodes(0.0001), _nodes(0.01))
        self.g_wgt = [np.zeros((6, 3 * max(i & 3, 1)), dtype=np.float64) for i in range(12)]      # index 4 * (kind of observation + 1) + m
        self.g_key = [None] * 12
        for m in (1, 2, 3):
            g = np.empty((4 * m + 32, K), dtype=np.float64)
            x = np.empty((3 * m, 4 * K), dtype=np.float64); f = x.reshape(12 * m, K)
            t = g[4 * m + 16:4 * m + 32]
            bas = _basis(m)
            self.g_b.append((bas, [bas[4 * e:4 * e + 4, 6] for e in range(m)], g, g[0:4 * m], g[4 * m:4 * m + 16], g[4 * m:8 * m], t, f[0:4 * m], f[4 * m:8 * m], f[8 * m:12 * m], x,
                             h, r[4:12], r[12:24], t[4:12], t[0:12], t[4:16], r, d, d[0:9], d[9:18], d[0], d[9:12], d[10:13], d[13:18], xx, st[0:5], st[2:5]))

    def _prune_gl_models(self) -> None:
        mask = self.g_w >= float(self.g_w.max()) * _KEEP
        k_new = int(mask.sum())
        if 1 <= k_new < self.K:
            self.g_st = np.ascontiguousarray(self.g_st[:, mask])
            self.g_dec = np.ascontiguousarray(self.g_dec[:, mask])
            self.g_add = np.ascontiguousarray(self.g_add[:, mask])
            self.g_c = np.ascontiguousarray(self.g_c[:, mask])
            self.g_w = np.ascontiguousarray(self.g_w[mask])
            self.g_w /= self.g_w.sum()
            self.K = k_new
            self._alloc_gl_bufs(k_new)

    def _slow_bank(self, t) -> None:
        """clamps, scaling of the model weights and the slow parameters: every 8th step"""
        pff = self.g_pff; pll = self.g_pll; pfl = self.g_pfl
        np.maximum(pff, 1e-4, out=pff)
        np.maximum(pll, 1e-4, out=pll)
        lim = _NMUL(pff, pll); _NSQRT(lim, out=lim); lim *= 0.999
        np.minimum(pfl, lim, out=pfl)
        _NNEG(lim, out=lim)
        np.maximum(pfl, lim, out=pfl)
        w = self.g_w
        w *= 1.0 / float(_DOT(self.g_st[6], w))
        if t >= 400 and (t & 255) == 0 and self.K > 1:
            self._prune_gl_models()
            w = self.g_w
        df = self.g_mf - _DOT(self.g_mf, w)
        self.var_between = float(_DOT(w, df * df))
        self.sig2_hat, self.b2_hat, self.Dsig2_hat, self.ls_hat = _DOT(self.g_c, w).tolist()
        self.merit = math.log(self.qbar_hat / 10.0) + 1.1 * math.log(self.b2_hat / 300.0 / self.sig2_hat * 0.5) - 1.5 * (self.ls_hat - 3.4539)
        s2 = self.sig2_hat; rt = math.sqrt(s2)
        sg = rt / 0.70710678
        if sg < 0.80: sg = 0.80
        elif sg > 1.30: sg = 1.30
        vr = 2.0 * s2
        if vr < 1.0: vr = 1.0
        elif vr > 1.85: vr = 1.85
        sv = 1.0 + 1.5 * (s2 - 0.50) if s2 > 0.50 else 1.0
        if sv > 1.8: sv = 1.8
        sp = s2
        if sp < 0.25: sp = 0.25
        elif sp > 1.0: sp = 1.0
        br = max(self.b2_hat, 1.0) / 300.0
        self.slw = (rt, sg, math.sqrt(max(s2, 0.1) / 0.46), vr, max(0.65, min(1.45, br ** 0.30)), 0.4200 * max(0.45, min(1.5, br ** -0.35)) / math.sqrt(sp), sv)

    @staticmethod
    def _drop(oid, own, lv, lo, p) -> None:
        del own[oid]
        d = lo[p]
        q = d.pop(oid)
        if d: lv[p] -= q
        else: del lo[p]; lv[p] = 0

    def _frac_passive(self, d: int, p: int) -> float:
        spec = self.prev_spec_b if d == 1 else self.prev_spec_a
        if spec is None:
            return 0.5
        first, cap_l, qty, other, cap_s, lot = spec
        if p < self.pmin or p > self.pmax:
            return 0.5
        long_sz = 0
        jl = (first - p) if d == 1 else (p - first)
        if 0 <= jl < 44:
            rem = cap_l - jl * qty
            if rem > 0:
                long_sz = round((qty if rem > qty else rem) * _WEIGHT)
        short_sz = 0
        js = (other - p) if d == 1 else (p - other)
        if 0 <= js < 20:
            rem = cap_s - js * lot
            if rem > 0:
                short_sz = round((lot if rem > lot else rem) * _WEIGHT)
        tot = long_sz + short_sz
        if tot == 0:
            return 0.5
        return short_sz / tot if short_sz > 0 else 0.0

    def _update_gl_bank(self, t, best_bid, best_ask, tr_side, tr_px, tr_qty, mine_tr) -> None:
        n_tr = len(tr_side)
        start_idx = 0
        if n_tr > 0 and mine_tr is not None:
            agg = [(d, p, q) for d, p, q, a, _o in mine_tr if a]
            if agg:
                n_my_agg = len(agg)
                j = 0
                for i in range(n_tr):
                    if (tr_side[i], tr_px[i], tr_qty[i]) == agg[j]:
                        j += 1
                        start_idx = i + 1
                        if j == n_my_agg:
                            break

        obs_type = 0
        p1 = float(best_bid) if best_bid is not None else None
        p2 = float(best_ask) if best_ask is not None else None
        total_qty = 0
        is_exact = False
        if n_tr > start_idx:
            last_side = tr_side[n_tr - 1]
            last_px = tr_px[n_tr - 1]
            total_qty = tr_qty[n_tr - 1]
            idx = n_tr - 1
            npc_max = self.npc_max
            while idx > start_idx:
                if tr_side[idx - 1] != last_side:
                    break
                p_px = tr_px[idx - 1]
                c_px = tr_px[idx]
                if (last_side == 1 and p_px > c_px) or (last_side == -1 and p_px < c_px):
                    break
                nq = total_qty + tr_qty[idx - 1]
                if nq > npc_max:
                    break
                total_qty = nq
                idx -= 1
            if last_side == 1:
                if best_ask is not None and best_ask < last_px:
                    obs_type = 0
                    p1 = float(best_bid) if best_bid is not None else None
                    p2 = float(best_ask)
                    total_qty = 0
                elif total_qty >= npc_max:
                    obs_type, p1, p2 = 1, float(last_px), None
                elif best_ask is not None and best_ask == last_px:
                    obs_type, p1, p2, is_exact = 1, float(last_px), None, True
                else:
                    obs_type, p1, p2 = 1, float(last_px), (float(best_ask) if best_ask is not None else None)
            else:
                if best_bid is not None and best_bid > last_px:
                    obs_type = 0
                    p1 = float(best_bid)
                    p2 = float(best_ask) if best_ask is not None else None
                    total_qty = 0
                elif total_qty >= npc_max:
                    obs_type, p1, p2 = -1, float(last_px), None
                elif best_bid is not None and best_bid == last_px:
                    obs_type, p1, p2, is_exact = -1, float(last_px), None, True
                else:
                    obs_type, p1, p2 = -1, float(last_px), (float(best_bid) if best_bid is not None else None)

        st = self.g_st
        st *= self.g_dec
        st += self.g_add

        if obs_type != 0 or ((p1 is not None or p2 is not None) and (p1 is None or p2 is None or p1 < p2)):
            # probability of the observation = c0 + sum(w_e * Phi(edge_e))
            if obs_type == 0:
                if p1 is None:
                    c0 = 0.0; edges = (p2,); wts = (1.0,)
                elif p2 is None:
                    c0 = 1.0; edges = (p1,); wts = (-1.0,)
                else:
                    c0 = 0.0; edges = (p1, p2); wts = (-1.0, 1.0)
            else:
                window = p2 is not None and best_bid is not None and best_ask is not None
                if obs_type == 1:
                    c0 = 1.0
                    r_hat = _EXP(-1.0 / (self.qbar_hat if self.qbar_hat > 1.5 else 1.5)) if (p2 is not None and p2 > p1) else 0.0
                    if window:
                        c0 -= r_hat; edges = (p1, best_ask, best_bid); wts = (-1.0, r_hat + 1.0, -1.0)
                    elif r_hat:
                        c0 -= r_hat; edges = (p1, p2); wts = (-1.0, r_hat)
                    else:
                        edges = (p1,); wts = (-1.0,)
                else:
                    c0 = 0.0
                    r_hat = _EXP(-1.0 / (self.qbar_hat if self.qbar_hat > 1.5 else 1.5)) if (p2 is not None and p2 < p1) else 0.0
                    if window:
                        edges = (p1, best_bid, best_ask); wts = (1.0, -r_hat - 1.0, 1.0)
                    elif r_hat:
                        edges = (p1, p2); wts = (1.0, -r_hat)
                    else:
                        edges = (p1,); wts = (1.0,)
            m = len(edges)
            bas, edg, g, u, v16, vm, tt, cdf, ph, z, x, h, h12, h36, t12, t03, t14, r, d, z9, d9, Z, p3, q3, d5, xx, st5, st25 = self.g_b[m]
            for v, e in zip(edg, edges): v.fill(e)
            k = 4 * obs_type + 4 + m
            W = self.g_wgt[k]
            if self.g_key[k] != wts:
                self.g_key[k] = wts
                W[0, 0:m] = wts; W[0, 0:m] *= 0.5
                W[1:3, m:2 * m] = wts; W[3:6, 2 * m:3 * m] = wts
            nod, con, om, he = self.g_nod[0 if obs_type == 0 else 1]
            con.fill(om * (c0 + 0.5 * sum(wts)) + he)
            _DOT(bas, st, out=g)
            _NREC(v16, out=v16); _NSQRT(v16, out=v16)
            u *= vm
            tt *= v16
            _ERF(u, out=cdf)
            _NMUL(u, u, out=ph); _NNEG(ph, out=ph); _NEXP(ph, out=ph)
            _NMUL(u, ph, out=z)
            _DOT(W, x, out=h)
            h12 *= t12
            h36 *= t03
            h36 *= t14
            _DOT(nod, r, out=d)
            self.g_w *= Z
            _NREC(z9, out=z9)
            d9 *= z9
            _NMUL(p3, q3, out=xx)
            st5 += d5
            st25 -= xx

        if (t & 7) == 0:
            self._slow_bank(t)
            st = self.g_st
        fh, lh, pv, _a, _b, _c, sw = _DOT(st, self.g_w).tolist()
        sw = 1.0 / sw
        self.F_hat = fh * sw
        self.L_hat = lh * sw
        self.var_F = pv * sw + self.var_between

        if is_exact and total_qty > 0:
            self.q_n += 1.0
            self.q_s += (total_qty - 0.5) if total_qty > 1.0 else 0.5
            qh = self.q_s / self.q_n
            if qh < self.qbar_min: qh = self.qbar_min
            elif qh > self.qbar_max: qh = self.qbar_max
            self.qbar_hat = qh

    def on_step(self, api):
        t = int(api.step)
        if t == 1:
            self._init_all(api)
            return []
        if not self.ready:
            self._init_all(api)

        bk_bp, bk_bq, _n1, bk_ap, bk_aq, _n2 = api.book()
        bk_bp = bk_bp[:_TOP].tolist(); bk_bq = bk_bq[:_TOP].tolist(); bk_ap = bk_ap[:_TOP].tolist(); bk_aq = bk_aq[:_TOP].tolist()
        best_bid = bk_bp[0] if bk_bp else None
        best_ask = bk_ap[0] if bk_ap else None
        _st, tr_px, tr_qty, tr_side = api.new_trades()
        tr_side = tr_side.tolist()
        tr_px = tr_px.tolist()
        tr_qty = tr_qty.tolist()
        cash = api.cash
        pos_now = api.position
        n_my_tr = 0
        mine_tr = None
        # with cash and position unchanged only a buy and a sell of the same value can have happened: at least two trades
        if cash != self.last_cash or pos_now != self.last_pos or (len(tr_px) > 1 and (self.fs or self.may_self or (1 in tr_side and -1 in tr_side))):
            self.last_cash = cash; self.last_pos = pos_now
            _st, mt_p, mt_q, mt_d, mt_a, mt_o = api.new_my_trades()
            n_my_tr = len(mt_p)
            if n_my_tr:
                mine_tr = list(zip(mt_d.tolist(), mt_p.tolist(), mt_q.tolist(), mt_a.tolist(), mt_o.tolist()))

        # own resting orders, followed from results, fills and notices; read in full every 128 steps
        own = self.own; lvb = self.lvb; lva = self.lva; lob = self.lob; loa = self.loa
        fresh = (t & 511) == 0 or api.last_fault or api.last_truncated
        if not fresh:
            sent = self.sent; n0 = self.n_cancel; doubt = []
            if len(sent) > n0:
                hit = {r[4] for r in mine_tr if not r[3]} if n_my_tr else ()
                res = api.last_results()
                for op, oid, rest in zip(sent[n0:], res[3][n0:].tolist(), res[6][n0:].tolist()):
                    if rest > 0:
                        kind = op[0]
                        p = op[1]
                        if kind == 'buy':
                            own[oid] = (1, p)
                            if p in lob: lob[p][oid] = rest; lvb[p] += rest
                            else: lob[p] = {oid: rest}; lvb[p] = rest
                        elif kind == 'sell':
                            own[oid] = (-1, p)
                            if p in loa: loa[p][oid] = rest; lva[p] += rest
                            else: loa[p] = {oid: rest}; lva[p] = rest
                        else:
                            o = own.get(oid)
                            if o is None:
                                fresh = True
                                break
                            if oid in hit:
                                doubt.append(oid)
                                continue
                            p = o[1]
                            if o[0] == 1: lv = lvb; lo = lob[p]
                            else: lv = lva; lo = loa[p]
                            lv[p] += rest - lo[oid]
                            lo[oid] = rest
            if n_my_tr and not fresh:
                for d, p, q, a, oid in mine_tr:
                    if not a and oid in own and oid not in doubt:
                        if d == 1: lv = lvb; lo = lob
                        else: lv = lva; lo = loa
                        q0 = lo[p][oid]
                        if q0 > q: lo[p][oid] = q0 - q; lv[p] -= q
                        else: self._drop(oid, own, lv, lo, p)
            if doubt and not fresh:
                m_all = api.my_orders()
                ids = m_all[0].tolist()
                for oid in doubt:
                    d, p = own[oid]
                    if d == 1: lv = lvb; lo = lob
                    else: lv = lva; lo = loa
                    if oid in ids:
                        q = int(m_all[4][ids.index(oid)]); lv[p] += q - lo[p][oid]; lo[p][oid] = q
                    else: self._drop(oid, own, lv, lo, p)
            if self.may_self and not fresh:
                for oid in api.new_notices()[1].tolist():
                    o = own.get(oid)
                    if o is not None:
                        if o[0] == 1: self._drop(oid, own, lvb, lob, o[1])
                        else: self._drop(oid, own, lva, loa, o[1])
        if fresh:
            m_all = api.my_orders()
            own = {}; lvb = [0] * (self.pmax + 1); lva = [0] * (self.pmax + 1); lob = {}; loa = {}
            for oid, d, p, q in zip(m_all.order_id.tolist(), m_all.side.tolist(), m_all.price.tolist(), m_all.remaining.tolist()):
                own[oid] = (d, p)
                if d == 1: lv = lvb; lo = lob
                else: lv = lva; lo = loa
                if p in lo: lo[p][oid] = q; lv[p] += q
                else: lo[p] = {oid: q}; lv[p] = q
            self.own = own; self.lvb = lvb; self.lva = lva; self.lob = lob; self.loa = loa

        # centre of the bots that count trade rows: +1 for each row of a buyer, -1 for each row of a seller
        if tr_side:
            c = self.fc + sum(tr_side)
            self.fc = min(max(c, self.pmin + 3), self.pmax - 3)
            if self.fs and n_my_tr:          # own single lots are no news for the own forecast
                d1 = self.fs; k1 = sum(1 for d, p, q, g, _o in mine_tr if g and q == 1 and d == d1)
                if k1:
                    mine_tr = [m for m in mine_tr if not (m[3] and m[2] == 1 and m[0] == d1)]
                    n_my_tr = len(mine_tr)
                    keep = []
                    for i in range(len(tr_side)):
                        if k1 and tr_side[i] == d1 and tr_qty[i] == 1: k1 -= 1
                        else: keep.append(i)
                    tr_side = [tr_side[i] for i in keep]; tr_px = [tr_px[i] for i in keep]; tr_qty = [tr_qty[i] for i in keep]
        n_dr = 0; s_dr = 0
        if len(tr_qty) >= 4 and tr_qty.count(1) >= 4:      # many single lots at one price: somebody moves the centre, that is no news about the value
            seen = {}
            for p, q, d in zip(tr_px, tr_qty, tr_side):
                if q == 1: seen[(p, d)] = seen.get((p, d), 0) + 1
            my1 = {(p, d) for d, p, q, g, _o in mine_tr if q == 1} if mine_tr else ()
            drop = {k for k, n in seen.items() if n >= 4 and k not in my1}
            if drop:
                self.coast = t + 180                    # somebody else pushes: let them pay
                self.o_push = t; self.idle = 0; self.wait = self.dice.randint(15, 75)
                self.flow_side = max(drop, key=seen.get)[1]
                net = sum(seen[k] * k[1] for k in drop)
                n_dr = sum(seen[k] for k in drop); s_dr = net
                if net * self.fd <= -4: self.fd = -self.fd; self.fn = 0        # they turn the centre the other way: be on the receiving side of it
                keep = [i for i in range(len(tr_side)) if tr_qty[i] != 1 or (tr_px[i], tr_side[i]) not in drop]
                tr_side = [tr_side[i] for i in keep]; tr_px = [tr_px[i] for i in keep]; tr_qty = [tr_qty[i] for i in keep]
        self.ro += (n_dr - self.ro) / 500.0
        s_o = sum(tr_side)               # signed rows of the others: without (o) and with (d) the bursts, over 20 and 80 steps
        self.e_o2 += (s_o - self.e_o2) * 0.048771; self.e_o8 += (s_o - self.e_o8) * 0.012422
        self.e_d2 += (s_dr - self.e_d2) * 0.048771; self.e_d8 += (s_dr - self.e_d8) * 0.012422
        if self.fw:                      # rows of the others while the centre stands across the market
            self.fr += self.fw * sum(tr_side); self.fz += 1
            if self.fn == 0:
                self.fg += 0.12 * (self.fr / self.fz - self.fg)
                self.fr = self.fz = 0; self.fw = 0
                if self.fg < 0.25 and not self.foff:         # nobody follows any more
                    self.foff = 1; self.fnext = t + self.fgap; self.fgap *= 2
        self.fs = 0
        side = tr_side[-1] if tr_side else 0
        if side:
            touch_after = best_ask if side == 1 else best_bid
            if touch_after is not None and touch_after != tr_px[-1]:
                side = 0

        # --- 1. v054 anchored long-horizon core ---
        mid_raw = 0.5 * (best_bid + best_ask) if (bk_bp and bk_ap) else None
        if mid_raw is None or self.one_sided:      # a side is empty: the last mid is stale, follow the filter
            mid_v = self.mid + .05 * (self.F_hat - self.mid)
        else:
            mid_v = mid_raw
        lo_m = self.slow - 88.0
        hi_m = self.slow + 88.0
        if mid_v < lo_m: mid_v = lo_m
        elif mid_v > hi_m: mid_v = hi_m
        dm = mid_v - self.mid
        if dm > 6.0: dm = 6.0
        elif dm < -6.0: dm = -6.0
        self.mid += dm
        if mid_raw is not None:
            sp_now = best_ask - best_bid
            if sp_now < 1.0: sp_now = 1.0
            elif sp_now > 20.0: sp_now = 20.0
            self.sp += 0.025 * (sp_now - self.sp)

        mf = self.mid - self.fast
        if mf > 30.0: mf = 30.0
        elif mf < -30.0: mf = -30.0
        self.fast += 1.75 * side + 0.037 * mf
        self.slow += 0.003 * (self.fast - self.slow)
        self.sm += 0.045 * (self.mid - self.sm)
        self.med += 0.012 * (self.fast - self.med)

        z0 = self.fast - self.mid
        z1 = self.slow - self.mid
        z2 = self.mid - self.sm
        z3 = float(side)
        z4 = self.med - self.mid
        self.hist.append(self.mid); self.hiz += (z0, z1, z2, z3, z4)
        if t % 20 == 0 and t > 120:
            hist = self.hist
            X = np.array(self.hiz[-500:-400], dtype=np.float64).reshape(20, 5)
            Y = np.array([35.0 if n - m > 35.0 else (-35.0 if n - m < -35.0 else n - m) for m, n in zip(hist[-100:-80], hist[-20:])], dtype=np.float64)
            self.hist = hist[-100:]; self.hiz = self.hiz[-500:]
            self.xx *= 0.994
            self.xx += X.T @ X
            self.xy *= 0.994
            self.xy += X.T @ Y
            self.coeffs = _POSV(self.xx + self.prior, self.xy + self.prhs)[1].tolist()

        c = self.coeffs
        pred = z0 * c[0] + z1 * c[1] + z2 * c[2] + z3 * c[3] + z4 * c[4]
        if pred > 14.0: pred = 14.0
        elif pred < -14.0: pred = -14.0
        anchor = 0.59 * self.fast + 0.41 * self.slow
        ref_long = self.mid + 0.58 * pred + 0.42 * (anchor - self.mid + 0.65 * side)
        if ref_long > anchor + 10.0: ref_long = anchor + 10.0
        elif ref_long < anchor - 10.0: ref_long = anchor - 10.0

        prev_F = self.F_hat
        prev_L = self.L_hat
        self._update_gl_bank(t, best_bid, best_ask, tr_side, tr_px, tr_qty, mine_tr)
        dF_step = self.F_hat - prev_F
        dL_step = self.L_hat - prev_L
        self.f_ema4 += (self.F_hat - self.f_ema4) * _INV_SCALES[0]
        self.f_ema12 += (self.F_hat - self.f_ema12) * _INV_SCALES[1]
        self.l_ema12 += (self.L_hat - self.l_ema12) * _INV_SCALES[1]
        error = self.F_hat + 0.14 * self.L_hat - ref_long
        if error > 32.0: error = 32.0
        elif error < -32.0: error = -32.0
        self.aux.append((ref_long, error))
        if len(self.aux) > 200:
            prev, signal = self.aux.popleft()
            self.xx_aux = 0.9996 * self.xx_aux + 6.0 + signal * signal
            dy = self.mid - prev
            if dy > 45.0: dy = 45.0
            elif dy < -45.0: dy = -45.0
            self.xy_aux = 0.9996 * self.xy_aux + signal * dy
        aux_b = self.xy_aux / self.xx_aux
        if aux_b < 0.0: aux_b = 0.0
        elif aux_b > 0.55: aux_b = 0.55
        ref_long += aux_b * error

        # --- 2. Fast O(1) rival book subtraction ---
        rbid = rask = None
        if bk_bp and bk_ap:
            rb = _rival_side(bk_bp, bk_bq, lvb); ra = _rival_side(bk_ap, bk_aq, lva)
            if rb is None or ra is None:      # 180 rival lots not found in the first levels: read the whole book
                bk_bp, bk_bq, _n1, bk_ap, bk_aq, _n2 = api.book()
                rb = _rival_side(bk_bp.tolist(), bk_bq.tolist(), lvb, True); ra = _rival_side(bk_ap.tolist(), bk_aq.tolist(), lva, True)
            rbid, bq0, db0, db1, db2, db3 = rb
            rask, aq0, da0, da1, da2, da3 = ra
        has_rb = rbid is not None
        has_ra = rask is not None
        if not has_rb:
            rbid = round(self.mid_r - 2.0); bq0 = 10; db0 = db1 = db2 = db3 = 0.0
        if not has_ra:
            rask = round(self.mid_r + 2.0); aq0 = 10; da0 = da1 = da2 = da3 = 0.0
        dm_r = 0.5 * (rbid + rask) - self.mid_r
        self.one_sided = not (has_rb and has_ra)
        if self.one_sided:
            m_r = self.mid_r + .05 * (self.F_hat - self.mid_r)
            if has_ra and m_r > rask - 1.0: m_r = rask - 1.0
            elif has_rb and m_r < rbid + 1.0: m_r = rbid + 1.0
            dm_r = m_r - self.mid_r
        if dm_r > 5.0: dm_r = 5.0
        elif dm_r < -5.0: dm_r = -5.0
        mid_r = self.mid_r + dm_r
        diff = dm_r

        vol = 0
        for q, d in zip(tr_qty, tr_side):
            vol += q * d

        imb0 = 0.5 * (db0 + da0)
        imb1 = 0.5 * (db1 + da1)
        imb2 = 0.5 * (db2 + da2)
        imb3 = 0.5 * (db3 + da3)

        lastprice = float(tr_px[-1]) if side else mid_r
        spr = float(rask - rbid - 3)
        if spr > 3.0: spr = 3.0
        elif spr < -3.0: spr = -3.0
        pos = int(pos_now)

        f1 = vol * 0.05
        if f1 > 2.0: f1 = 2.0
        elif f1 < -2.0: f1 = -2.0
        f2 = 3.0 if diff > 3.0 else (-3.0 if diff < -3.0 else diff)
        f8 = lastprice - mid_r
        if f8 > 4.0: f8 = 4.0
        elif f8 < -4.0: f8 = -4.0
        f25 = (bq0 - aq0) / 70.0
        if f25 > 2.0: f25 = 2.0
        elif f25 < -2.0: f25 = -2.0
        signs = self.signs; mids = self.mids
        s0 = signs[0] * _INV_SQRT_SCALES[0]; s0 = 3.0 if s0 > 3.0 else (-3.0 if s0 < -3.0 else s0)
        m0s = (mid_r - mids[0]) * _INV_SQRT_SCALES[0]; m0s = 3.0 if m0s > 3.0 else (-3.0 if m0s < -3.0 else m0s)
        s1 = signs[1] * _INV_SQRT_SCALES[1]; s1 = 3.0 if s1 > 3.0 else (-3.0 if s1 < -3.0 else s1)
        s2 = signs[2] * _INV_SQRT_SCALES[2]; s2 = 3.0 if s2 > 3.0 else (-3.0 if s2 < -3.0 else s2)
        F_h = self.F_hat; L_h = self.L_hat
        f45 = (F_h - mid_r) / 6.0; f45 = 3.0 if f45 > 3.0 else (-3.0 if f45 < -3.0 else f45)
        y1 = L_h / 15.0; y1 = 3.0 if y1 > 3.0 else (-3.0 if y1 < -3.0 else y1)
        y2 = dF_step * 2.5; y2 = 3.0 if y2 > 3.0 else (-3.0 if y2 < -3.0 else y2)
        y3 = (F_h - self.f_ema4) / 1.5; y3 = 3.0 if y3 > 3.0 else (-3.0 if y3 < -3.0 else y3)
        y4 = dL_step * 1.5; y4 = 3.0 if y4 > 3.0 else (-3.0 if y4 < -3.0 else y4)
        y5 = (L_h - self.l_ema12) / 3.0; y5 = 3.0 if y5 > 3.0 else (-3.0 if y5 < -3.0 else y5)

        x = (
            float(side), f1, f2, imb0, imb1, imb2, imb3,
            float(self.prev_s), f25, s0, m0s,
            y1,
            y2,
            y3,
            y4,
            f45, s2,
            y5,
            f8, s1,
            (bq0 - aq0) / (bq0 + aq0 + 10.0),
            f45 if side * f45 > 0.0 else 0.0,
        )

        self.prev_s = side
        signs[0] += side - signs[0] * _INV_SCALES[0]; mids[0] += (mid_r - mids[0]) * _INV_SCALES[0]
        signs[1] += side - signs[1] * _INV_SCALES[1]; mids[1] += (mid_r - mids[1]) * _INV_SCALES[1]
        signs[2] += side - signs[2] * _INV_SCALES[2]; mids[2] += (mid_r - mids[2]) * _INV_SCALES[2]
        mids[3] += (mid_r - mids[3]) * _INV_SCALES[3]
        self.mid_r = mid_r

        sh_m = self.sh_m; sh_u = self.sh_u
        if self.sh_len < 22:
            idx = self.sh_len
            slot = idx
            sh_m[idx] = mid_r
            sh_u[idx] = x
            self.sh_len = idx + 1
        else:
            head = self.sh_head
            slot = (head + 22) % 23
            sh_m[slot] = mid_r
            sh_u[(head + 22) % 23] = x
            future = (
                0.25 * sh_m[(head + 4) % 23]
                + 0.35 * sh_m[(head + 10) % 23]
                + 0.20 * sh_m[(head + 16) % 23]
                + 0.20 * mid_r
            )
            m0 = sh_m[head]
            _err = abs(future - self.predicted[head])
            if _err > 8.0: _err = 8.0
            xc = self.cx[head]
            if xc:                       # how far does the mid swing with the turns today, beyond the own forecast
                yc = max(-8.0, min(8.0, future - self.predicted[head]))
                self.cxx += xc * xc - self.cxx / 2500.0; self.cxy += xc * yc - self.cxy / 2500.0
                self.cs = (self.cxy + 161.0) / (self.cxx + 230.0)
            self.mae += (_err - self.mae) * 0.00125
            u0 = sh_u[head]
            u00 = u0[0]
            if u00:
                dv = (future - m0) * u00
                if dv > 14.0: dv = 14.0
                elif dv < -14.0: dv = -14.0
                denom = 350 + t
                self.impact += (dv - self.impact) / (3000 if denom > 3000 else denom)
            self.far_y.append(sh_m[(head + 4) % 23] * .5 + sh_m[(head + 8) % 23] * .5 - m0)
            self.p_y.append(0.25 * sh_m[(head + 4) % 23] + 0.35 * sh_m[(head + 8) % 23] + 0.20 * sh_m[(head + 12) % 23] + 0.20 * sh_m[(head + 20) % 23] - m0)
            self.u_list.append(u0)
            self.sh_head = (head + 1) % 23
            if (t & 31) == 0:
                ub = np.array(self.u_list, dtype=np.float64)
                self.u_list.clear()
                gram = ub.T @ ub
                self.ac *= 0.992
                self.cc *= 0.992
                self.ac += self.ac0 + gram
                self.cc += self.cc0 + ub.T @ np.asarray(self.far_y)
                self.far_y.clear()
                core = _POSV(self.ac, self.cc)[1]
                self.w_sh = self.w_mix + 0.8417 * core
                self.a_xx *= 0.997; self.b_xe *= 0.997
                self.a_xx += gram
                self.b_xe += ub.T @ (np.array([14.0 if v > 14.0 else (-14.0 if v < -14.0 else v) for v in self.p_y]) - ub @ self.w_p0); self.p_y.clear()
                self.w_p = self.w_p0 + _POSV(self.a0 + self.a_xx, self.b_xe)[1]
                self.w_sh_list = (0.5 * (self.w_sh + self.w_p)).tolist()

        w = self.w_sh_list
        dot_sh = sum(map(_MUL, x, w))
        if dot_sh > 6.0: dot_sh = 6.0
        elif dot_sh < -6.0: dot_sh = -6.0
        m_short = mid_r + dot_sh
        g_d = abs(mid_r - self.g_last); self.g_last = mid_r
        self.g_mid += (mid_r - self.g_mid) * 0.01
        self.g_8 += (g_d - self.g_8) * 0.125
        g_d *= g_d
        self.g_v += ((100.0 if g_d > 100.0 else g_d) - self.g_v) / 300.0
        self.predicted[slot] = m_short
        c_x = 0.0                        # position in the turn: +1 at its start, -1 at its end, signed by its direction
        if not self.foff and t > 60 and (mid_r + self.fd * 8 - self.fc) * self.fd < 40.0: c_x = self.fd * (1.0 - self.fn / 9.5)
        self.cx[slot] = c_x
        h_m = self.h_m; h_m.append(mid_r); self.h_c.append(self.fc)
        if len(h_m) > 700: del h_m[:350]; del self.h_c[:350]
        if t > 400 and len(h_m) > 301:   # what the last turns leave behind: prints and mid moves come back in part (opus2-afterturn)
            t_c = -0.113 * self.e_o2 - 0.1474 * self.e_o8 + 0.1191 * self.e_d2 - 0.1861 * self.e_d8 - 0.016 * (mid_r - h_m[-41]) + 0.0028 * (mid_r - h_m[-81]) - 0.0049 * (mid_r - h_m[-301]) + 0.0072 * max(-20.0, min(20.0, self.fc - self.h_c[-6])) - (0.0875 + 0.1065 * min(self.ro, 2.0)) * c_x + 0.0196 * (ref_long - mid_r)
            m_short += 0.3 * max(-1.5, min(1.5, t_c))

        dm_sr = m_short - ref_long
        if dm_sr > 6.0: dm_sr = 6.0
        elif dm_sr < -6.0: dm_sr = -6.0
        ref = ref_long + _SHORT_ALPHA * dm_sr

        if n_my_tr > 0:
            for d, p, q, agg, oid in mine_tr:
                if agg:
                    frac = self.prev_ioc_b if d == 1 else self.prev_ioc_a
                else:
                    frac = self._frac_passive(d, p)
                    if oid in self.stale:
                        b0, a0 = self.prev_spec_b, self.prev_spec_a
                        self.prev_spec_b, self.prev_spec_a = self.prior_b, self.prior_a
                        frac = self._frac_passive(d, p)
                        self.prev_spec_b, self.prev_spec_a = b0, a0
                self.part += d * q * frac

        rt_s, sig_r, eq_s, var_r, tl_s, fv_s, sv_r = self.slw
        equity = float(cash) + pos * anchor
        short_pos = round(self.part / _WEIGHT)
        lv_t = pos * rt_s / (equity if equity > 30000.0 else 30000.0) * 1000.0
        if lv_t > 400.0: lv_t = 12.0
        elif lv_t < -400.0: lv_t = -12.0
        else: lv_t = 0.0
        pos = round((pos - self.part) / _WEIGHT)
        std_f = math.sqrt(self.var_F)
        vf_damp = 1.0 - 0.018 * (std_f - 10.0) if std_f > 10.0 else 1.0
        if vf_damp < 0.72: vf_damp = 0.72
        lim = ((equity - self.bust_level) / 115.0) * vf_damp
        if lim < 75.0: lim = 75.0
        elif lim > 750.0: lim = 750.0
        g_eq = equity / 156000.0
        if g_eq > 1.0:
            # wealth pays for more inventory only where the day's edge pays for its risk
            g_eq = 1.0 + (g_eq - 1.0) * 1.0
            if g_eq > 4.0: g_eq = 4.0
        else: g_eq = 1.0
        h = (equity - 90000.0) / 30000.0
        h = 1.0 + 0.39 * (1.0 if h > 1.0 else h if h > 0.0 else 0.0)
        if h > eq_s: h = eq_s
        g_eq *= h if h > 0.74 else 0.74
        lim *= g_eq * 1.05
        over = abs(self.F_hat - mid_r) - 12.0 - std_f   # the price ran away from a value that is known well: room for more
        if over > 0.0 and t > 5:
            h = 1.0 + 7.0 * over / (self.var_F + 30.0)
            lim *= h if h < 8.0 else 8.0
        self.held += 0.013 * (pos - self.held)
        inv_s = 500.0 * g_eq / lim
        if inv_s < 1.0: inv_s = 1.0
        inv_s /= g_eq
        # Only hold the part of the slow discrepancy still supported by today's price.
        gap = self.F_hat - mid_r
        gs = self.gap_s; gs += (0.004 if t > 249 else max(0.004, 1.0 / (t + 1.0))) * (gap - gs); self.gap_s = gs   # a running mean first: the gap is there from the first step
        early = math.exp(-t / 566.0) if t < 4300 else 0.0
        if gap > 0.0 and gs > 0.0: common = gap if gap < gs else gs
        elif gap < 0.0 and gs < 0.0: common = gap if gap > gs else gs
        else: common = 0.0
        if over > 0.0: common = gap
        h = (1.0 + 2.0 * early) * 30 * common / 650.
        if h > .75: h = .75
        elif h < -.75: h = -.75
        target_l = h * tl_s * lim / var_r
        center = ref - (0.003625 * (pos - target_l) + 0.0045 * var_r * (self.held - target_l)) * inv_s - lv_t
        f_dev = self.F_hat - mid_r
        if f_dev > 20.0: f_dev = 20.0
        elif f_dev < -20.0: f_dev = -20.0
        merton_score = self.b2_hat / (self.Dsig2_hat + self.var_F + 1.0)
        short_m = (merton_score - 0.15) / 0.65
        if short_m < 0.25: short_m = 0.25
        elif short_m > 1.30: short_m = 1.30
        off = self.sp * 0.32
        if off < 1.25: off = 1.25
        elif off > 4.0: off = 4.0
        q_raw = lim / g_eq / 17.5
        if q_raw < 6.0: q_raw = 6.0
        elif q_raw > 36.0: q_raw = 36.0
        qty = round(q_raw)
        if qty > self.qmax: qty = self.qmax

        bid = round(center - off - 0.24)
        ask = round(center + off + 0.24)
        better_bid = round(center - off + 0.20)
        better_ask = round(center + off - 0.20)
        if better_bid in lob: bid = better_bid
        if better_ask in loa: ask = better_ask

        if has_ra and bid >= rask: bid = rask - 1
        if has_rb and ask <= rbid: ask = rbid + 1
        if bid >= ask: bid = ask - 1

        sp_v = abs(mid_r - mids[2]) * 0.25
        self.speed += ((5.0 if sp_v > 5.0 else sp_v) - self.speed) / 500.0
        self.still += ((1.0 if diff == 0.0 else 0.0) - self.still) / 100.0
        ad = diff if diff >= 0.0 else -diff
        jv = ad - 2.0
        self.jumps += ((jv * jv if jv > 0.0 else 0.0) - self.jumps) / 150.0
        d1 = (abs(mid_r - mids[1]) - 19.0) / 14.0
        if d1 < 0.0: d1 = 0.0
        elif d1 > 1.0: d1 = 1.0
        d2 = (self.still - 0.81) * 8.0
        if d2 < 0.0: d2 = 0.0
        elif d2 > 1.0: d2 = 1.0
        d3 = (self.jumps - 0.42) * 2.0
        if d3 < 0.0: d3 = 0.0
        elif d3 > 1.0: d3 = 1.0
        dg = self.danger * 0.997
        if d1 > dg: dg = d1
        if d2 > dg: dg = d2
        if d3 > dg: dg = d3
        self.danger = dg

        sc = (equity - 47000.0) / 61000.0
        if sc < 0.36: sc = 0.36
        elif sc > 1.25: sc = 1.25
        dg *= 0.6
        scale = sc * (1.0 - 0.8 * dg) * g_eq
        reserve = (equity - 68000.0) / 22000.0
        _rf = 0.5 if equity >= 42000.0 else 0.5 * min(1.0, max(0.0, (equity - 32000.0) / 10000.0))        # poor: keep a small market-making book alive, or the state never heals
        if reserve < _rf: reserve = _rf
        elif reserve > 1.0: reserve = 1.0
        limit = int(425 * scale * reserve)
        eq_b = (equity - 100000.0) / 30000.0
        if eq_b < 0.0: eq_b = 0.0
        elif eq_b > 1.0: eq_b = 1.0
        eq_c = (equity - 120000.0) / 35000.0
        if eq_c < 0.0: eq_c = 0.0
        elif eq_c > 1.0: eq_c = 1.0
        cs = self.cs
        if cs > 1.5: cs = 1.5
        elif cs < 0.0: cs = 0.0
        turn = 0
        if not self.foff and has_rb and has_ra and t > 30:
            d1 = self.fd; gap1 = (mid_r + d1 * 8 - self.fc) * d1
            if gap1 <= 0.0 and self.fn >= 19:
                d1 = -d1; gap1 = (mid_r + d1 * 8 - self.fc) * d1
            if gap1 <= 24.0: turn = d1                     # they buy (+1) or sell (-1) from this step on
        fv = m_short + cs * c_x - (short_pos + 0.1125 * (pos - target_l)) * (0.0035 * sv_r) / scale + fv_s * ((0.115 + 0.025 * eq_b + 0.04 * eq_c) * short_m) * f_dev
        self.short_held += 0.013 * (short_pos - self.short_held)
        fv -= (-0.0015) * (short_pos - self.short_held) * sv_r / scale
        eq_t = (125000.0 - equity) / 35000.0
        if eq_t > 0.0:
            if eq_t > 1.0: eq_t = 1.0
            _vf_f = var_r - 1.0
            if _vf_f > 1.0: _vf_f = 1.0
            fv -= (0.0020 + 0.0040 * (dg if dg > _vf_f else _vf_f)) * self.short_held * eq_t
        fv -= lv_t
        fv_d = fv - mids[3]
        if fv_d > 45.0: fv_d = 45.0
        elif fv_d < -45.0: fv_d = -45.0
        fv = mids[3] + fv_d

        # close: positions settle at FV, so quote around F_hat less the gamma-3 charge for the risk still to come
        left = int(api.T) - t
        if left < 250:
            closing = (250.0 - left) / 250.0
            risk = 3.0 * (self.var_F + left * self.sig2_hat) / (equity if equity > 50000.0 else 50000.0)
            target = self.F_hat - risk * (short_pos + pos) * _WEIGHT
            fv += closing * (target - fv)
            center += closing * (target - center)
            limit = max(limit, min(int(limit * (1.0 + 2.00 * closing)), int(0.25 * equity / (40.0 * _WEIGHT))))
            bid = round(center - off - 0.24)
            ask = round(center + off + 0.24)
            better_bid = round(center - off + 0.20)
            better_ask = round(center + off - 0.20)
            if better_bid in lob: bid = better_bid
            if better_ask in loa: ask = better_ask

            if has_ra and bid >= rask: bid = rask - 1
            if has_rb and ask <= rbid: ask = rbid + 1
            if bid >= ask: bid = ask - 1

        w_adj = (self.speed - 1.15) * 0.38 - 0.42
        if w_adj > 0.78: w_adj = 0.78
        elif w_adj < -0.78: w_adj = -0.78
        _xw = 1.10 * (sig_r - 1.0) if sig_r > 1.0 else 0.0
        width = (1.74 if t < 10000 else 1.665) + w_adj + dg + _xw
        lf = 1.0 if t >= 12000 else 0.0 if t <= 8000 else (t - 8000) / 4000.0
        lot_r = round(0.94 * (1.0 - 0.2 * lf) * (26.0 - 16.0 * dg) * reserve * max(1.0, 0.5 + 0.05 * self.qbar_hat))
        lot = lot_r if lot_r > 10 else 10
        edge = 0.10 + 0.42 * dg

        pmin = self.pmin; pmax = self.pmax; max_agg = self.max_agg
        takes = []

        self.prior_b, self.prior_a = self.prev_spec_b, self.prev_spec_a
        g_a = g_b = 1.0
        sure = 1.0 - self.var_F / 90.0
        if sure > 0.0:
            g_c = self.F_hat - mid_r; g_x = 0.30 + 0.70 * (g_c if g_c > 0.0 else -g_c) / 60.0
            if g_x > 1.0: g_x = 1.0
            g_x = 1.0 - sure * (1.0 - g_x)
            if g_c > 0.0: g_b = g_x
            else: g_a = g_x
        room_b = int(lim * g_b - pos)
        space_b = max(int(limit * g_b) - short_pos, 0) if g_b < 1.0 else limit - short_pos
        lt_b = int(((center - rask) - 0.10) / 0.006)
        if lt_b < 0: lt_b = 0
        else:
            if lt_b > room_b: lt_b = room_b
            if lt_b > max_agg: lt_b = max_agg
            if lt_b < 0: lt_b = 0
        if m_short < rask - 0.2: lt_b = 0
        if (fv - rask) >= edge + (0.12 if (lt_b == 0 and self.F_hat < rask) else 0.0):
            st_b = space_b - lot
            if st_b > max_agg: st_b = max_agg
            if st_b < 0: st_b = 0
        else:
            st_b = 0
        # a mid that ran far away from F_hat comes back: no buying far above, no selling far below; but F_hat can be the one that is wrong,
        # so a trade that reduces the net position is stopped only at 60 ticks
        net = pos + short_pos
        st_c = 6.0 * std_f - 12.0                       # a sure F_hat (opening) stops the closing trades sooner
        if st_c > 60.0: st_c = 60.0
        elif st_c < 18.0: st_c = 18.0
        top = math.floor(self.F_hat + (18.0 if net >= 0 else st_c)); low = math.ceil(self.F_hat - (18.0 if net <= 0 else st_c))
        if rask > top: lt_b = st_b = 0
        tot_b = lt_b + st_b
        if has_ra and tot_b >= 2:
            self.prev_ioc_b = st_b / tot_b
            q_ioc = round(_WEIGHT * tot_b)
            takes.append(api.buy_ioc(rask + 1 if st_b and fv - rask - 1 >= edge and rask < top else rask, max_agg if q_ioc > max_agg else q_ioc))
        else:
            self.prev_ioc_b = 0.5

        # value of a wider or tighter quote per side, in the present state (queue model on recorded days, quotes hit by faster bots counted)
        g3b = g3a = 0; g_k = 0
        for p, q in zip(bk_bp, bk_bq):
            q -= lvb[p]
            if q > 0:
                g3b += q; g_k += 1
                if g_k == 3: break
        g_k = 0
        for p, q in zip(bk_ap, bk_aq):
            q -= lva[p]
            if q > 0:
                g3a += q; g_k += 1
                if g_k == 3: break
        g_lb = math.log1p(g3b) - 6.0; g_la = math.log1p(g3a) - 6.0
        g_sp = abs(mid_r - self.g_mid) * 0.25
        g_sy = 0.198 + -1.46 * width + 0.176 * (g_sp if g_sp < 5.0 else 5.0) + 1.375 * math.sqrt(self.g_v) + 0.861 * (self.g_8 if self.g_8 < 4.0 else 4.0)
        g_l = self.L_hat
        # ask side: an NPC buy; bid side: an NPC sell
        w_a = g_sy + -0.785 * g_la + 0.319 * g_lb + (0.0 if g_l > -9.0 else 0.065 * min(18.0, max(0.0, -g_l - 9.0)))
        w_b = g_sy + -0.785 * g_lb + 0.319 * g_la + (0.0 if g_l < 9.0 else 0.065 * min(18.0, max(0.0, g_l - 9.0)))
        w_a *= 0.3; w_b *= 0.3
        w_a = width + (0.75 if w_a > 0.75 else w_a if w_a > -0.6 else -0.6)
        if w_a < 0.6: w_a = 0.6
        w_b = width + (0.75 if w_b > 0.75 else w_b if w_b > -0.6 else -0.6)
        if w_b < 0.6: w_b = 0.6
        # Compete for predictable, low-information flow on only the receiving side.
        if self.fn and not self.foff and 1 <= self.fn <= 16:
            discount = 0.65 * min(1., max(0., self.fg))
            if self.fd > 0 and self.fc - mid_r >= 5.:
                w_a = max(.35, w_a - discount)
            elif self.fd < 0 and self.fc - mid_r <= -5.:
                w_b = max(.35, w_b - discount)
        lc = m_short - mid_r
        if lc > 0.:
            w_b -= 0.31 * (lc if lc < 2. else 2.)
            if w_b < .35: w_b = .35
        else:
            w_a += 0.31 * (lc if lc > -2. else -2.)
            if w_a < .35: w_a = .35
        other_b = round(fv - w_b - 0.04)
        if t + 180 == self.coast and self.flow_side * (mid_r - self.fc) > 8:
            if self.flow_side > 0: w_a = max(.35, w_a + 0.2)
            else: w_b = max(.35, w_b + 0.2)
        other_a = round(fv + w_a + 0.04)
        keep_b = round(fv - w_b + 0.04)
        keep_a = round(fv + w_a - 0.04)
        if keep_b in lob: other_b = keep_b
        if keep_a in loa: other_a = keep_a
        h = rask - rbid + da2 - db2; self.cost90 += ((h if h < 16. else 16.) - self.cost90) / 350.
        if turn and self.fg > 0.4:
            race = min(1., max(0., (4.2 - self.cost90) / 1.2))
            margin = max(.6, min(1.45, 1.0 - 0.35 * race * turn * c_x * cs))
            if turn > 0:
                p_t = max(rask - 1, math.ceil(m_short + margin))
                if p_t < other_a: other_a = p_t
            else:
                p_t = min(rbid + 1, math.floor(m_short - margin))
                if p_t > other_b: other_b = p_t
        if has_ra and other_b >= rask: other_b = rask - 1
        x_m = .7 * math.exp(self.ls_hat); m_b = int(fv - x_m); m_a = int(fv + x_m) + 1      # monopoly prices: where nobody else is near the customers pay for distance
        if not has_rb: other_b = min(other_b, m_b)
        elif other_b > rbid + 1:
            other_b = max(rbid + 1, other_b - 6 if other_b - rbid <= 7 else min(other_b - 6, m_b))
        # the long ladder steps back when the state is dangerous
        g_x = int(round(0.8 * (w_b - width)))
        if g_x > 0: bid -= g_x
        g_x = int(round(0.8 * (w_a - width)))
        if g_x > 0: ask += g_x
        if not has_rb: bid = min(bid, m_b)
        elif rbid + 1 < bid: bid = max(rbid + 1, bid - 6 if bid - rbid <= 7 else min(bid - 6, m_b))
        if not has_ra: ask = max(ask, m_a)
        elif rask - 1 > ask: ask = min(rask - 1, ask + 6 if rask - ask <= 7 else max(ask + 6, m_a))
        if other_b > top: other_b = top
        if bid > other_b: bid = other_b
        if room_b > 0:
            ex_b = 24 * qty
            ex_b2 = (room_b * 6) // 5
            cap_lb = room_b + (ex_b if ex_b < ex_b2 else ex_b2)
        else:
            cap_lb = 0
        self.prev_spec_b = (bid, cap_lb, qty, other_b, space_b, lot)

        b_lo = bid - 43 if (bid - 43) < (other_b - 19) else (other_b - 19)
        b_hi = bid if bid > other_b else other_b
        deep = False
        if not deep and b_lo < b_hi - 15: b_lo = b_hi - 15
        if b_lo < pmin: b_lo = pmin
        if b_hi > pmax: b_hi = pmax
        b_span = b_hi - b_lo + 1
        if b_span > 0:
            tb = [0] * b_span
            if cap_lb > 0:
                sz_l = round(qty * _WEIGHT)
                if sz_l > 0:
                    nf = cap_lb // qty
                    if nf > 44: nf = 44
                    if nf > 0:
                        i1 = bid - b_lo + 1
                        i0 = i1 - nf
                        if i0 < 0: i0 = 0
                        if i1 > b_span: i1 = b_span
                        if i1 > i0:
                            tb[i0:i1] = [sz_l] * (i1 - i0)
                    if nf < 44:
                        rem = cap_lb - nf * qty
                        if rem > 0:
                            sz_r = round(rem * _WEIGHT)
                            idx = bid - nf - b_lo
                            if sz_r > 0 and 0 <= idx < b_span:
                                tb[idx] += sz_r
            if space_b > 0:
                sz_s = round(lot * _WEIGHT)
                if sz_s > 0:
                    nf = space_b // lot
                    if nf > 20: nf = 20
                    if nf > 0:
                        i1 = other_b - b_lo + 1
                        i0 = i1 - nf
                        if i0 < 0: i0 = 0
                        if i1 > b_span: i1 = b_span
                        tb[i0:i1] = [q + sz_s for q in tb[i0:i1]]
                    if nf < 20:
                        rem = space_b - nf * lot
                        if rem > 0:
                            sz_r = round(rem * _WEIGHT)
                            idx = other_b - nf - b_lo
                            if sz_r > 0 and 0 <= idx < b_span:
                                tb[idx] += sz_r
        else:
            tb = []
            b_span = 0

        room_a = int(lim * g_a + pos)
        space_a = max(int(limit * g_a) + short_pos, 0) if g_a < 1.0 else limit + short_pos
        lt_a = int(((rbid - center) - 0.10) / 0.006)
        if lt_a < 0: lt_a = 0
        else:
            if lt_a > room_a: lt_a = room_a
            if lt_a > max_agg: lt_a = max_agg
            if lt_a < 0: lt_a = 0
        if m_short > rbid + 0.2: lt_a = 0
        if (rbid - fv) >= edge + (0.12 if (lt_a == 0 and self.F_hat > rbid) else 0.0):
            st_a = space_a - lot
            if st_a > max_agg: st_a = max_agg
            if st_a < 0: st_a = 0
        else:
            st_a = 0
        if rbid < low: lt_a = st_a = 0
        tot_a = lt_a + st_a
        if has_rb and tot_a >= 2:
            self.prev_ioc_a = st_a / tot_a
            q_ioc = round(_WEIGHT * tot_a)
            takes.append(api.sell_ioc(rbid - 1 if st_a and rbid - 1 - fv >= edge and rbid > low else rbid, max_agg if q_ioc > max_agg else q_ioc))
        else:
            self.prev_ioc_a = 0.5

        if has_rb and other_a <= rbid: other_a = rbid + 1
        if not has_ra: other_a = max(other_a, m_a)
        elif other_a < rask - 1:
            other_a = min(rask - 1, other_a + 6 if rask - other_a <= 7 else max(other_a + 6, m_a))
        if other_a < low: other_a = low
        if ask < other_a: ask = other_a
        if room_a > 0:
            ex_a = 24 * qty
            ex_a2 = (room_a * 6) // 5
            cap_la = room_a + (ex_a if ex_a < ex_a2 else ex_a2)
        else:
            cap_la = 0
        self.prev_spec_a = (ask, cap_la, qty, other_a, space_a, lot)

        a_lo = ask if ask < other_a else other_a
        a_hi = ask + 43 if (ask + 43) > (other_a + 19) else (other_a + 19)
        if not deep and a_hi > a_lo + 15: a_hi = a_lo + 15
        if a_lo < pmin: a_lo = pmin
        if a_hi > pmax: a_hi = pmax
        a_span = a_hi - a_lo + 1
        if a_span > 0:
            ta = [0] * a_span
            if cap_la > 0:
                sz_l = round(qty * _WEIGHT)
                if sz_l > 0:
                    nf = cap_la // qty
                    if nf > 44: nf = 44
                    if nf > 0:
                        i0 = ask - a_lo
                        i1 = i0 + nf
                        if i0 < 0: i0 = 0
                        if i1 > a_span: i1 = a_span
                        if i1 > i0:
                            ta[i0:i1] = [sz_l] * (i1 - i0)
                    if nf < 44:
                        rem = cap_la - nf * qty
                        if rem > 0:
                            sz_r = round(rem * _WEIGHT)
                            idx = ask + nf - a_lo
                            if sz_r > 0 and 0 <= idx < a_span:
                                ta[idx] += sz_r
            if space_a > 0:
                sz_s = round(lot * _WEIGHT)
                if sz_s > 0:
                    nf = space_a // lot
                    if nf > 20: nf = 20
                    if nf > 0:
                        i0 = other_a - a_lo
                        i1 = i0 + nf
                        if i0 < 0: i0 = 0
                        if i1 > a_span: i1 = a_span
                        ta[i0:i1] = [q + sz_s for q in ta[i0:i1]]
                    if nf < 20:
                        rem = space_a - nf * lot
                        if rem > 0:
                            sz_r = round(rem * _WEIGHT)
                            idx = other_a + nf - a_lo
                            if sz_r > 0 and 0 <= idx < a_span:
                                ta[idx] += sz_r
        else:
            ta = []
            a_span = 0

        ops = []
        amends = []
        stale = {}
        new = []
        c_1 = math.floor(center - 4.0) + 1; c_2 = math.ceil(center + 4.0)
        for is_ask, lv, lo, tg, lo_p, span in ((0, lvb, lob, tb, b_lo, b_span), (1, lva, loa, ta, a_lo, a_span)):
            cur = lv[lo_p:lo_p + span]      # own lots at the levels of the target
            over = [lo_p + i for i in range(span) if cur[i] > tg[i]] if any(map(_GT, cur, tg)) else None
            n0 = cur.count(0)
            i = -1
            for _k in range(n0):                                    # empty levels
                i = cur.index(0, i + 1)
                if tg[i] >= 10: new.append((i if is_ask else span - 1 - i, is_ask, tg[i], lo_p + i))
            for i in range(max(c_1 - lo_p, 0), min(c_2 - lo_p, span)):      # too few lots near the centre
                x = tg[i] - cur[i]
                if x >= 10 and cur[i]: new.append((i if is_ask else span - 1 - i, is_ask, x, lo_p + i))
            if not deep and span:                                   # the deep levels stay as they are; own quotes before the first level go
                if is_ask: i = self.top_a; out = [p for p in range(i, lo_p) if lv[p]] if i < lo_p else None; self.top_a = lo_p
                else: i = lo_p + span; out = [p for p in range(i, self.top_b + 1) if lv[p]] if i <= self.top_b else None; self.top_b = i - 1
                if out: over = over + out if over else out
            elif len(lo) > span - n0:                               # own levels outside the target
                hi_p = lo_p + span
                out = [p for p in lo if p < lo_p or p >= hi_p]
                over = over + out if over else out
            if over:
                for p in over:
                    idx = p - lo_p
                    missing = tg[idx] if 0 <= idx < span else 0
                    d = lo[p]
                    for oid, q in list(d.items()):
                        if missing == 0:
                            ops.append(('cancel', oid)); stale[oid] = True
                            del own[oid]; del d[oid]; lv[p] -= q
                        elif q > missing:
                            amends.append(('amend', oid, missing)); missing = 0
                        else:
                            missing -= q
                    if not d: del lo[p]; lv[p] = 0
        if (t & 15) == 3 or t == 2:
            exact = (t & 63) == 3
            bb = api.book(); fst = self.fst
            if exact:
                m_all = api.my_orders()
                fst = {(d > 0, p) for d, p, a in zip(m_all.side.tolist(), m_all.price.tolist(), m_all.lots_ahead.tolist()) if a <= 8}
            cand = []; near = len(new) + 5
            net = pos + short_pos; h = lim + limit; room = 5 * max(equity, 0.0) / 100000.0      # past the limits a reserve order stands only as far out as its price pays for the risk
            for is_ask, lv, lo, lp, px, qx in ((0, lvb, lob, b_lo, bb[0], bb[1]), (1, lva, loa, a_hi, bb[3], bb[4])):
                past = (-net if is_ask else net) - h
                lots = dict(zip(px.tolist(), qx.tolist())); sg = 1 if is_ask else -1
                for k in range(1, 62 - 15):
                    p = lp + sg * k
                    if p <= pmin or p >= pmax: break
                    if past >= room * (15 + k): continue
                    have = p in lo
                    alone = lots.get(p, 0) <= lv[p]
                    if alone and have: fst.add((not is_ask, p))
                    cand.append((0 if alone or (have and (not is_ask, p) in fst) else 1, k, is_ask, p))
                near += sum(len(d) for p, d in lo.items() if (p <= lp if is_ask else p >= lp))
            cand.sort()
            pick = {(c[2], c[3]): c for c in cand[:max(0, self.max_open - near)]}
            for is_ask, lv, lo, lp in ((0, lvb, lob, b_lo), (1, lva, loa, a_hi)):
                for p in [p for p in lo if (p > lp if is_ask else p < lp)]:
                    if (is_ask, p) not in pick:
                        for oid in lo[p]:
                            ops.append(('cancel', oid)); stale[oid] = True; del own[oid]
                        del lo[p]; lv[p] = 0
                    else: del pick[(is_ask, p)]
            for c in pick.values(): new.append((15 + c[1], c[2], max(1, round(1.25 * qty * _WEIGHT)), c[3]))
            self.fst = fst
        open_n = len(own)
        if deep or not a_span or not b_span:
            self.top_a = min(loa, default=pmax); self.top_b = max(lob, default=pmin)
            if a_span and a_lo < self.top_a: self.top_a = a_lo
            if b_span and b_hi > self.top_b: self.top_b = b_hi
        self.stale = stale
        self.n_cancel = len(ops)
        if amends: ops += amends
        if takes:
            ops.extend(takes)
        if self.foff and t >= self.fnext and abs(self.fc - mid_r) < 200.0:
            self.foff = 0; self.fg = 0.5; self.fd = 1 if self.fc > mid_r else -1; self.fn = 0; self.fr = self.fz = self.fw = 0
        # no push and no turn of the direction while a side of the book is gone: both raw touches near the value and near the slow mid
        orderly = (has_rb and has_ra and 0 < rask - rbid <= 12 and self.F_hat - 45 <= rbid and rask <= self.F_hat + 45
                   and self.g_mid - 30 <= rbid and rask <= self.g_mid + 30)
        if orderly and not self.foff:
            d1 = self.fd
            gap = (mid_r + d1 * 8 - self.fc) * d1          # rows still missing
            if gap <= 0.0:
                self.fn += 1; self.fw = d1
                if self.fn >= 20:
                    self.fd = d1 = -d1; self.fn = 0
                    gap = (mid_r + d1 * 8 - self.fc) * d1
            p1 = rask if d1 > 0 else rbid
            if gap > 0.0 and equity > 76000.0 and t >= self.coast and (p1 - self.F_hat) * d1 < 20.0 and (p1 - self.g_mid) * d1 < 14.0:
                k1 = min(int(gap) + 1, 16)
                self.idle += 1
                if t - self.o_push < 3000 and self.idle <= self.wait: pass      # another bot pushes at this table: give it time to do so
                elif d1 == 1:
                    if not loa or min(loa) > rask: ops.extend([api.buy_ioc(rask, 1)] * k1); self.fs = 1
                elif not lob or max(lob) < rbid: ops.extend([api.sell_ioc(rbid, 1)] * k1); self.fs = -1

        if new:
            new.sort()
            max_open = self.max_open
            kept = None
            for k, is_ask, q, p in new:
                if open_n < max_open:
                    ops.append(('sell' if is_ask else 'buy', p, q)); open_n += 1
                elif (p - rask if is_ask else rbid - p) <= 6:
                    if kept is None:
                        kept = sorted((rbid - o[1] if o[0] == 1 else o[1] - rask, oid) for oid, o in own.items())
                    if kept and kept[-1][0] >= 16:
                        eo = kept.pop()[1]
                        ops.append(('cancel', eo)); stale[eo] = True
                        o = own[eo]
                        if o[0] == 1: self._drop(eo, own, lvb, lob, o[1])
                        else: self._drop(eo, own, lva, loa, o[1])
                        ops.append(('sell' if is_ask else 'buy', p, q))

        if len(ops) > self.max_ops:
            ops = ops[: self.max_ops]
        self.may_self = bool(takes) or (b_span > 0 and a_span > 0 and b_hi >= a_lo)
        self.sent = ops
        return ops
