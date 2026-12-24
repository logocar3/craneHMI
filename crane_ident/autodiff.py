"""Forward-mode automatic differentiation for NumPy code: dual numbers carrying the derivatives with respect to
all n parameters at once.

A ``Dual`` holds a value array ``v`` (shape S) and its tangent ``g`` (shape S + (n,)), the derivatives of every
element with respect to the n parameters. It implements NumPy's ``__array_ufunc__`` and ``__array_function__``
protocols, so ordinary NumPy code - the damping laws of ``model.py`` (``np.tanh``, ``np.clip``, slicing,
``np.matmul``, ``np.cumsum``, ...) and the RK4 recursion - runs on it unchanged and yields exact derivatives (to
rounding) in one pass, instead of 2n perturbed simulations with central differences.

``simulate_jacobian`` runs the recursive output-error simulation of ``model.simulate`` with the parameters seeded
as duals and returns the simulated angle and its exact Jacobian with respect to the parameters; this is the
derivative of the discrete RK4 recursion itself (discretise, then differentiate), so the Gauss-Newton steps of
``model.fit_lm`` see exactly the objective they minimise.

Only what the models use is implemented; anything else raises ``TypeError`` instead of silently dropping the
derivatives (``np.asarray`` on a ``Dual`` raises too).
"""
from __future__ import annotations

import numpy as np

_HANDLED: dict = {}


def _val(x):
    return x.v if isinstance(x, Dual) else x


def _ex(a):
    """A value-shaped factor broadcast against a tangent (trailing parameter axis)."""
    return np.asarray(a)[..., None]


class Dual:
    """Value ``v`` and tangent ``g`` (``g.shape == v.shape + (n,)``)."""

    __slots__ = ("v", "g")
    __array_priority__ = 1000

    def __init__(self, v, g):
        self.v = v if type(v) is np.ndarray else np.asarray(v, dtype=float)
        self.g = g

    # -- construction -------------------------------------------------------------------------------
    @classmethod
    def seed(cls, p) -> "Dual":
        """Parameters (shape (n,)) as a (1, n) dual with the identity as tangent."""
        p = np.asarray(p, dtype=float)
        return cls(p[None, :], np.eye(p.size)[None])

    @classmethod
    def const(cls, v, n: int) -> "Dual":
        v = np.asarray(v, dtype=float)
        return cls(v, np.zeros(v.shape + (n,)))

    # -- array-like --------------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return self.g.shape[-1]

    @property
    def shape(self):
        return self.v.shape

    @property
    def ndim(self) -> int:
        return self.v.ndim

    def __len__(self):
        return len(self.v)

    def __array__(self, *args, **kwargs):
        raise TypeError("Dual: converting to a plain array would drop the derivatives (use .v)")

    def __repr__(self):
        return f"Dual(shape={self.shape}, n={self.n})"

    def _full(self, shape):
        """Tangent broadcast to ``shape + (n,)``."""
        g = self.g
        return g if g.shape[:-1] == shape else np.broadcast_to(g, shape + (g.shape[-1],))

    def __getitem__(self, idx):
        idx = _basic_index(idx, self.v.ndim)
        return Dual(self.v[idx], self.g[idx])

    def __setitem__(self, idx, value):
        idx = _basic_index(idx, self.v.ndim)
        self.v = self.v.copy()
        self.g = np.array(self.g)                   # writable copy
        self.v[idx] = _val(value)
        self.g[idx] = value.g if isinstance(value, Dual) else 0.0

    def reshape(self, *shape):
        v = self.v.reshape(*shape)
        return Dual(v, self.g.reshape(v.shape + (self.n,)))

    def copy(self):
        return Dual(self.v.copy(), np.array(self.g))

    def sum(self, axis=None, keepdims=False):
        return _sum(self, axis, keepdims)

    def max(self, axis=None, keepdims=False):
        return _max(self, axis, keepdims)

    # -- arithmetic ---------------------------------------------------------------------------------
    def __add__(self, o):
        return _add(self, o)

    __radd__ = __add__

    def __sub__(self, o):
        return _add(self, _neg(o))

    def __rsub__(self, o):
        return _add(_neg(self), o)

    def __mul__(self, o):
        return _mul(self, o)

    __rmul__ = __mul__

    def __truediv__(self, o):
        return _div(self, o)

    def __rtruediv__(self, o):
        return _div(o, self)

    def __neg__(self):
        return _neg(self)

    def __pow__(self, k):
        if isinstance(k, Dual):
            raise TypeError("Dual ** Dual is not implemented")
        return Dual(self.v ** k, self.g * _ex(k * self.v ** (k - 1)))

    def __matmul__(self, o):
        return _matmul(self, o)

    def __rmatmul__(self, o):
        return _matmul(o, self)

    # -- NumPy protocols ----------------------------------------------------------------------------
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs.get("out") is not None:
            return NotImplemented
        fn = _UFUNCS.get(ufunc)
        if fn is None:
            raise TypeError(f"Dual: ufunc {ufunc.__name__} is not implemented")
        return fn(*inputs)

    def __array_function__(self, func, types, args, kwargs):
        fn = _HANDLED.get(func)
        if fn is None:
            raise TypeError(f"Dual: {func.__name__} is not implemented")
        return fn(*args, **kwargs)


def _basic_index(idx, ndim: int):
    """Basic indices only (ints, slices, None, one Ellipsis expanded over the value axes), so the trailing
    parameter axis of the tangent is never touched."""
    idx = idx if isinstance(idx, tuple) else (idx,)
    for i in idx:
        if not (i is None or i is Ellipsis or isinstance(i, (int, np.integer, slice))):
            raise TypeError("Dual: only basic indexing (ints, slices, None) is implemented")
    if any(i is Ellipsis for i in idx):
        k = idx.index(Ellipsis)
        used = sum(1 for i in idx if i is not None and i is not Ellipsis)
        idx = idx[:k] + (slice(None),) * (ndim - used) + idx[k + 1:]
    return idx


# -- elementary operations ---------------------------------------------------------------------------------
_SCALARS = (int, float, np.floating)


def _add(a, b):
    if isinstance(b, _SCALARS):                         # fast path: Dual + scalar
        return Dual(a.v + b, a.g)
    if isinstance(a, _SCALARS):
        return Dual(b.v + a, b.g)
    v = _val(a) + _val(b)
    if isinstance(a, Dual) and isinstance(b, Dual):
        g = a.g + b.g
        return Dual(v, g if g.shape[:-1] == v.shape else np.broadcast_to(g, v.shape + (g.shape[-1],)))
    d = a if isinstance(a, Dual) else b
    return Dual(v, d._full(v.shape))


def _neg(a):
    return Dual(-a.v, -a.g) if isinstance(a, Dual) else -a


def _mul(a, b):
    if isinstance(b, _SCALARS):                         # fast path: Dual * scalar
        return Dual(a.v * b, a.g * b)
    if isinstance(a, _SCALARS):
        return Dual(b.v * a, b.g * a)
    av, bv = _val(a), _val(b)
    v = av * bv
    if isinstance(a, Dual) and isinstance(b, Dual):
        g = a.g * _ex(bv) + _ex(av) * b.g
    elif isinstance(a, Dual):
        g = a.g * _ex(bv)
    else:
        g = _ex(av) * b.g
    return Dual(v, g if g.shape[:-1] == v.shape else np.broadcast_to(g, v.shape + (g.shape[-1],)))


def _div(a, b):
    if isinstance(b, _SCALARS):                         # fast path: Dual / scalar
        return Dual(a.v / b, a.g / b)
    av, bv = _val(a), _val(b)
    v = av / bv
    if isinstance(a, Dual) and isinstance(b, Dual):
        g = a.g / _ex(bv) - _ex(v / bv) * b.g
    elif isinstance(a, Dual):
        g = a.g / _ex(bv)
    else:
        g = -_ex(v / bv) * b.g
    return Dual(v, g if g.shape[:-1] == v.shape else np.broadcast_to(g, v.shape + (g.shape[-1],)))


def _unary(f, df):
    def op(a):
        v = f(a.v)
        return Dual(v, a.g * _ex(df(a.v, v)))
    return op


def _select(pick_a):
    """maximum / minimum: the derivative of the selected argument."""
    def op(a, b):
        av, bv = _val(a), _val(b)
        take_a = pick_a(av, bv)
        v = np.where(take_a, av, bv)
        n = (a if isinstance(a, Dual) else b).n
        ga = a._full(v.shape) if isinstance(a, Dual) else np.zeros(v.shape + (n,))
        gb = b._full(v.shape) if isinstance(b, Dual) else np.zeros(v.shape + (n,))
        return Dual(v, np.where(np.broadcast_to(take_a, v.shape)[..., None], ga, gb))
    return op


def _matmul(a, b):
    av, bv = _val(a), _val(b)
    v = np.matmul(av, bv)
    g = 0.0
    if isinstance(a, Dual):
        g = np.einsum("...ijn,...jk->...ikn", a.g, bv)
    if isinstance(b, Dual):
        g = g + np.einsum("...ij,...jkn->...ikn", av, b.g)
    return Dual(v, g)


_UFUNCS = {
    np.add: _add,
    np.subtract: lambda a, b: _add(a, _neg(b)),
    np.multiply: _mul,
    np.true_divide: _div,
    np.negative: _neg,
    np.matmul: _matmul,
    np.exp: _unary(np.exp, lambda x, y: y),
    np.tanh: _unary(np.tanh, lambda x, y: 1.0 - y * y),
    np.sin: _unary(np.sin, lambda x, y: np.cos(x)),
    np.cos: _unary(np.cos, lambda x, y: -np.sin(x)),
    np.sqrt: _unary(np.sqrt, lambda x, y: 0.5 / y),
    np.absolute: _unary(np.abs, lambda x, y: np.sign(x)),
    np.maximum: _select(lambda a, b: a >= b),
    np.minimum: _select(lambda a, b: a <= b),
}


# -- array functions -------------------------------------------------------------------------------------
def _implements(func):
    def deco(f):
        _HANDLED[func] = f
        return f
    return deco


def _axis(axis, ndim):
    return axis % ndim


@_implements(np.sum)
def _sum(a, axis=None, keepdims=False, **_):
    if axis is None:
        axes = tuple(range(a.v.ndim))
        return Dual(a.v.sum(axis=axes, keepdims=keepdims), a.g.sum(axis=axes, keepdims=keepdims))
    ax = tuple(_axis(x, a.v.ndim) for x in axis) if isinstance(axis, tuple) else _axis(axis, a.v.ndim)
    return Dual(a.v.sum(axis=ax, keepdims=keepdims), a.g.sum(axis=ax, keepdims=keepdims))


@_implements(np.max)
def _max(a, axis=None, keepdims=False, **_):
    if axis is None:
        raise TypeError("Dual: max over all axes is not implemented")
    ax = _axis(axis, a.v.ndim)
    i = np.expand_dims(a.v.argmax(axis=ax), ax)
    v = np.take_along_axis(a.v, i, ax)
    g = np.take_along_axis(a.g, np.broadcast_to(i[..., None], i.shape + (a.n,)), ax)
    return Dual(v, g) if keepdims else Dual(np.squeeze(v, ax), np.squeeze(g, ax))


@_implements(np.clip)
def _clip(a, a_min=None, a_max=None, **_):
    v = np.clip(a.v, a_min, a_max)
    inside = np.ones(a.v.shape, dtype=bool)
    if a_min is not None:
        inside &= a.v > a_min
    if a_max is not None:
        inside &= a.v < a_max
    return Dual(v, a.g * inside[..., None])


@_implements(np.concatenate)
def _concatenate(arrays, axis=0, **_):
    duals = [x for x in arrays if isinstance(x, Dual)]
    n = duals[0].n
    ndim = np.ndim(_val(arrays[0]))
    ax = _axis(axis, ndim)
    v = np.concatenate([_val(x) for x in arrays], axis=ax)
    g = np.concatenate([x.g if isinstance(x, Dual) else np.zeros(np.shape(x) + (n,)) for x in arrays], axis=ax)
    return Dual(v, g)


@_implements(np.cumsum)
def _cumsum(a, axis=None, **_):
    if axis is None:
        raise TypeError("Dual: cumsum needs an axis")
    ax = _axis(axis, a.v.ndim)
    return Dual(np.cumsum(a.v, axis=ax), np.cumsum(a.g, axis=ax))


@_implements(np.diff)
def _diff(a, n=1, axis=-1, **_):
    ax = _axis(axis, a.v.ndim)
    return Dual(np.diff(a.v, n=n, axis=ax), np.diff(a.g, n=n, axis=ax))


@_implements(np.transpose)
def _transpose(a, axes=None):
    axes = tuple(range(a.v.ndim))[::-1] if axes is None else tuple(_axis(x, a.v.ndim) for x in axes)
    return Dual(a.v.transpose(axes), a.g.transpose(axes + (a.v.ndim,)))


@_implements(np.atleast_2d)
def _atleast_2d(*arys):
    out = [a if a.v.ndim >= 2 else a.reshape(1, -1) for a in arys]
    return out[0] if len(out) == 1 else out


@_implements(np.broadcast_to)
def _broadcast_to(a, shape, **_):
    shape = tuple(shape)
    return Dual(np.broadcast_to(a.v, shape), np.broadcast_to(a.g, shape + (a.n,)))


@_implements(np.where)
def _where(cond, a, b):
    av, bv = _val(a), _val(b)
    v = np.where(cond, av, bv)
    n = (a if isinstance(a, Dual) else b).n
    ga = a._full(v.shape) if isinstance(a, Dual) else np.zeros(v.shape + (n,))
    gb = b._full(v.shape) if isinstance(b, Dual) else np.zeros(v.shape + (n,))
    return Dual(v, np.where(np.broadcast_to(cond, v.shape)[..., None], ga, gb))


@_implements(np.shape)
def _shape(a):
    return a.v.shape


@_implements(np.ndim)
def _ndim(a):
    return a.v.ndim


# -- the simulation -----------------------------------------------------------------------------------------
def simulate_jacobian(law, p, batch, plant):
    """``model.simulate`` for one parameter vector ``p`` (shape (n,)), with its exact derivatives: returns the
    simulated angle (E, N) and its Jacobian (E, N, n) with respect to ``p``. Rows that diverge (non-finite) get
    the value 10 and a zero Jacobian, as in ``simulate``."""
    p = np.asarray(p, dtype=float)
    n = p.size
    ev = law.evaluator(Dual.seed(p))
    E, N, S = batch.E, batch.N, batch.substeps
    il = plant.inv_length(batch)                # a float, or (E,) with an inertia function
    h = batch.dt / S
    h2, h6 = 0.5 * h, h / 6.0
    # State values (1, E) and tangents (1, E, n). The damping law runs on duals (automatic differentiation of
    # any law); the known terms of the swing equation are differentiated in place (chain rule, two array
    # operations each), which keeps the per-step Python overhead low.
    tv, ov = batch.theta0[None, :].astype(float), batch.omega0[None, :].astype(float)
    tg, og = np.zeros((1, E, n)), np.zeros((1, E, n))
    out_v = np.empty((E, N))
    out_g = np.empty((E, N, n))
    out_v[:, 0], out_g[:, 0] = tv[0], tg[0]
    d = ev.d
    sin, cos = np.sin, np.cos
    linear = plant.linear
    # LengthFitLaw: 1/l = (1/l0) (l0/l), l0/l a dual of the parameters; its tangent adds d theta''/d(1/l) d(1/l)/dp
    inv = getattr(ev, "inv_length", None)
    il_g = None
    inertia = getattr(ev, "inertia", None)     # InertiaLaw: 1/l = m L / (k m L^2 + n) per record, a dual (1, E)
    if inertia is not None:
        from .model import inertia_inv_length
        ild = inertia_inv_length(*inertia, batch, plant)
        il, il_g = ild.v, ild.g
    if inv is not None:
        g0 = np.asarray(il, dtype=float)[..., None] * inv.g             # (1, 1 or E, n)
        il_g = g0 if il_g is None else il_g * inv.v[..., None] + g0
        il = il * inv.v
    gl = plant.g * il
    gl_t = np.asarray(gl, dtype=float)[..., None]   # g/l against the tangents (1, E, n): l may differ per record
    g_ = plant.g

    def f(t_v, t_g, o_v, o_g, a_):
        """theta'' and its tangent."""
        dd = d(Dual(o_v, o_g))
        if linear:
            v, gr = -gl * t_v - dd.v - il * a_, -gl_t * t_g - dd.g
            if il_g is not None:
                gr = gr + (-g_ * t_v - a_)[..., None] * il_g
            return v, gr
        s_, c_ = sin(t_v), cos(t_v)
        ia = il * a_
        gr = (ia * s_ - gl * c_)[..., None] * t_g - dd.g
        if il_g is not None:
            gr = gr + (-g_ * s_ - a_ * c_)[..., None] * il_g
        return -gl * s_ - dd.v - ia * c_, gr

    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(N - 1):
            asub = batch.A_sub[k]
            for s in range(S):
                a0, am, a1 = asub[2 * s], asub[2 * s + 1], asub[2 * s + 2]
                k1v, k1g = f(tv, tg, ov, og, a0)
                t2v, t2g, o2v, o2g = tv + h2 * ov, tg + h2 * og, ov + h2 * k1v, og + h2 * k1g
                k2v, k2g = f(t2v, t2g, o2v, o2g, am)
                t3v, t3g, o3v, o3g = tv + h2 * o2v, tg + h2 * o2g, ov + h2 * k2v, og + h2 * k2g
                k3v, k3g = f(t3v, t3g, o3v, o3g, am)
                t4v, t4g, o4v, o4g = tv + h * o3v, tg + h * o3g, ov + h * k3v, og + h * k3g
                k4v, k4g = f(t4v, t4g, o4v, o4g, a1)
                tv = tv + h6 * (ov + 2.0 * o2v + 2.0 * o3v + o4v)
                tg = tg + h6 * (og + 2.0 * o2g + 2.0 * o3g + o4g)
                ov = ov + h6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
                og = og + h6 * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
            inside = (ov > -60.0) & (ov < 60.0)                 # the speed limit of ``simulate``
            if not inside.all():
                ov, og = np.clip(ov, -60.0, 60.0), og * inside[..., None]
            out_v[:, k + 1], out_g[:, k + 1] = tv[0], tg[0]
    bad = ~np.isfinite(out_v) | ~np.isfinite(out_g).all(axis=-1)
    if bad.any():
        out_v[bad] = 10.0
        out_g[bad] = 0.0
    return out_v, out_g


__all__ = ["Dual", "simulate_jacobian"]
