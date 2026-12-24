"""Backpropagation through the output-error simulation, and an Adam trainer on mini-batches of rollout windows.

This is the training loop of deep learning applied to the damping laws, with the exact gradient of the discrete
model (discretise, then differentiate), so the loss is exactly the objective (22)-(23) that ``model.fit_lm``
minimises:

* ``Var`` - reverse-mode automatic differentiation for NumPy code (a tape): the counterpart of ``autodiff.Dual``.
  It implements the same NumPy protocols, so the damping laws of ``model.py`` run on it unchanged; ``backward``
  propagates a cotangent from an output to the parameters (vector-Jacobian product).
* ``loss_and_grad`` - backpropagation through time: the forward RK4 recursion stores its stage states; the
  backward pass runs the discrete adjoint of every RK4 step from the last sample to the first (the transpose of
  the tangent recursion of ``autodiff.simulate_jacobian``), and yields the adjoint mu of the damping force at
  every stage. The damping law is then differentiated once, over all stage speeds at once, by the tape: the
  gradient is sum_i mu_i d d(omega_i; p) / dp. The cost is about three simulations, whatever the number of
  parameters (forward mode: one simulation with n tangents).
* ``fit_adam`` - Adam (Kingma & Ba) on shuffled mini-batches of windows (or records), cosine learning-rate decay,
  optional clipping of the gradient norm, and early stopping on the validation windows (the parameters of the
  lowest validation loss are kept).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable, Sequence

import numpy as np

_HANDLED: dict = {}


def _val(x):
    return x.v if isinstance(x, Var) else x


def _unbroadcast(g: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum a gradient over the axes broadcasting added, back to ``shape``."""
    g = np.asarray(g, dtype=float)
    if g.shape == shape:
        return g
    extra = g.ndim - len(shape)
    if extra > 0:
        g = g.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, s in enumerate(shape) if s == 1 and g.shape[i] != 1)
    if axes:
        g = g.sum(axis=axes, keepdims=True)
    return np.broadcast_to(g, shape) if g.shape != shape else g


def _is_basic(idx) -> bool:
    idx = idx if isinstance(idx, tuple) else (idx,)
    return all(i is None or i is Ellipsis or isinstance(i, (int, np.integer, slice)) for i in idx)


class Var:
    """A value ``v`` on the tape: ``parents`` are (input Var, vector-Jacobian product) pairs."""

    __slots__ = ("v", "parents")
    __array_priority__ = 1000

    def __init__(self, v, parents=()):
        self.v = v if type(v) is np.ndarray else np.asarray(v, dtype=float)
        self.parents = parents

    @property
    def shape(self):
        return self.v.shape

    @property
    def ndim(self) -> int:
        return self.v.ndim

    def __len__(self):
        return len(self.v)

    def __array__(self, *args, **kwargs):
        raise TypeError("Var: converting to a plain array would drop the derivatives (use .v)")

    def __repr__(self):
        return f"Var(shape={self.shape})"

    def __getitem__(self, idx):
        shp = self.v.shape
        basic = _is_basic(idx)

        def vjp(g):
            out = np.zeros(shp)
            if basic:
                out[idx] = g
            else:
                np.add.at(out, idx, g)
            return out
        return Var(self.v[idx], ((self, vjp),))

    def __setitem__(self, idx, value):
        raise TypeError("Var: in-place assignment is not differentiable here (build a new array)")

    def reshape(self, *shape):
        shp = self.v.shape
        return Var(self.v.reshape(*shape), ((self, lambda g: np.reshape(g, shp)),))

    def sum(self, axis=None, keepdims=False):
        return _sum(self, axis, keepdims)

    def max(self, axis=None, keepdims=False):
        return _max(self, axis, keepdims)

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
        if isinstance(k, Var):
            raise TypeError("Var ** Var is not implemented")
        x = self.v
        return Var(x ** k, ((self, lambda g: g * k * x ** (k - 1)),))

    def __matmul__(self, o):
        return _matmul(self, o)

    def __rmatmul__(self, o):
        return _matmul(o, self)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs.get("out") is not None:
            return NotImplemented
        fn = _UFUNCS.get(ufunc)
        if fn is None:
            raise TypeError(f"Var: ufunc {ufunc.__name__} is not implemented")
        return fn(*inputs)

    def __array_function__(self, func, types, args, kwargs):
        fn = _HANDLED.get(func)
        if fn is None:
            raise TypeError(f"Var: {func.__name__} is not implemented")
        return fn(*args, **kwargs)


def _node(v, *pairs):
    return Var(v, tuple((a, f) for a, f in pairs if isinstance(a, Var)))


def _add(a, b):
    return _node(_val(a) + _val(b), (a, lambda g: g), (b, lambda g: g))


def _neg(a):
    return Var(-a.v, ((a, lambda g: -g),)) if isinstance(a, Var) else -a


def _mul(a, b):
    av, bv = _val(a), _val(b)
    return _node(av * bv, (a, lambda g: g * bv), (b, lambda g: g * av))


def _div(a, b):
    av, bv = _val(a), _val(b)
    v = av / bv
    return _node(v, (a, lambda g: g / bv), (b, lambda g: -g * v / bv))


def _unary(f, df):
    def op(a):
        v = f(a.v)
        d = df(a.v, v)
        return Var(v, ((a, lambda g: g * d),))
    return op


def _select(pick_a):
    def op(a, b):
        av, bv = _val(a), _val(b)
        v = np.where(pick_a(av, bv), av, bv)
        take = np.broadcast_to(pick_a(av, bv), v.shape)
        return _node(v, (a, lambda g: g * take), (b, lambda g: g * ~take))
    return op


def _matmul(a, b):
    av, bv = _val(a), _val(b)
    return _node(np.matmul(av, bv), (a, lambda g: np.matmul(g, np.swapaxes(bv, -1, -2))),
                 (b, lambda g: np.matmul(np.swapaxes(av, -1, -2), g)))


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


def _implements(func):
    def deco(f):
        _HANDLED[func] = f
        return f
    return deco


def _axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    return tuple(x % ndim for x in axis) if isinstance(axis, tuple) else (axis % ndim,)


@_implements(np.sum)
def _sum(a, axis=None, keepdims=False, **_):
    ax, shp = _axes(axis, a.v.ndim), a.v.shape

    def vjp(g):
        return np.broadcast_to(g if keepdims else np.expand_dims(g, ax), shp)
    return Var(a.v.sum(axis=ax, keepdims=keepdims), ((a, vjp),))


@_implements(np.max)
def _max(a, axis=None, keepdims=False, **_):
    if axis is None:
        raise TypeError("Var: max over all axes is not implemented")
    ax = axis % a.v.ndim
    i = np.expand_dims(a.v.argmax(axis=ax), ax)
    v = np.take_along_axis(a.v, i, ax)
    shp = a.v.shape

    def vjp(g):
        out = np.zeros(shp)
        np.put_along_axis(out, i, g if keepdims else np.expand_dims(g, ax), ax)
        return out
    return Var(v if keepdims else np.squeeze(v, ax), ((a, vjp),))


@_implements(np.clip)
def _clip(a, a_min=None, a_max=None, **_):
    inside = np.ones(a.v.shape, dtype=bool)
    if a_min is not None:
        inside &= a.v > a_min
    if a_max is not None:
        inside &= a.v < a_max
    return Var(np.clip(a.v, a_min, a_max), ((a, lambda g: g * inside),))


@_implements(np.concatenate)
def _concatenate(arrays, axis=0, **_):
    vals = [_val(x) for x in arrays]
    ax = axis % np.ndim(vals[0])
    cuts = np.cumsum([np.shape(x)[ax] for x in vals])[:-1]
    pairs = []
    for k, x in enumerate(arrays):
        if isinstance(x, Var):
            pairs.append((x, lambda g, k=k: np.split(g, cuts, axis=ax)[k]))
    return Var(np.concatenate(vals, axis=ax), tuple(pairs))


@_implements(np.cumsum)
def _cumsum(a, axis=None, **_):
    if axis is None:
        raise TypeError("Var: cumsum needs an axis")
    ax = axis % a.v.ndim
    return Var(np.cumsum(a.v, axis=ax), ((a, lambda g: np.flip(np.cumsum(np.flip(g, ax), axis=ax), ax)),))


@_implements(np.diff)
def _diff(a, n=1, axis=-1, **_):
    if n != 1:
        raise TypeError("Var: only first differences are implemented")
    ax, shp = axis % a.v.ndim, a.v.shape

    def vjp(g):
        out = np.zeros(shp)
        hi = [slice(None)] * len(shp)
        lo = [slice(None)] * len(shp)
        hi[ax], lo[ax] = slice(1, None), slice(None, -1)
        out[tuple(hi)] += g
        out[tuple(lo)] -= g
        return out
    return Var(np.diff(a.v, axis=ax), ((a, vjp),))


@_implements(np.transpose)
def _transpose(a, axes=None):
    axes = tuple(range(a.v.ndim))[::-1] if axes is None else tuple(x % a.v.ndim for x in axes)
    inv = tuple(np.argsort(axes))
    return Var(a.v.transpose(axes), ((a, lambda g: np.transpose(g, inv)),))


@_implements(np.atleast_2d)
def _atleast_2d(*arys):
    out = [a if a.v.ndim >= 2 else a.reshape(1, -1) for a in arys]
    return out[0] if len(out) == 1 else out


@_implements(np.broadcast_to)
def _broadcast_to(a, shape, **_):
    return Var(np.broadcast_to(a.v, tuple(shape)), ((a, lambda g: g),))


@_implements(np.where)
def _where(cond, a, b):
    v = np.where(cond, _val(a), _val(b))
    c = np.broadcast_to(cond, v.shape)
    return _node(v, (a, lambda g: g * c), (b, lambda g: g * ~c))


@_implements(np.shape)
def _shape(a):
    return a.v.shape


@_implements(np.ndim)
def _ndim(a):
    return a.v.ndim


def backward(out: Var, cotangent, leaf: Var) -> np.ndarray:
    """Vector-Jacobian product: the gradient of sum(cotangent * out) with respect to ``leaf``."""
    order, seen, stack = [], set(), [(out, False)]
    while stack:                                    # post-order depth-first search: inputs before outputs
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        stack.extend((p, False) for p, _ in node.parents if id(p) not in seen)
    grads = {id(out): np.broadcast_to(np.asarray(cotangent, dtype=float), out.v.shape)}
    for node in reversed(order):
        g = grads.get(id(node))
        if g is None or node is leaf:
            continue
        for p, vjp in node.parents:
            c = _unbroadcast(vjp(g), p.v.shape)
            grads[id(p)] = grads[id(p)] + c if id(p) in grads else c
    return np.array(grads.get(id(leaf), np.zeros(leaf.v.shape)))


# -- backpropagation through the simulation ----------------------------------------------------------------
def _law_speed_derivative(law, p, om: np.ndarray, chunk: int) -> np.ndarray:
    """d d(omega) / d omega of the law at the speeds ``om`` (any shape), by a one-tangent dual."""
    from .autodiff import Dual
    ev = law.evaluator(p[None])
    flat = om.ravel()
    out = np.empty_like(flat)
    for i in range(0, flat.size, chunk):
        x = flat[i:i + chunk][None]
        out[i:i + chunk] = ev.d(Dual(x, np.ones(x.shape + (1,)))).g[0, :, 0]
    return out.reshape(om.shape)


def _law_vjp(law, p, om: np.ndarray, mu: np.ndarray, chunk: int) -> np.ndarray:
    """sum_i mu_i d d(om_i; p) / dp by the tape (reverse mode), over chunks of speeds."""
    flat_o, flat_m = om.ravel(), mu.ravel()
    g = np.zeros(p.size)
    for i in range(0, flat_o.size, chunk):
        P = Var(p[None])
        d = law.evaluator(P).d(flat_o[i:i + chunk][None])
        g += backward(d, flat_m[i:i + chunk][None], P)[0]
    return g


def loss_and_grad(law, p, batch, plant, *, sigma: float, lam: float = 0.0, chunk: int = 100_000):
    """Objective J(p) of eqs. (22)-(23) on ``batch`` (as ``model.Objective``) and its exact gradient, by
    backpropagation through the RK4 recursion. Returns (J, gradient (n,), simulated angle (E, N))."""
    p = np.asarray(p, dtype=float).ravel()
    ev = law.evaluator(p[None])
    E, N, S = batch.E, batch.N, batch.substeps
    il = plant.inv_length(batch)            # a float, or (E,) with an inertia function (fixed here)
    gl = plant.g * il
    h = batch.dt / S
    h2, h6 = 0.5 * h, h / 6.0
    d = ev.d
    linear = plant.linear
    sin, cos = np.sin, np.cos
    TH = np.empty((N - 1, S, 4, E))         # stage angles and speeds of every RK4 step
    OM = np.empty((N - 1, S, 4, E))
    inside = np.ones((N - 1, E), dtype=bool)
    out = np.empty((E, N))
    th = batch.theta0[None, :].astype(float)
    om = batch.omega0[None, :].astype(float)
    out[:, 0] = th[0]

    if linear:
        def f(t_, o_, a_):
            return -gl * t_ - d(o_) - il * a_
    else:
        def f(t_, o_, a_):
            return -gl * sin(t_) - d(o_) - il * a_ * cos(t_)
    A_sub = batch.A_sub
    with np.errstate(over="ignore", invalid="ignore"):
        for n in range(N - 1):              # the forward pass: model.simulate, keeping the stage states
            asub = A_sub[n]
            for s in range(S):
                a0, am, a1 = asub[2 * s], asub[2 * s + 1], asub[2 * s + 2]
                k1o = f(th, om, a0)
                t2, o2 = th + h2 * om, om + h2 * k1o
                k2o = f(t2, o2, am)
                t3, o3 = th + h2 * o2, om + h2 * k2o
                k3o = f(t3, o3, am)
                t4, o4 = th + h * o3, om + h * k3o
                k4o = f(t4, o4, a1)
                TH[n, s, 0], TH[n, s, 1], TH[n, s, 2], TH[n, s, 3] = th[0], t2[0], t3[0], t4[0]
                OM[n, s, 0], OM[n, s, 1], OM[n, s, 2], OM[n, s, 3] = om[0], o2[0], o3[0], o4[0]
                th = th + h6 * (om + 2.0 * o2 + 2.0 * o3 + o4)
                om = om + h6 * (k1o + 2.0 * k2o + 2.0 * k3o + k4o)
            inside[n] = (om[0] > -60.0) & (om[0] < 60.0)
            np.clip(om, -60.0, 60.0, out=om)
            out[:, n + 1] = th[0]
    good = np.isfinite(out).all(axis=1) & np.isfinite(OM).all(axis=(0, 1, 2))
    out[~np.isfinite(out)] = 10.0
    w = batch.weight / sigma
    r = (out - batch.Y) * w
    J = float(np.sum(r * r))
    G = 2.0 * r * w * good[:, None]         # dJ / d theta_n; diverged windows get no gradient (as in simulate)
    if not good.all():
        TH[:, :, :, ~good] = 0.0
        OM[:, :, :, ~good] = 0.0
    # partial derivatives of theta'' = f(theta, omega, a) at every stage
    if linear:
        FT = np.full(TH.shape, -gl)
    else:
        AS = np.stack([A_sub[:, 0:2 * S:2], A_sub[:, 1:2 * S:2], A_sub[:, 1:2 * S:2], A_sub[:, 2:2 * S + 1:2]], axis=2)
        FT = -gl * np.cos(TH) + il * AS * np.sin(TH)
    FO = -_law_speed_derivative(law, p, OM, chunk)
    MU = np.empty_like(OM)                  # adjoint of the damping force at every stage
    lt, lo = np.zeros(E), np.zeros(E)
    for n in range(N - 2, -1, -1):          # the backward pass: adjoint of every RK4 step, last to first
        lt = lt + G[:, n + 1]
        lo = lo * inside[n]
        for s in range(S - 1, -1, -1):
            ft, fo = FT[n, s], FO[n, s]
            k1b, k2b, k3b, k4b = h6 * lo, 2.0 * h6 * lo, 2.0 * h6 * lo, h6 * lo
            o2b, o3b, o4b = 2.0 * h6 * lt, 2.0 * h6 * lt, h6 * lt
            tb, ob = lt, lo + h6 * lt
            t4b = k4b * ft[3]                       # stage 4: k4 = f(theta + h o3, omega + h k3)
            o4b = o4b + k4b * fo[3]
            tb, o3b = tb + t4b, o3b + h * t4b
            ob, k3b = ob + o4b, k3b + h * o4b
            t3b = k3b * ft[2]                       # stage 3: k3 = f(theta + h/2 o2, omega + h/2 k2)
            o3b = o3b + k3b * fo[2]
            tb, o2b = tb + t3b, o2b + h2 * t3b
            ob, k2b = ob + o3b, k2b + h2 * o3b
            t2b = k2b * ft[1]                       # stage 2: k2 = f(theta + h/2 omega, omega + h/2 k1)
            o2b = o2b + k2b * fo[1]
            tb, ob = tb + t2b, ob + h2 * t2b
            ob, k1b = ob + o2b, k1b + h2 * o2b
            tb, ob = tb + k1b * ft[0], ob + k1b * fo[0]      # stage 1: k1 = f(theta, omega)
            MU[n, s, 0], MU[n, s, 1], MU[n, s, 2], MU[n, s, 3] = -k1b, -k2b, -k3b, -k4b
            lt, lo = tb, ob
    grad = _law_vjp(law, p, OM, MU, chunk)
    if lam > 0:                             # regulariser lam * sum(R^2)
        P = Var(p[None])
        reg = law.regularization(P)
        if isinstance(reg, Var) and reg.v.shape[1]:
            J += lam * float(np.sum(reg.v ** 2))
            grad += backward(reg, 2.0 * lam * reg.v, P)[0]
    return J, grad, out


# -- Adam ----------------------------------------------------------------------------------------------------
@dataclass
class AdamSettings:
    epochs: int = 100
    batch_size: int = 32            # windows (or records) per step; 0 = all (full-batch Adam)
    lr: float = 1e-2                # initial learning rate; cosine decay to lr * lr_final_factor
    lr_final_factor: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    clip_norm: float = 0.0          # >0: gradients with a larger norm are scaled down to it
    patience: int = 0               # >0: stop when the validation loss has not improved for this many epochs
    val_every: int = 1              # epochs between validation losses
    seed: int = 0


@dataclass
class AdamResult:
    p: np.ndarray
    objective: float                # J on all training windows at p
    steps: int
    epochs: int
    seconds: float
    history: list[float] = field(default_factory=list)          # mean mini-batch loss of every epoch
    val_history: list[float] = field(default_factory=list)
    best_epoch: int = 0


def fit_adam(law, p0, records: Sequence, plant, *, sigma: float, lam: float = 0.0, substeps: int = 2,
             val_records: Sequence | None = None, settings: AdamSettings = AdamSettings(), label: str = "",
             progress: Callable[[int, int, float, float | None], None] | None = None) -> AdamResult:
    """Adam on mini-batches of ``records`` (rollout windows or whole records): every step backpropagates the
    loss of one shuffled mini-batch (``loss_and_grad``; each batch is normalised like the whole objective, so the
    loss has its scale). The learning rate decays from ``lr`` to ``lr * lr_final_factor`` (cosine). With
    ``val_records`` the loss on them is computed every ``val_every`` epochs and the parameters of its lowest
    value are returned (early stopping with ``patience``); without, the last parameters.
    ``progress(epoch, epochs, train_loss, val_loss)`` is called after every epoch."""
    from .model import Batch, Objective
    st = settings
    t0 = time.perf_counter()
    rng = np.random.default_rng(st.seed)
    records = list(records)
    p = np.asarray(p0, dtype=float).copy()
    m, v = np.zeros_like(p), np.zeros_like(p)
    bs = len(records) if st.batch_size <= 0 else min(st.batch_size, len(records))
    per_epoch = math.ceil(len(records) / bs)
    total = max(1, st.epochs * per_epoch)
    val_obj = Objective(law, Batch(val_records, substeps), plant, sigma=sigma, lam=lam) if val_records else None
    best = (math.inf, p.copy(), 0)
    history, val_history = [], []
    step, since = 0, 0
    epoch = 0
    for epoch in range(1, st.epochs + 1):
        order = rng.permutation(len(records))
        losses = []
        for i in range(0, len(records), bs):
            batch = Batch([records[k] for k in order[i:i + bs]], substeps)
            J, g, _ = loss_and_grad(law, p, batch, plant, sigma=sigma, lam=lam)
            if not (np.isfinite(J) and np.all(np.isfinite(g))):
                continue
            losses.append(J)
            if st.clip_norm > 0:
                norm = float(np.linalg.norm(g))
                if norm > st.clip_norm:
                    g = g * (st.clip_norm / norm)
            step += 1
            lr = st.lr * (st.lr_final_factor + (1.0 - st.lr_final_factor)
                          * 0.5 * (1.0 + math.cos(math.pi * min(step - 1, total) / total)))
            m = st.beta1 * m + (1.0 - st.beta1) * g
            v = st.beta2 * v + (1.0 - st.beta2) * g * g
            mh = m / (1.0 - st.beta1 ** step)
            vh = v / (1.0 - st.beta2 ** step)
            p = p - lr * mh / (np.sqrt(vh) + st.eps)
        history.append(float(np.mean(losses)) if losses else math.nan)
        vl = None
        if val_obj is not None and (epoch % max(st.val_every, 1) == 0 or epoch == st.epochs):
            vl = float(val_obj.value(p[None])[0])
            val_history.append(vl)
            if vl < best[0]:
                best, since = (vl, p.copy(), epoch), 0
            else:
                since += max(st.val_every, 1)
        if progress is not None:
            progress(epoch, st.epochs, history[-1], vl)
        if st.patience > 0 and val_obj is not None and since >= st.patience:
            break
    if val_obj is not None and best[1] is not None and math.isfinite(best[0]):
        p, best_epoch = best[1], best[2]
    else:
        best_epoch = epoch
    full = Objective(law, Batch(records, substeps), plant, sigma=sigma, lam=lam)
    return AdamResult(p=p, objective=float(full.value(p[None])[0]), steps=step, epochs=epoch,
                      seconds=time.perf_counter() - t0, history=history, val_history=val_history,
                      best_epoch=best_epoch)


__all__ = ["AdamResult", "AdamSettings", "Var", "backward", "fit_adam", "loss_and_grad"]
