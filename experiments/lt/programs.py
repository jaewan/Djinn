"""P1-P5 tensor programs, frozen by protocol v1.3.

These bodies are the SHARED tensor programs. Under v1.3 section 5 / the counting
boundary they are excluded from BOTH arms' counts as identical by construction:
what is counted is each arm's wrapping, not this arithmetic.

Sources are vendored and hash-verified under experiments/lt/sources/:
  two_layer_net_tensor.133e5b6a.py  -> P1, P3
  dynamic_net.133e5b6a.py           -> P4
  polynomial_tensor.4d66ab3f.py     -> P5
P2 is constructed from pinned tensor-view semantics.

Operations are NOT substituted for Djinn's convenience. P3 keeps its transposed
views, clone, boolean-index mutation and in-place updates; P4 keeps its dynamic
loop and weight reuse.
"""


def p1_forward_loss(x, y, w1, w2):
    """P1: two-layer forward and loss. two_layer_net_tensor.133e5b6a.py:43-48."""
    h = x.mm(w1)
    h_relu = h.clamp(min=0)
    y_pred = h_relu.mm(w2)
    loss = (y_pred - y).pow(2).sum()
    return loss


def p2_view_mutation(base, delta, k):
    """P2: view and in-place mutation, from pinned tensor-view semantics."""
    view = base.transpose(0, 1)
    subview = view.narrow(0, 1, k)
    subview.add_(delta)
    return base, view, subview


def p3_training_step(x, y, w1, w2, learning_rate):
    """P3: one manual training step. two_layer_net_tensor.133e5b6a.py:43-62.

    Transposed views, clone, boolean-index mutation and in-place weight updates
    are load-bearing under v1.3 and are not replaced.
    """
    h = x.mm(w1)
    h_relu = h.clamp(min=0)
    y_pred = h_relu.mm(w2)
    loss = (y_pred - y).pow(2).sum()
    grad_y_pred = 2.0 * (y_pred - y)
    grad_w2 = h_relu.t().mm(grad_y_pred)
    grad_h_relu = grad_y_pred.mm(w2.t())
    grad_h = grad_h_relu.clone()
    grad_h[h < 0] = 0
    grad_w1 = x.t().mm(grad_h)
    w1 -= learning_rate * grad_w1
    w2 -= learning_rate * grad_w2
    return loss, w1, w2


def p4_dynamic(x, wi, bi, wm, bm, wo, bo, repetitions):
    """P4: DynamicNet forward. dynamic_net.133e5b6a.py:40-44.

    The original loop is `range(random.randint(0, 3))`; v1.3 makes the count an
    explicit input run at 0 and 3, the endpoints of that range, so no branch is
    chosen for being supported. Linear layers are expressed as the mm+add they
    are, so both arms run identical tensor operations and neither depends on
    nn.Module transport.
    """
    h_relu = (x.mm(wi.t()) + bi).clamp(min=0)
    for _ in range(repetitions):
        h_relu = (h_relu.mm(wm.t()) + bm).clamp(min=0)
    y_pred = h_relu.mm(wo.t()) + bo
    return y_pred


def p5_polynomial(x, y, a, b, c, d):
    """P5: polynomial forward and loss. polynomial_tensor.4d66ab3f.py.

    Temporal-validity control only. Under v1.3 section 7 it cannot rescue a
    failure on P1-P4.
    """
    y_pred = a + b * x + c * x ** 2 + d * x ** 3
    loss = (y_pred - y).pow(2).sum()
    return loss
