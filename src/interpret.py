"""Interpretabilidad con Integrated Gradients (Sundararajan et al., 2017), actividad 3.3.

Para una ventana x (L x 13) y una salida escalar f (el logit binario o el logit de una clase):
    IG_i(x) = (x_i - x'_i) * mean_{k=1..S} df/dx_i (x' + (k - 0.5)/S * (x - x'))
con la línea de referencia x' = 0, que tras la normalización z-score es "máquina en su valor medio, sin
errores" (los indicadores de error valen 0). Propiedad de completitud: sum_i IG_i ≈ f(x) - f(x').
"""
import numpy as np
import torch


def integrated_gradients(model, x, model_idx, age, output="bin", cls=None, steps=32, baseline=None):
    """x: (B, L, C) en el dispositivo. output='bin' -> logit binario; output='cls' -> logit de la clase `cls`
    (tensor long (B,)). Devuelve (atribuciones (B, L, C), f(x), f(x')) como arrays de NumPy."""
    model.eval()
    base = torch.zeros_like(x) if baseline is None else baseline

    def f(inp):
        b, c = model(inp, model_idx, age)
        return b if output == "bin" else c.gather(1, cls[:, None]).squeeze(1)

    total = torch.zeros_like(x)
    # cuDNN solo permite el backward de las RNN en modo entrenamiento; se desactiva para usar eval (sin dropout).
    with torch.backends.cudnn.flags(enabled=False):
        for k in range(steps):
            a = (k + 0.5) / steps
            xi = (base + a * (x - base)).detach().requires_grad_(True)
            out = f(xi).sum()
            (g,) = torch.autograd.grad(out, xi)
            total += g
        with torch.no_grad():
            fx, fb = f(x), f(base)
    attr = (x - base) * total / steps
    return attr.detach().cpu().numpy(), fx.detach().cpu().numpy(), fb.detach().cpu().numpy()


def ig_ensemble(models, wt, m, t, L, output="bin", cls=None, steps=32, batch=256):
    """IG del promedio de logits de un ensamble = promedio de los IG de cada miembro (linealidad)."""
    out = []
    dev = wt.device
    for i in range(0, len(m), batch):
        mb = torch.as_tensor(m[i:i + batch], device=dev)
        tb = torch.as_tensor(t[i:i + batch], device=dev)
        x, mi, age = wt.batch(mb, tb, L)
        cb = None if cls is None else torch.as_tensor(cls[i:i + batch], device=dev)
        acc = None
        for model in models:
            a, _, _ = integrated_gradients(model, x, mi, age, output, cb, steps)
            acc = a if acc is None else acc + a
        out.append(acc / len(models))
    return np.concatenate(out, axis=0)
