"""Intervalos de confianza por bootstrap, test de McNemar y corrección de Holm
(sección 5.3.1 del notebook).
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .modelos import RANDOM_STATE


# 5.3.1 IC por bootstrap y McNemar con Holm (como Rasol Al Saidat et al., 2026)
# No sirven para elegir el modelo (eso ya se hizo con la validación cruzada): solo dicen cuánta
# confianza merecen las diferencias que se ven en el test.


def _metricas(y_t, y_p):
    return {"Accuracy": accuracy_score(y_t, y_p), "Precision": precision_score(y_t, y_p, zero_division=0),
            "Recall": recall_score(y_t, y_p, zero_division=0), "F1-Score": f1_score(y_t, y_p, zero_division=0)}


def intervalo_bootstrap(y_t, y_p, grupos=None, n_boot=2000, seed=RANDOM_STATE):
    """IC del 95 % por percentiles; con 'grupos' se remuestrean grupos completos."""
    rng = np.random.RandomState(seed)
    if grupos is None:
        unidades = [np.array([i]) for i in range(len(y_t))]
    else:
        _, inversa = np.unique(grupos, return_inverse=True)
        unidades = [np.where(inversa == g)[0] for g in range(inversa.max() + 1)]
    muestras = []
    for _ in range(n_boot):
        idx = np.concatenate([unidades[k] for k in rng.randint(0, len(unidades), len(unidades))])
        muestras.append(_metricas(y_t[idx], y_p[idx]))
    muestras = pd.DataFrame(muestras)
    return muestras.quantile(0.025), muestras.quantile(0.975)


def mcnemar_exacto(y_t, pred_a, pred_b):
    """b = SMS que solo A acierta; c = SMS que solo B acierta. Test binomial exacto sobre b y c."""
    b = int(((pred_a == y_t) & (pred_b != y_t)).sum())
    c = int(((pred_a != y_t) & (pred_b == y_t)).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


def holm(p_valores):
    """Corrección de Holm-Bonferroni para comparaciones múltiples."""
    p = np.asarray(p_valores, dtype=float)
    orden = np.argsort(p)
    ajustados = np.empty_like(p)
    acumulado = 0.0
    for rango, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (len(p) - rango) * p[i]))
        ajustados[i] = acumulado
    return ajustados
