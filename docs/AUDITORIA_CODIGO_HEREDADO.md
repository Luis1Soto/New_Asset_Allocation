# Auditoría del código heredado

QBAA nació como proyecto universitario de equipo. Este documento clasifica cada
pieza del motor actual. La clasificación es conservadora: si una regla no tiene
una prueba que fije su definición, no se marca como verificada.

Leyenda:

- **(a) Reescrito y verificado con tests.** Hay prueba automática que fija el comportamiento.
- **(b) Corregido.** Se documenta el fallo del código original y el arreglo.
- **(c) Heredado y no verificado de forma independiente.** La regla viene del proyecto original o de una decisión posterior que no se contrastó contra una fuente externa en esta revisión.

## Piotroski

| Pieza | Clase | Nota |
|---|---|---|
| 9 criterios clásicos de Piotroski (2000) | (b) | El legado usaba ROE, margen operativo, deuda/patrimonio y sumaba 2 puntos si P/E < 15. El motor limpio volvió a los 9 criterios de estados financieros. La definición está en `piotroski.CRITERIA` y hay tests de mejora y deterioro. |
| Comparación intertemporal | (b) | El legado hacía `np.roll` sobre un escalar, así que el “periodo previo” era el mismo valor. Ahora se comparan dos periodos reales. |
| Rezago de publicación | (b) | El legado podía usar el trimestre el mismo mes del cierre. El snapshot FactSet usa `period_end + 90 días`. EDGAR usa `filed`. |
| Umbral de 6 criterios y top 8 | (c) | El corte `>= 6` y el top 8 ofensivo vienen de la configuración del proyecto. Los tests comprueban el ranking y el desempate, no que 6 y 8 sean los valores óptimos. |
| Mapeo EDGAR | (a) parcial | Los ratios se derivan de conceptos FT y hay tests de TTM, restatement y conceptos faltantes. Accruals en EDGAR compara CFO con beneficio neto, no CFO por acción con EPS. Eso cambia la semántica respecto del snapshot FactSet. |
| Reportes rancios | (a) | `latest_two_reports` descarta periodos más viejos que `max_report_age_days`. |

Criterios actuales del snapshot FactSet:

1. ROA > 0
2. CFO por acción > 0
3. delta ROA > 0
4. CFO por acción > EPS
5. baja el apalancamiento (`LT Debt/Total Assets`)
6. sube el current ratio
7. no aumentan las acciones
8. sube el margen bruto
9. sube la rotación de activos

## Beta y canario

| Pieza | Clase | Nota |
|---|---|---|
| Beta rolling causal | (b) | El legado calculaba beta con toda la muestra y clasificaba desde el inicio. Ahora cada fecha usa solo la ventana pasada. Hay tests de no look-ahead. |
| Umbrales 0.60 / 0.90 | (c) | Coinciden con el código universitario (`beta <= 0.6`, `beta >= 0.9`). No se reestimaron. |
| Canario = beta >= 0.90 | (b) | En el legado el canario no estaba unificado entre notebooks. Aquí la definición es una sola. |
| Momentum `ret12` y regla de promedio | (c) | Es la regla del código original, no la regla B=1 de Keller. `sma12`, `13612W` y `13612U` están implementados y tienen tests de fórmula, pero la elección por defecto sigue siendo la heredada. |
| Transición stepped | (a) | 100/50/0 según fracción de canarios positivos, con test. |

## Optimizador

| Pieza | Clase | Nota |
|---|---|---|
| Sortino de la serie de cartera | (b) | El legado optimizaba un Sortino que no usaba la covarianza de la cartera. El motor actual maximiza el Sortino de los retornos ponderados. Hay test de que un par compensado tiene downside casi nulo. |
| Semivarianza | (b) | Se usa la media del cuadrado de la desviación negativa de la cartera. Hay test de la fórmula. |
| SLSQP, peso mínimo 5%, un solo activo = 100% | (c) | El solver y el piso de 5% vienen del diseño del proyecto. El test solo comprueba suma 1 y el piso, no la optimalidad global. |
| Ventana de 252 días | (c) | Parámetro heredado, no calibrado en esta revisión. |

## Mangas y calendario

| Pieza | Clase | Nota |
|---|---|---|
| Manga cash / bonos / low beta / sectores | (a) parcial | Hay tests de fallback a caja y de que la manga de bonos no sale de IEF/TIP/BIL. La lista sectorial (GLD, DBC, XLE, UUP, XLP, XLU, XLV, SHY) es una elección del laboratorio, no una réplica verificada de Keller. |
| Calendario 6M original | (c) | El rebalanceo semestral tras 12 meses de calentamiento es el del proyecto. |
| Frecuencias 2W/1M/2M/3M/6M | (a) | `schedule_dates` tiene tests de orden, anclaje a día hábil y offset de timing luck. |
| Deriva de pesos entre rebalanceos | (b) | El legado no modelaba bien la deriva. El backtest mantiene cantidades y deja que los pesos se muevan. Hay test. |

## Métricas y backtest

| Pieza | Clase | Nota |
|---|---|---|
| CAGR, volatilidad, Sharpe, Sortino, drawdown, beta, alpha | (c) | Las fórmulas de `metrics.py` son estándar y se usan en los tests de forma indirecta. No hay un test que congele cada fórmula contra un ejemplo calculado a mano, salvo lo que cubren los tests de backtest. |
| Costos one-way y ejecución al mismo cierre | (b) | Era la convención del motor limpio anterior. Sigue disponible como legado explícito. |
| Costos two-way y cierre siguiente | (a) | Convención nueva, con tests de importe negociado y de retraso de un día. |
| Sesgo de supervivencia | (c) | El universo FactSet y cualquier lista estática de FT siguen sesgados. `UniverseProvider` permite una membresía histórica, pero esa tabla todavía no existe en el repo. |

## Datos

| Pieza | Clase | Nota |
|---|---|---|
| Lector FT de precios y dividendos | (a) | Tests de zona horaria, deduplicación, retorno total y solo lectura. |
| CSV locales | (c) | Quedan solo para `fuente_datos='legacy_csv'`. No son el camino de producción. |
| Snapshot FactSet | (c) | Corte congelado de 2024. Sirve para reproducir el histórico, no como feed. |
| EDGAR de FT | (a) parcial | Point-in-time con `filed`, tests sintéticos. No se contrastó contra el caché real del autor: en este entorno no está `FT_DATA_DIR`. |

## Qué no se afirma

- No se afirma que los umbrales de beta, el top 8 o el corte de F-Score sean los del paper de Keller.
- No se afirma que el CAGR del snapshot legado sea alcanzable con el universo FT actual: faltan precios y fundamentales, según la revisión del autor.
- No se inventó una tabla de membresía histórica.
