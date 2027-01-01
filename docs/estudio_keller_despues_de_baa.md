# Guía de estudio: Keller después de Bold Asset Allocation

Esta nota sirve para retomar la investigación de asset allocation con orden. QBAA nació como una variante de **Bold Asset Allocation (BAA, Keller 2022)**. Después de BAA, Keller publicó **Hybrid Asset Allocation (HAA, 2023)** precisamente porque BAA resultó demasiado complejo y demasiado defensivo. Conviene entender esa secuencia antes de seguir modificando QBAA.

## 1. El hilo de Keller, en orden

Keller no empieza en BAA. Cada paper añade una pieza:

| Año | Estrategia | Idea que deja |
|---|---|---|
| 2012 | FAA | Momentum generalizado: retorno, volatilidad, correlación |
| 2016 | PAA | Protección por *breadth*: cuántos activos tienen momentum malo |
| 2017 | VAA | Momentum rápido **13612W** y crash protection más agresiva |
| 2018 | DAA | Universo **canario** separado del universo ofensivo |
| 2019 | LAA | Timing más lento, menos rotación |
| 2021 | RAA | Momentum perezoso + filtro de tendencia de crecimiento |
| 2022 | BAA | Combina SMA12 lento, 13612W rápido, canario con B=1 y universo defensivo rico |
| 2023 | HAA | Simplifica BAA: un solo canario (TIP) + dual momentum |

QBAA tomó de BAA la idea de tres universos, pero cambió piezas importantes: el canario pasó a ser un conjunto de acciones de beta alta, la selección ofensiva pasó a Piotroski, y el rebalanceo pasó de mensual a semestral. Esas decisiones hay que evaluarlas por separado, no como si QBAA fuera BAA.

## 2. Qué hace BAA, con precisión

BAA-G12 (versión balanceada):

1. Canario: SPY, VWO, VEA, BND.
2. Momentum canario: **13612W**  
   `12*r1 + 4*r3 + 2*r6 + 1*r12`, con `rk = p0/pk - 1`.
3. Si **cualquier** canario tiene 13612W negativo (B=1), se va 100% a defensivo.
4. Ofensivo: top 6 por **SMA12** = `p0 / media(p0...p12) - 1`.
5. Defensivo: top 3 de un universo de bonos + DBC; si el SMA12 es peor que BIL, esa parte va a caja.
6. Pesos iguales, rebalanceo **mensual**.

Consecuencia empírica reportada por Keller: BAA pasa cerca del 60% del tiempo en defensivo. Eso protege en crashes de acciones, pero duele cuando suben las tasas y los bonos también caen (2022).

El código legado de QBAA **no** implementaba BAA. Usaba la media de 12 retornos mensuales, un canario de acciones, y una regla de promedio. Por eso las notebooks comparan `ret12`, `SMA12` y `13612W` en lugar de mezclarlos.

## 3. Por qué BAA se complicó

Tres críticas aparecen una y otra vez, también en réplicas independientes:

1. **Apilamiento de filtros.** PAA, VAA y DAA ya funcionaban por separado. BAA junta canario nuevo, 13612W, B=1, SMA12, universo defensivo ampliado y reemplazo por caja. Cada pieza puede estar justificada; juntas aumentan el riesgo de sobreajuste.
2. **Universo a medida.** Elegir exactamente qué ETFs entran al ofensivo y al defensivo después de ver el backtest es otra fuente de sobreajuste.
3. **Sesgo defensivo en un régimen de tasas al alza.** Un modelo que vive en bonos y caja sufre cuando el crash no es de acciones sino de duración.

Nada de esto invalida el momentum ni el canario. Sí obliga a no tratar el backtest de BAA (ni el de QBAA) como una expectativa de rentabilidad futura.

## 4. Qué cambia HAA (2023)

HAA es la respuesta de Keller y Keuning a esas críticas:

- Un solo canario: **TIP**. Si el momentum de TIP es malo, el entorno de yields/inflación es hostil.
- Momentum único: media simple de retornos a 1, 3, 6 y 12 meses.
- Ofensivo diversificado (acciones EE.UU., internacional, emergente, REIT, commodities, Treasuries).
- Dual momentum: el activo tiene que ser fuerte en relativo **y** positivo en absoluto; si no, esa fracción va a IEF o caja.
- Tiempo en defensivo mucho menor que BAA (alrededor de 17% frente a ~57%).
- Menos rotación.

Complicaciones propias de HAA:

- TIP no existe antes de 1997; el tramo antiguo usa series simuladas.
- El filtro TIP fue muy útil en 2022 y más irregular en otros periodos.
- Sigue siendo un modelo táctico mensual, fiscalmente ineficiente.

Para retomar QBAA, HAA deja una lección práctica: **menos piezas, cada una con un trabajo claro**. Un canario de 60 acciones de beta alta no es el canario de Keller. Puede funcionar como termómetro de equity, pero hay que medirlo, no asumirlo.

## 5. Cómo encaja QBAA limpio

La versión limpia de este repositorio no intenta “arreglar” BAA para ganar al S&P. Hace otra cosa:

- Conserva la arquitectura QBAA (canario → régimen → Piotroski o defensivo → pesos).
- Quita look-ahead, errores de Piotroski, Sortino mal especificado y backtest en días calendario.
- Deja interruptores para estudiar, no para optimizar a posteriori:
  - momentum canario `ret12` / `sma12` / `13612w`
  - regla `average` / `breadth_b1`
  - caja BIL opcional en defensivo
  - costos y rezago de publicación

Orden recomendado de reanudación:

1. Notebook 01: entender qué datos hay y qué sesgos traen.
2. Notebook 02: ver cuándo el canario manda a defensivo con cada momentum.
3. Notebook 03: auditar el F-Score sin atajos.
4. Notebook 04: leer el backtest con costos, supervivencia y sensibilidad.
5. Solo después, si hace falta, diseñar una variante HAA-like (canario TIP, dual momentum, rebalanceo mensual) como experimento nuevo, no como parche silencioso de QBAA.

## 6. Lecturas

- Keller, W. J. (2022). *Relative and Absolute Momentum in Times of Rising/Low Yields: Bold Asset Allocation (BAA)*. SSRN 4166845.
- Keller, W. J. y Keuning, J. W. (2023). *Dual and Canary Momentum with Rising Yields/Inflation: Hybrid Asset Allocation (HAA)*. SSRN 4346906.
- Keller, W. J. y Keuning, J. W. (2018/2021). *Defensive Asset Allocation (DAA)*.
- Keller, W. J. y Keuning, J. W. (2017). *Vigilant Asset Allocation (VAA)*.
- Piotroski, J. (2000). *Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers*.
- Allocate Smartly, notas de réplica de BAA (2022) y HAA (2023): útiles por las críticas de sobreajuste y de datos TIP, no como oráculo de rentabilidad.

## 7. Qué no hacer al retomar

- No recalcular betas con toda la muestra.
- No usar un fundamental el mismo día del cierre de trimestre.
- No mezclar Close y Adj Close.
- No elegir el momentum o el umbral de beta mirando el CAGR final.
- No comparar contra un benchmark de precio si la cartera usa retorno total, ni al revés.
- No ocultar el sesgo de supervivencia del universo FactSet 2024.
