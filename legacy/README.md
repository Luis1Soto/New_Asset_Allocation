# Código y notebooks legados

Estos archivos se conservan solo como referencia histórica. **No** deben usarse para investigación nueva.

- `Functions1.py`: motor original con look-ahead en beta, Piotroski roto (`np.roll` sobre escalares), Sortino sin covarianzas, `bfill` y calendario con fines de semana.
- `notebooks/`: Explanation, Notebook_lista, Final Results y All tickers. El canario no estaba unificado y varias celdas dependían de descargas en vivo.
- `prices_close_unadjusted.pkl`: precios `Close` sin dividendos.

El motor vigente está en `src/qbaa` y las notebooks guiadas en `notebooks/`.
