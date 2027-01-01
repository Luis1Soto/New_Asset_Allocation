"""Normalización de tickers y conjuntos reservados.

Los ETF de mercado, benchmark y mangas no son acciones candidatas.
Los alias de clase (BRK.B / BRK-B / BRKB) se unifican a la forma del panel local.
"""

from __future__ import annotations

# Mercado, benchmark y ETF de mangas. Nunca entran al universo invertible.
TICKERS_RESERVADOS: frozenset[str] = frozenset(
    {
        "SPY",
        "BIL",
        "IEF",
        "TIP",
        "GLD",
        "DBC",
        "XLE",
        "UUP",
        "XLP",
        "XLU",
        "XLV",
        "SHY",
        "CASH",
        "^GSPC",
    }
)

# Forma canónica usada por Data/prices.csv y los Excel FactSet.
ALIAS_TICKERS: dict[str, str] = {
    "BRK.B": "BRK-B",
    "BRKB": "BRK-B",
    "BRK/B": "BRK-B",
    "BRK B": "BRK-B",
    "BRK-B": "BRK-B",
    "BF.B": "BF-B",
    "BFB": "BF-B",
    "BF-B": "BF-B",
}


def alias_de_carpeta(ticker: object) -> tuple[str, ...]:
    """Nombres de carpeta FT que pueden guardar el mismo emisor."""
    canon = normalizar_ticker(ticker)
    nombres = {canon, str(ticker).strip().upper()}
    for alias, destino in ALIAS_TICKERS.items():
        if destino == canon:
            nombres.add(alias)
            nombres.add(alias.replace(".", "-"))
            nombres.add(alias.replace("-", "."))
            nombres.add(alias.replace("-", "").replace(".", ""))
    return tuple(sorted(n for n in nombres if n))


def normalizar_ticker(ticker: object) -> str:
    """Devuelve el ticker canónico en mayúsculas, resolviendo alias conocidos."""
    if ticker is None:
        return ""
    raw = str(ticker).strip().upper()
    if not raw:
        return ""
    if raw in ALIAS_TICKERS:
        return ALIAS_TICKERS[raw]
    # BRK.B ya cubierto; también aceptar punto como separador de clase.
    dotted = raw.replace(".", "-").replace("/", "-").replace(" ", "-")
    if dotted in ALIAS_TICKERS:
        return ALIAS_TICKERS[dotted]
    return ALIAS_TICKERS.get(raw, raw)


def normalizar_columnas(tickers) -> list[str]:
    return [normalizar_ticker(t) for t in tickers]


def es_reservado(ticker: object, extra: set[str] | frozenset[str] | None = None) -> bool:
    canon = normalizar_ticker(ticker)
    if canon in TICKERS_RESERVADOS:
        return True
    if extra and canon in {normalizar_ticker(t) for t in extra}:
        return True
    return False


def universo_invertible(
    candidatos: list[str] | tuple[str, ...] | set[str],
    reservados: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Filtra el universo de acciones: alias normalizados y sin ETF reservados."""
    bloqueados = set(TICKERS_RESERVADOS)
    if reservados:
        bloqueados.update(normalizar_ticker(t) for t in reservados)
    out: list[str] = []
    seen: set[str] = set()
    for ticker in candidatos:
        canon = normalizar_ticker(ticker)
        if not canon or canon in bloqueados or canon in seen:
            continue
        seen.add(canon)
        out.append(canon)
    return sorted(out)
