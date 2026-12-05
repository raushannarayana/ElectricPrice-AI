"""Configurable target markets. Official-source adapters exist only where a documented API is used."""

MARKETS: dict[str, dict] = {
    "DE_LU": dict(name="Germany-Luxembourg (day-ahead)", currency="EUR", price_unit="EUR/MWh", tz="Europe/Berlin",
                  holidays="DE", lat=51.16, lon=10.45, entsoe_domain="10Y1001A1001A82H",
                  source="ENTSO-E Transparency Platform (documented REST API, free token required)"),
    "FR": dict(name="France (day-ahead)", currency="EUR", price_unit="EUR/MWh", tz="Europe/Paris", holidays="FR",
               lat=46.6, lon=2.5, entsoe_domain="10YFR-RTE------C", source="ENTSO-E Transparency Platform"),
    "ES": dict(name="Spain (day-ahead)", currency="EUR", price_unit="EUR/MWh", tz="Europe/Madrid", holidays="ES",
               lat=40.4, lon=-3.7, entsoe_domain="10YES-REE------0", source="ENTSO-E Transparency Platform"),
    "NL": dict(name="Netherlands (day-ahead)", currency="EUR", price_unit="EUR/MWh", tz="Europe/Amsterdam", holidays="NL",
               lat=52.2, lon=5.3, entsoe_domain="10YNL----------L", source="ENTSO-E Transparency Platform"),
    "BE": dict(name="Belgium (day-ahead)", currency="EUR", price_unit="EUR/MWh", tz="Europe/Brussels", holidays="BE",
               lat=50.6, lon=4.7, entsoe_domain="10YBE----------2", source="ENTSO-E Transparency Platform"),
    "AT": dict(name="Austria (day-ahead)", currency="EUR", price_unit="EUR/MWh", tz="Europe/Vienna", holidays="AT",
               lat=47.6, lon=14.1, entsoe_domain="10YAT-APG------L", source="ENTSO-E Transparency Platform"),
    "PL": dict(name="Poland (day-ahead)", currency="PLN", price_unit="PLN/MWh", tz="Europe/Warsaw", holidays="PL",
               lat=52.0, lon=19.4, entsoe_domain="10YPL-AREA-----S", source="ENTSO-E Transparency Platform"),
    "IN_IEX": dict(name="India - IEX day-ahead market (CSV upload)", currency="INR", price_unit="INR/MWh", tz="Asia/Kolkata",
                   holidays="IN", lat=12.97, lon=77.59, entsoe_domain=None,
                   source="CSV/Excel upload (IEX India / Grid-India publish downloadable reports; no live adapter bundled)"),
    "CUSTOM": dict(name="Custom market (CSV upload)", currency="", price_unit="currency/MWh", tz="UTC", holidays=None,
                   lat=None, lon=None, entsoe_domain=None, source="CSV/Excel upload"),
}


def get_market(market_id: str) -> dict:
    return MARKETS.get(market_id, MARKETS["CUSTOM"])
