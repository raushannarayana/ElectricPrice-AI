# Data sources & required columns
Canonical hourly UTC columns: `price` (currency/MWh), `load` (MW), `temperature` (degC), `wind_speed` (m/s), `solar_radiation` (W/m2), `cloud_cover` (%),
`wind_generation`, `solar_generation`, `hydro_generation`, `thermal_generation`, `nuclear_generation` (MW). Only `timestamp` + (`price` or `load`) are mandatory;
more columns -> better models. Column names are auto-detected (e.g. "Price (EUR/MWh)", "Actual Load [kW]", "timestamp_utc") and can be remapped in the UI.
Supported price units: /MWh, /kWh, cents|pence|paise per kWh. Power: kW, MW, GW, kWh, MWh, GWh (energy per interval converted to average power).
Sample file: `sample_data/DEMO_SYNTHETIC_hourly_365d.csv` (synthetic).
ENTSO-E token: https://transparency.entsoe.eu -> register -> My Account Settings -> Web API Security Token. Put it in `.env` as `ENTSOE_API_TOKEN`.
