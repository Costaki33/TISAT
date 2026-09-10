"""Copy to credentials.py and fill in API credentials.

RRC monthly mode (python3 tisat.py rrc) reads these values, or the matching
environment variables RRC_USERNAME, RRC_PASSWORD, and RRC_APP_TOKEN.

Public data.texas.gov datasets often work with only RRC_APP_TOKEN set.
"""

# Texas Open Data Portal / Socrata (https://data.texas.gov)
# UIC well locations:  givw-z9t4
# H10 monthly injection: qq2j-f2zm
RRC_USERNAME = "your_socrata_username"
RRC_PASSWORD = "your_socrata_password"
RRC_APP_TOKEN = "your_socrata_app_token"
