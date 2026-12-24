"""Geographic enrichment: IOC (NOC) codes -> ISO-3 / continent, and venue coordinates.

The Kaggle dataset ships no coordinates, so venue lat/lon are curated here
(approximate, public locations of the Paris 2024 venues).
"""
from __future__ import annotations

import pycountry
import pycountry_convert as pcc

# IOC codes that differ from ISO 3166-1 alpha-3.
NOC_TO_ISO3 = {
    "ALG": "DZA", "ANG": "AGO", "ANT": "ATG", "ARU": "ABW", "ASA": "ASM", "BAH": "BHS",
    "BAN": "BGD", "BAR": "BRB", "BER": "BMU", "BHU": "BTN", "BIZ": "BLZ", "BOT": "BWA",
    "BRU": "BRN", "BUL": "BGR", "BUR": "BFA", "CAM": "KHM", "CAY": "CYM", "CGO": "COG",
    "CHA": "TCD", "CHI": "CHL", "CRC": "CRI", "CRO": "HRV", "DEN": "DNK", "ESA": "SLV",
    "FIJ": "FJI", "GAM": "GMB", "GBS": "GNB", "GEQ": "GNQ", "GER": "DEU", "GRE": "GRC",
    "GRN": "GRD", "GUA": "GTM", "GUI": "GIN", "HAI": "HTI", "HON": "HND", "INA": "IDN",
    "IRI": "IRN", "ISV": "VIR", "IVB": "VGB", "KOS": "XKX", "KSA": "SAU", "KUW": "KWT",
    "LAT": "LVA", "LBA": "LBY", "LES": "LSO", "LIB": "LBN", "MAD": "MDG", "MAS": "MYS",
    "MAW": "MWI", "MGL": "MNG", "MON": "MCO", "MRI": "MUS", "MTN": "MRT", "MYA": "MMR",
    "NCA": "NIC", "NED": "NLD", "NEP": "NPL", "NGR": "NGA", "NIG": "NER", "OMA": "OMN",
    "PAR": "PRY", "PHI": "PHL", "PLE": "PSE", "POR": "PRT", "PUR": "PRI", "RSA": "ZAF",
    "SAM": "WSM", "SEY": "SYC", "SKN": "KNA", "SLO": "SVN", "SOL": "SLB", "SRI": "LKA",
    "SUD": "SDN", "SUI": "CHE", "SWZ": "SWZ", "TAN": "TZA", "TGA": "TON", "TOG": "TGO",
    "TPE": "TWN", "UAE": "ARE", "URU": "URY", "VAN": "VUT", "VIE": "VNM", "VIN": "VCT",
    "ZAM": "ZMB", "ZIM": "ZWE", "BRN": "BHR", "DMA": "DMA", "LCA": "LCA", "MDV": "MDV",
}

CONTINENT_NAMES = {
    "AF": "Africa", "AS": "Asia", "EU": "Europe", "NA": "North America",
    "SA": "South America", "OC": "Oceania",
}
# Special delegations / edge cases.
CONTINENT_OVERRIDES = {
    "AIN": "Europe",       # Individual Neutral Athletes
    "EOR": "Refugee Team",  # IOC Refugee Olympic Team
    "XKX": "Europe", "TLS": "Asia", "PSE": "Asia",
}


def noc_to_iso3(noc: str) -> str | None:
    if not isinstance(noc, str):
        return None
    iso = NOC_TO_ISO3.get(noc, noc)
    if iso == "XKX":
        return iso
    return iso if pycountry.countries.get(alpha_3=iso) else None


def noc_to_continent(noc: str) -> str:
    if noc in CONTINENT_OVERRIDES:
        return CONTINENT_OVERRIDES[noc]
    iso = noc_to_iso3(noc)
    if iso in CONTINENT_OVERRIDES:
        return CONTINENT_OVERRIDES[iso]
    try:
        a2 = pycountry.countries.get(alpha_3=iso).alpha_2
        return CONTINENT_NAMES[pcc.country_alpha2_to_continent_code(a2)]
    except Exception:
        return "Other"


def flag_emoji(noc: str) -> str:
    iso = noc_to_iso3(noc)
    try:
        a2 = pycountry.countries.get(alpha_3=iso).alpha_2
        return "".join(chr(0x1F1E6 + ord(c) - 65) for c in a2.upper())
    except Exception:
        return "🏳️"


def flag_url(noc: str, width: int = 80) -> str | None:
    iso = noc_to_iso3(noc)
    try:
        a2 = pycountry.countries.get(alpha_3=iso).alpha_2.lower()
        return f"https://flagcdn.com/w{width}/{a2}.png"
    except Exception:
        return None


# (lat, lon, city) - approximate public locations.
VENUE_COORDS = {
    "Aquatics Centre": (48.9244, 2.3567, "Saint-Denis"),
    "Bercy Arena": (48.8386, 2.3786, "Paris"),
    "Bordeaux Stadium": (44.8973, -0.5615, "Bordeaux"),
    "Champ de Mars Arena": (48.8530, 2.3020, "Paris"),
    "Château de Versailles": (48.8049, 2.1204, "Versailles"),
    "Chateauroux Shooting Centre": (46.8300, 1.7000, "Châteauroux"),
    "Eiffel Tower Stadium": (48.8559, 2.2976, "Paris"),
    "Elancourt Hill": (48.7775, 1.9560, "Élancourt"),
    "Geoffroy-Guichard Stadium": (45.4608, 4.3903, "Saint-Étienne"),
    "Grand Palais": (48.8661, 2.3125, "Paris"),
    "Hôtel de Ville": (48.8566, 2.3522, "Paris"),
    "Invalides": (48.8565, 2.3125, "Paris"),
    "La Beaujoire Stadium": (47.2560, -1.5250, "Nantes"),
    "La Concorde": (48.8656, 2.3212, "Paris"),
    "Le Bourget Sport Climbing Venue": (48.9310, 2.4230, "Le Bourget"),
    "Golf National": (48.7543, 2.0749, "Guyancourt"),
    "Lyon Stadium": (45.7653, 4.9820, "Lyon"),
    "Marseille Marina": (43.2690, 5.3720, "Marseille"),
    "Marseille Stadium": (43.2698, 5.3959, "Marseille"),
    "Nice Stadium": (43.7053, 7.1925, "Nice"),
    "North Paris Arena": (48.9720, 2.5160, "Villepinte"),
    "Parc des Princes": (48.8414, 2.2530, "Paris"),
    "Paris La Defense Arena": (48.8957, 2.2296, "Nanterre"),
    "Pierre Mauroy Stadium": (50.6119, 3.1305, "Lille"),
    "Pont Alexandre III": (48.8638, 2.3135, "Paris"),
    "Porte de La Chapelle Arena": (48.8990, 2.3600, "Paris"),
    "Stade Roland-Garros": (48.8470, 2.2490, "Paris"),
    "Saint-Quentin-en-Yvelines BMX Stadium": (48.7880, 2.0350, "Montigny-le-Bretonneux"),
    "Saint-Quentin-en-Yvelines Velodrome": (48.7875, 2.0380, "Montigny-le-Bretonneux"),
    "South Paris Arena": (48.8320, 2.2880, "Paris"),
    "Stade de France": (48.9245, 2.3601, "Saint-Denis"),
    "Teahupo'o, Tahiti": (-17.8470, -149.2670, "Teahupo'o"),
    "Trocadéro": (48.8616, 2.2893, "Paris"),
    "Vaires-sur-Marne Nautical Stadium": (48.8670, 2.6430, "Vaires-sur-Marne"),
    "Yves-du-Manoir Stadium": (48.9290, 2.2470, "Colombes"),
}

# Schedule `venue` strings that differ from venues.csv names.
SCHEDULE_VENUE_ALIASES = {
    "Champ-de-Mars Arena": "Champ de Mars Arena",
    "La Chapelle Arena": "Porte de La Chapelle Arena",
    "Roland-Garros Stadium": "Stade Roland-Garros",
    "Chateauroux Shooting Ctr": "Chateauroux Shooting Centre",
    "Le Golf National": "Golf National",
    "Le Bourget Climbing Venue": "Le Bourget Sport Climbing Venue",
    "National Velodrome": "Saint-Quentin-en-Yvelines Velodrome",
    "BMX Stadium": "Saint-Quentin-en-Yvelines BMX Stadium",
    "Nautical St - Flat water": "Vaires-sur-Marne Nautical Stadium",
    "Nautical St - White water": "Vaires-sur-Marne Nautical Stadium",
}


def canonical_venue(name: str) -> str | None:
    """Map schedule venue strings ("La Concorde 3", "South Paris Arena 4") to venues.csv names."""
    if not isinstance(name, str):
        return None
    name = SCHEDULE_VENUE_ALIASES.get(name, name)
    if name in VENUE_COORDS:
        return name
    for key in VENUE_COORDS:  # prefix match: "Grand Palais - Red Piste"
        if name.startswith(key) or key.startswith(name):
            return key
    return None


def venue_coords(name: str):
    key = canonical_venue(name)
    return VENUE_COORDS[key] if key else None
