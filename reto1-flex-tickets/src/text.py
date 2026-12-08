"""Limpieza del texto de la columna Q y normalización de las etiquetas de la columna AB.

Mismo procesamiento que `2_mapeo_q_ab/notebooks/Mapping_Q_to_AB.ipynb` (sección 3 y 4).
"""
import re
import unicodedata

STOPWORDS_ES = {
    'a', 'al', 'ante', 'con', 'contra', 'de', 'del', 'desde', 'en', 'entre', 'hacia', 'hasta',
    'para', 'por', 'segun', 'sin', 'sobre', 'tras', 'el', 'la', 'los', 'las', 'lo', 'un', 'una',
    'unos', 'unas', 'y', 'e', 'o', 'u', 'ni', 'que', 'se', 'le', 'les', 'su', 'sus', 'me', 'mi',
    'te', 'nos', 'es', 'son', 'fue', 'esta', 'este', 'esto', 'estos', 'estas', 'ese', 'esa',
    'eso', 'como', 'ya', 'mas', 'muy', 'pero', 'porque', 'cual', 'cuando', 'donde', 'tambien',
    'asi', 'si', 'ha', 'han', 'hay', 'era', 'ser', 'estaba',
}

# Errores de dedo, variantes y plurales de la columna AB -> forma canónica
LABEL_FIXES = {
    'alaignment': 'alignment',
    'can comunication': 'can communication',
    "door's swtch": "door's switch",
    'air leake': 'air leak',
    'powert unit': 'power unit',
    'piromether': 'pirometer',
    'throath': 'troath',
    'hidraulic hose': 'hydraulic hose',
    'hidraulic unit': 'hydraulic unit',
    'fixter mechanical problem': 'fixture mechanical problem',
    'zone 4 themocouple': 'zone 4 thermocouple',
    'themperature controller': 'temperature controller',
    'blader': 'bladder',
    'andom': 'andon',
    'endcup heater': 'end cup heater',
    'z axis rollerswitch': 'z axis roller switch',
    'buscan error': 'bus can error',
    'can bus error': 'bus can error',
    'operational': 'operation',
    'low oil temp': 'low oil temperature',
    'fused fuse': 'fuse',
    'process parameter': 'process parameters',
    'calibration parameter': 'calibration parameters',
    'power wire': 'power wires',
    'offsets': 'offset',
    'bushings': 'bushing',
    'bearings': 'bearing',
    'wheels': 'wheel',
    'screws': 'screw',
}


def quitar_acentos(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))


def clean_text(s):
    """Minúsculas, sin acentos ni puntuación (se conservan números) y sin stopwords en español."""
    s = quitar_acentos(str(s).lower())
    s = re.sub(r'[^a-z0-9ñ\s]', ' ', s)
    return ' '.join(t for t in s.split() if t not in STOPWORDS_ES)


def normalize_label(s):
    """Minúsculas, espacios simples, apóstrofes unificados y correcciones de LABEL_FIXES."""
    s = str(s).strip().lower()
    s = re.sub("[´’`]", "'", s)  # acento agudo, apóstrofe curvo y backtick -> '
    s = re.sub(r'\s+', ' ', s)
    return LABEL_FIXES.get(s, s)
