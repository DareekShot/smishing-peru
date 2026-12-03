"""Preprocesamiento del texto: desofuscación, normalización y stopwords
(sección 4 del notebook).
"""
import re
import unicodedata

from sklearn.base import BaseEstimator, TransformerMixin

from .catalogo import REGEX_ENLACE_AMPLIO, normalizar


# Preprocesamiento del texto, y desofuscar() para la variante robusta

# Stopwords
# base: stopwords del español de NLTK, sin tildes
STOPWORDS_BASE_ES = set(normalizar(" ".join("""
de la que el en y a los del se las por un para con no una su al lo como mas pero sus le ya o este si porque
esta entre cuando muy sin sobre tambien me hasta hay donde quien desde todo nos durante todos uno les ni contra
otros ese eso ante ellos e esto mi antes algunos que unos yo otro otras otra el tanto esa estos mucho quienes
nada muchos cual poco ella estar estas algunas algo nosotros mis tu te ti tus ellas nosotras vosotros vosotras
os mio mia mios mias tuyo tuya tuyos tuyas suyo suya suyos suyas nuestro nuestra nuestros nuestras vuestro
vuestra vuestros vuestras esos esas estoy estas estamos estais estan este estes estemos esten estare estaras
estara estaremos estareis estaran estaria estarias estariamos estariais estarian estaba estabas estabamos
estabais estaban estuve estuviste estuvo estuvimos estuvisteis estuvieron estuviera estuvieras estuvieramos
estuvierais estuvieran estando estado estada estados estadas estad he has ha hemos habeis han haya hayas
hayamos hayais hayan habre habras habra habremos habreis habran habria habrias habriamos habriais habrian
habia habias habiamos habiais habian hube hubiste hubo hubimos hubisteis hubieron hubiera hubieras
hubieramos hubierais hubieran habiendo habido habida habidos habidas soy eres es somos sois son sea seas
seamos seais sean sere seras sera seremos sereis seran seria serias seriamos seriais serian era eras eramos
erais eran fui fuiste fue fuimos fuisteis fueron fuera fueras fueramos fuerais fueran siendo sido tengo
tienes tiene tenemos teneis tienen tenga tengas tengamos tengais tengan tendre tendras tendra tendremos
tendreis tendran tendria tendrias tendriamos tendriais tendrian tenia tenias teniamos teniais tenian tuve
tuviste tuvo tuvimos tuvisteis tuvieron tuviera tuvieras tuvieramos tuvierais tuvieran teniendo tenido
tenida tenidos tenidas tened usted ustedes
""".split())).split())

# cambios para el español peruano:
# 1) se mantienen palabras con señal: el trato formal ("estimado cliente"), el tuteo,
#    la negación ("no comparta su clave") y el "ya" ("ya pe")
PALABRAS_PROTEGIDAS = {"no", "si", "su", "sus", "tu", "tus", "te", "usted", "ustedes", "ya", "mi", "mis"}

# 2) se agregan abreviaturas de chat: q, xq, pq, d, tmb, x
STOPWORDS_CHAT_PERU = {"q", "k", "xq", "pq", "porq", "d", "tmb", "tb", "x"}

STOPWORDS_PERU = (STOPWORDS_BASE_ES - PALABRAS_PROTEGIDAS) | STOPWORDS_CHAT_PERU

REGEX_TOKEN = re.compile(r"urltoken|celulartoken|telefonotoken|s/|\d+(?:[.,]\d+)?|[a-z]+")

REGEX_CELULAR = re.compile(r"(?:\+?51[\s-]?(?=9)|(?<!\d))9\d{2}[\s-]?\d{3}[\s-]?\d{3}(?!\d)")

REGEX_FIJO = re.compile(r"\(?\b0?1\)?[\s-]\d{3}[\s-]?\d{4}\b|\b0?1-\d{7}\b")

# Desofuscación (solo en la variante robusta, sección 5.5)
# deshace homoglifos ("ВСР"), leet (bl0queada), letras separadas (b l o q u e a d a)
# y caracteres invisibles
HOMOGLIFOS = str.maketrans({
    # cirílico a latino
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "Х": "X", "І": "I",
    # griego a latino
    "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
    "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
})

REGEX_INVISIBLES = re.compile("[­​-‏⁠﻿]")

# 3 o más letras sueltas separadas por espacio, punto, guion, guion bajo o asterisco.
REGEX_LETRAS_SEPARADAS = re.compile(r"(?<![^\W\d_])(?:[^\W\d_][ .\-_*]){2,}[^\W\d_](?![^\W\d_])")

REGEX_SEPARADORES = re.compile(r"[ .\-_*]")

# Palabras que empiezan con letra y mezclan letras con 0 3 4 5 7 1 @ $ (leet).
REGEX_PALABRA_LEET = re.compile(r"(?<![\w@$])[^\W\d_][\w@$]*[013457@$][\w@$]*")

LEET = {"0": "o", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}


def _quitar_leet(match):
    palabra = match.group(0)
    letras = sum(c.isalpha() for c in palabra)
    sustituibles = [i for i, c in enumerate(palabra) if c in LEET or c == "1"]
    # solo palabras de 3+ letras sin otros dígitos (para no tocar códigos como SOAT2024)
    es_correo = "@" in palabra and match.string[match.end():match.end() + 1] == "."
    if (letras < 3 or len(sustituibles) > letras or es_correo or "_" in palabra
            or any(c.isdigit() and c not in LEET and c != "1" for c in palabra)):
        return palabra
    for i in sustituibles:
        vecinos = palabra[max(i - 1, 0):i] + palabra[i + 1:i + 2]
        if not any(v.isalpha() for v in vecinos):
            return palabra
    salida = []
    for i, c in enumerate(palabra):
        if c == "1":  # "1" es "l" antes de vocal y si no "i"
            siguiente = palabra[i + 1:i + 2].lower()
            salida.append("l" if siguiente and siguiente in "aeiouáéíóú" else "i")
        else:
            salida.append(LEET.get(c, c))
    return "".join(salida)


def desofuscar(texto):
    """Revierte homoglifos, leet, letras separadas y caracteres invisibles."""
    if not isinstance(texto, str):
        return ""
    t = unicodedata.normalize("NFKC", texto)  # letras de ancho completo a normales
    t = REGEX_INVISIBLES.sub("", t)
    t = t.translate(HOMOGLIFOS)
    t = REGEX_LETRAS_SEPARADAS.sub(lambda m: REGEX_SEPARADORES.sub("", m.group(0)), t)
    return REGEX_PALABRA_LEET.sub(_quitar_leet, t)


def preprocesar_texto(texto, quitar_stopwords=True, robusto=False):
    """
    1. minúsculas y sin tildes
    2. URLs a urltoken y teléfonos a celulartoken o telefonotoken
    3. tokeniza conservando montos, códigos y 's/', y marca montotoken y codigotoken
    4. quita stopwords (opcional)
    Con robusto=True primero aplica desofuscar().
    """
    if not isinstance(texto, str):
        return ""
    if robusto:
        texto = desofuscar(texto)
    t = REGEX_ENLACE_AMPLIO.sub(" urltoken ", texto)
    t = REGEX_CELULAR.sub(" celulartoken ", t)
    t = REGEX_FIJO.sub(" telefonotoken ", t)
    t = normalizar(t)
    tokens = []
    for tok in REGEX_TOKEN.findall(t):
        if quitar_stopwords and tok in STOPWORDS_PERU:
            continue
        tokens.append(tok)
        if tok[0].isdigit():
            if len(tokens) >= 2 and tokens[-2] == "s/":
                tokens.append("montotoken")
            elif tok.isdigit() and 4 <= len(tok) <= 8:
                tokens.append("codigotoken")
    return " ".join(tokens)


class PreprocesadorTexto(BaseEstimator, TransformerMixin):
    """Preprocesado como paso del pipeline (reglas fijas, no aprende nada)."""

    def __init__(self, quitar_stopwords=True, robusto=False):
        self.quitar_stopwords = quitar_stopwords
        self.robusto = robusto

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [preprocesar_texto(t, self.quitar_stopwords, self.robusto) for t in X]
