"""MedData Analytics - tableau de bord ROCOv2 (version simple : une seule barre de recherche).

Une seule barre de recherche, écrite librement : tout le tableau de bord s'adapte à ce que tu écris.
Exemples : "scanner du foie" · "MRI brain tumor" · "chest x-ray fracture train"

Lancer :  streamlit run app/dashboard.py
Variables optionnelles : IMAGE_ROOT (dossier train/ valid/ test/), IMAGE_ZIP_DIR (dossier des *_images.zip)
"""
import difflib
import html
import os
import re
import threading
import unicodedata
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import pyarrow.compute as pc
import pyarrow.parquet as pq
import streamlit as st

from data_access import DATA, ROOT, DataAccess

st.set_page_config(page_title="MedData Analytics", page_icon="🩻", layout="wide")

IMAGE_ROOT = Path(os.getenv("IMAGE_ROOT", ROOT / "data" / "raw" / "images"))
IMAGE_ZIP_DIR = Path(os.getenv("IMAGE_ZIP_DIR", ""))
EXTS = ("jpg", "jpeg", "png", "JPG")
_zip_lock = threading.Lock()
PAGE = 12

MOD_COLORS = {"CT": "#2563eb", "MRI": "#7c3aed", "X-ray": "#f59e0b", "Ultrasound": "#14b8a6",
              "PET": "#ef4444", "Angiography": "#ec4899", "Unknown": "#94a3b8"}
SPLIT_COLORS = {"train": "#0f766e", "valid": "#0ea5e9", "test": "#f97316"}

# ----------------------------------------------------------------------------- vocabulaire de la recherche
# Tu peux compléter ces listes : chaque mot tapé est reconnu s'il est ici.
MOD_WORDS = {"ct": "CT", "scanner": "CT", "tdm": "CT", "tomodensitometrie": "CT",
             "mri": "MRI", "irm": "MRI", "mr": "MRI",
             "xray": "X-ray", "x-ray": "X-ray", "radio": "X-ray", "radiographie": "X-ray", "radiograph": "X-ray",
             "ultrasound": "Ultrasound", "echo": "Ultrasound", "echographie": "Ultrasound",
             "sonography": "Ultrasound", "doppler": "Ultrasound",
             "pet": "PET", "tep": "PET", "angiography": "Angiography", "angio": "Angiography",
             "angiographie": "Angiography"}
MOD_PHRASES = [("computed tomography", "CT"), ("magnetic resonance", "MRI"), ("x ray", "X-ray"),
               ("ultra sound", "Ultrasound"), ("pet ct", "PET")]
SPLIT_WORDS = {"train": "train", "entrainement": "train", "valid": "valid", "validation": "valid", "test": "test"}
FR_EN = {"foie": "liver", "poumon": "lung", "poumons": "lung", "coeur": "heart", "cerveau": "brain",
         "rein": "kidney", "reins": "kidney", "genou": "knee", "colonne": "spine", "bassin": "pelvis",
         "thorax": "chest", "os": "bone", "epaule": "shoulder", "hanche": "hip", "kyste": "cyst",
         "hemorragie": "hemorrhage", "oedeme": "edema", "masse": "mass", "tumeur": "tumor",
         "abdomen": "abdomen", "fracture": "fracture", "nodule": "nodule"}
STOP = set("""de du des la le les un une et ou avec sans sur dans pour a au aux en d l
              montre montrer affiche afficher cherche chercher trouve trouver donne images image photo photos
              moi je veux voir the of and with in on show find images image""".split())
EXAMPLES = ["scanner du foie", "MRI brain tumor", "chest x-ray fracture", "ultrasound kidney", "pleural effusion"]

st.markdown("""
<style>
.block-container {padding-top: 1rem; max-width: 1350px;}
.hero {background: linear-gradient(120deg,#0b3a53 0%,#0f766e 100%); color:#fff; padding:14px 24px;
       border-radius:14px; margin-bottom:12px;}
.hero h1 {margin:0; font-size:1.5rem; color:#fff;} .hero p {margin:2px 0 0; opacity:.85; font-size:.85rem;}
.kpi {background: rgba(15,118,110,.09); border-left:5px solid #0f766e; border-radius:12px; padding:10px 16px;}
.kpi .l {font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; opacity:.7;}
.kpi .v {font-size:1.7rem; font-weight:700; line-height:1.25;}
.chip {display:inline-block; padding:1px 10px; border-radius:999px; background:rgba(15,118,110,.14);
       font-size:.78rem; margin:2px 4px 2px 0;}
.badge {display:inline-block; padding:1px 10px; border-radius:6px; color:#fff; font-size:.74rem;
        font-weight:600; margin-right:6px;}
.cap {font-size:.85rem; line-height:1.35; margin:6px 0 4px;}
.understood {background: rgba(14,165,233,.10); border-left:5px solid #0ea5e9; border-radius:10px;
             padding:8px 14px; margin:8px 0 12px; font-size:.92rem;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- outils
def fmt(n):
    return f"{int(n):,}".replace(",", " ")


def safe(text):
    return html.escape(str(text)).replace("$", "&#36;")


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def style(fig, h=340, title=None):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=44 if title else 12, b=8),
                      title=dict(text=title, x=0, font=dict(size=15)) if title else None,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.15))
    return fig


@st.cache_resource
def zip_index(split):
    p = IMAGE_ZIP_DIR / f"{split}_images.zip"
    if not (os.getenv("IMAGE_ZIP_DIR") and p.exists()):
        return None
    z = zipfile.ZipFile(p)
    return z, {Path(n).name: n for n in z.namelist() if not n.endswith("/")}


def get_image(split, image_id):
    for e in EXTS:
        f = IMAGE_ROOT / split / f"{image_id}.{e}"
        if f.exists():
            return str(f)
    zi = zip_index(split)
    if zi:
        z, idx = zi
        for e in EXTS:
            name = idx.get(f"{image_id}.{e}")
            if name:
                with _zip_lock:
                    return z.read(name)
    return None


# ----------------------------------------------------------------------------- la recherche "humaine"
def parse_query(q):
    """Comprend une phrase libre : modalité, jeu de données, mots (français ou anglais)."""
    t = " " + strip_accents(q.lower()) + " "
    mods, splits, words, notes = [], [], [], []
    for phrase, m in MOD_PHRASES:
        if f" {phrase} " in t or phrase in t:
            mods.append(m)
            t = t.replace(phrase, " ")
    for tok in re.findall(r"[a-z0-9][a-z0-9\-]*", t):
        if tok in MOD_WORDS:
            mods.append(MOD_WORDS[tok])
        elif tok in SPLIT_WORDS:
            splits.append(SPLIT_WORDS[tok])
        elif tok in STOP:
            continue
        elif tok in FR_EN:
            words.append(FR_EN[tok])
            if FR_EN[tok] != tok:
                notes.append(f"{tok} → {FR_EN[tok]}")
        else:
            words.append(tok)
    return (tuple(sorted(set(mods))), tuple(sorted(set(splits))), tuple(dict.fromkeys(words))), notes


# ----------------------------------------------------------------------------- données
@st.cache_resource(show_spinner="Chargement du jeu de données (une seule fois)…")
def load_core():
    path = str(DATA / "curated" / "images_metadata")
    cols = ["image_id", "split", "caption", "modality", "word_count", "n_concepts"]
    t = pq.read_table(path, columns=cols + ["concepts", "keywords"])
    base = t.select(cols).to_pandas()
    base["split"] = base["split"].astype(str)
    base["modality"] = base["modality"].astype(str)
    base["row"] = np.arange(len(base))

    c = t["concepts"].combine_chunks()
    flat = c.flatten()
    cl = pd.DataFrame({"row": pc.list_parent_indices(c).to_numpy(),
                       "cui": pd.Series(flat.field("cui").to_pandas()),
                       "name": pd.Series(flat.field("name").to_pandas())})
    k = t["keywords"].combine_chunks()
    kw = pd.DataFrame({"row": pc.list_parent_indices(k).to_numpy(),
                       "word": pd.Series(k.flatten().dictionary_encode().to_pandas())})
    names = cl.groupby("row").name.agg(" ".join)
    base["blob"] = (base.caption.str.lower() + " " + names.reindex(base.row.values).fillna("").str.lower().values)
    vocab = [str(w) for w in kw.word.value_counts().head(20000).index]
    return base, cl, kw, vocab


@st.cache_resource
def get_da():
    return DataAccess()


@lru_cache(maxsize=64)
def get_mask(sig):
    mods, splits, words = sig
    base = load_core()[0]
    m = np.ones(len(base), dtype=bool)
    if mods:
        m = m & base.modality.isin(mods).to_numpy()
    if splits:
        m = m & base.split.isin(splits).to_numpy()
    for w in words:
        m = m & base.blob.str.contains(r"\b" + re.escape(w), regex=True).to_numpy()
    return m


@st.cache_data(show_spinner=False)
def top_concepts(sig, n=15):
    cl = load_core()[1]
    c = cl[get_mask(sig)[cl.row.to_numpy()]]
    return c.groupby("name").size().sort_values(ascending=False).head(n).reset_index(name="images"), c.cui.nunique()


@st.cache_data(show_spinner=False)
def top_words(sig, n=15):
    kw = load_core()[2]
    s = kw.word[get_mask(sig)[kw.row.to_numpy()]]
    vc = s.value_counts().head(n)
    return pd.DataFrame({"mot": vc.index.astype(str), "n": vc.values})


def mongo_rank(ids, words):
    """Classe les résultats par pertinence avec l'index texte MongoDB (si MongoDB est disponible)."""
    if da.backend != "mongodb" or not words:
        return None
    try:
        cur = da.db.images.find({"_id": {"$in": ids}, "$text": {"$search": " ".join(words)}},
                                {"score": {"$meta": "textScore"}})
        return {d["_id"]: d["score"] for d in cur}
    except Exception:
        return None


# ----------------------------------------------------------------------------- garde-fous
da = get_da()
try:
    base, cl, kw, vocab = load_core()
except Exception as e:
    st.error("Aucun résultat trouvé : le pipeline n'a pas encore tourné avec succès.")
    st.markdown("Lance `./scripts/run_pipeline.sh local`, puis recharge cette page.")
    st.caption(f"Détail technique : {type(e).__name__}: {e}")
    st.stop()

# ----------------------------------------------------------------------------- en-tête + recherche
st.markdown(f"<div class='hero'><h1>🩻 MedData Analytics · ROCOv2</h1>"
            f"<p>{fmt(len(base))} images radiologiques avec leurs légendes et leurs concepts médicaux</p></div>",
            unsafe_allow_html=True)

query = st.text_input("Recherche", key="q", label_visibility="collapsed",
                      placeholder="Écris ce que tu cherches : scanner du foie · MRI brain tumor · chest x-ray fracture train…")
ex_cols = st.columns(len(EXAMPLES) + 1)
ex_cols[0].caption("Exemples :")
for col, ex in zip(ex_cols[1:], EXAMPLES):
    col.button(ex, key=f"ex_{ex}", on_click=lambda e=ex: st.session_state.update(q=e), width="stretch")

sig, notes = parse_query(query or "")
mods, splits, words = sig
mask = get_mask(sig)
f = base[mask]

if query.strip():
    parts = []
    if mods:
        parts.append("modalité : " + " ou ".join(f"<b>{m}</b>" for m in mods))
    if splits:
        parts.append("jeu : " + " ou ".join(f"<b>{s}</b>" for s in splits))
    if words:
        parts.append("mots : " + " + ".join(f"<b>{safe(w)}</b>" for w in words))
    if notes:
        parts.append("(" + ", ".join(safe(n_) for n_ in notes) + ")")
    st.markdown(f"<div class='understood'>🔎 J'ai compris : {' · '.join(parts) if parts else 'tout afficher'} "
                f"— <b>{fmt(len(f))}</b> image(s) sur {fmt(len(base))}</div>", unsafe_allow_html=True)

if f.empty:
    st.warning("Aucune image ne correspond à cette recherche.")
    tips = []
    for w in words:
        if w not in vocab and not any(w in v for v in vocab[:5000]):
            tips += difflib.get_close_matches(w, vocab, n=3, cutoff=0.7)
    if tips:
        st.info("Tu voulais peut-être dire : **" + "**, **".join(dict.fromkeys(tips)) + "**")
    else:
        st.info("Essaie avec moins de mots, ou clique sur un exemple ci-dessus.")
    st.stop()

# ----------------------------------------------------------------------------- 4 chiffres clés
tc, n_cui = top_concepts(sig)
kcols = st.columns(4)
for col, (lab, val) in zip(kcols, [("Images", fmt(len(f))), ("Concepts distincts", fmt(n_cui)),
                                   ("Mots / légende", f"{f.word_count.mean():.1f}"),
                                   ("Concepts / image", f"{f.n_concepts.mean():.1f}")]):
    col.markdown(f"<div class='kpi'><div class='l'>{lab}</div><div class='v'>{val}</div></div>", unsafe_allow_html=True)
st.write("")

tab_res, tab_ov, tab_cw, tab_dq = st.tabs(["🖼️ Résultats", "📊 Vue d'ensemble", "🧬 Concepts et mots", "✅ Qualité des données"])

# ----------------------------------------------------------------------------- Résultats (galerie)
with tab_res:
    if st.session_state.get("last_sig") != sig:
        st.session_state["last_sig"], st.session_state["shown"] = sig, PAGE
    res = f
    rank = mongo_rank(f.image_id.head(5000).tolist(), words) if words else None
    if rank:
        res = f.assign(_s=f.image_id.map(rank).fillna(0)).sort_values("_s", ascending=False)
    shown = st.session_state.get("shown", PAGE)
    chunk = res.iloc[:shown]
    chunk_c = cl[cl.row.isin(chunk.row)]
    st.caption(f"{min(shown, len(res))} sur {fmt(len(res))} résultat(s)" + (" · classés par pertinence (MongoDB)" if rank else ""))

    grid = st.columns(3)
    for i, r in enumerate(chunk.itertuples()):
        with grid[i % 3]:
            with st.container(border=True):
                img = get_image(r.split, r.image_id)
                if img is not None:
                    st.image(img, width="stretch")
                else:
                    st.info("Image introuvable (voir IMAGE_ROOT / IMAGE_ZIP_DIR)")
                cs_ = chunk_c[chunk_c.row == r.row]
                st.markdown(
                    f"<span class='badge' style='background:{MOD_COLORS.get(r.modality, '#64748b')}'>{r.modality}</span>"
                    f"<span class='chip'>{r.split}</span>"
                    f"<div class='cap'>{safe(r.caption[:170] + ('…' if len(r.caption) > 170 else ''))}</div>"
                    + "".join(f"<span class='chip'>{safe(n_)}</span>" for n_ in cs_.name.head(4)), unsafe_allow_html=True)
                with st.expander("Détails"):
                    st.markdown(f"**Identifiant** : `{r.image_id}`")
                    st.markdown(f"<div class='cap'>{safe(r.caption)}</div>", unsafe_allow_html=True)
                    st.dataframe(cs_[["cui", "name"]].rename(columns={"cui": "CUI", "name": "Concept"}),
                                 hide_index=True, width="stretch")
    if shown < len(res):
        if st.button(f"Afficher {PAGE} de plus"):
            st.session_state["shown"] = shown + PAGE
            st.rerun()

# ----------------------------------------------------------------------------- Vue d'ensemble (2 graphiques)
with tab_ov:
    a, b = st.columns(2)
    mc = f.modality.value_counts().reset_index()
    mc.columns = ["modality", "n"]
    a.plotly_chart(style(px.pie(mc, names="modality", values="n", hole=.55, color="modality",
                                color_discrete_map=MOD_COLORS), 360, "Types d'imagerie"), width="stretch")
    sc = f.split.value_counts().reset_index()
    sc.columns = ["split", "n"]
    fig = px.bar(sc, x="split", y="n", color="split", color_discrete_map=SPLIT_COLORS, labels={"n": "Images", "split": ""})
    fig.update_layout(showlegend=False)
    b.plotly_chart(style(fig, 360, "Images par jeu de données"), width="stretch")

# ----------------------------------------------------------------------------- Concepts et mots (2 graphiques)
with tab_cw:
    a, b = st.columns(2)
    fig = px.bar(tc.iloc[::-1], x="images", y="name", orientation="h", color_discrete_sequence=[SPLIT_COLORS["train"]],
                 labels={"images": "Images", "name": ""})
    a.plotly_chart(style(fig, 480, "Concepts médicaux les plus fréquents"), width="stretch")
    tw = top_words(sig).iloc[::-1]
    fig = px.bar(tw, x="n", y="mot", orientation="h", color_discrete_sequence=["#2563eb"], labels={"n": "Occurrences", "mot": ""})
    b.plotly_chart(style(fig, 480, "Mots les plus fréquents dans les légendes"), width="stretch")

# ----------------------------------------------------------------------------- Qualité (aucun graphique)
with tab_dq:
    dq = da.dq()
    if dq:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lignes brutes", fmt(dq.get("rows_raw", 0)))
        c2.metric("Doublons d'ID retirés", fmt(dq.get("duplicate_ids", 0)))
        c3.metric("Légendes vides ou trop courtes", fmt(dq.get("null_caption", 0) + dq.get("short_caption_le5", 0)))
        c4.metric("Lignes propres", fmt(dq.get("rows_clean", 0)))
        unknown_cui = dq.get("unknown_cuis_rows")
        st.caption(f"Sans concept : {fmt(dq.get('null_cuis', 0))} · "
                   f"CUI absents du dictionnaire : {'n/a' if unknown_cui is None else fmt(unknown_cui)}")
    unk = base[base.modality == "Unknown"]
    st.markdown(f"**{len(unk) / len(base):.1%}** des images n'ont pas de type d'imagerie détectable dans leur légende "
                f"(limite de la méthode). Exemples :")
    if len(unk):
        st.dataframe(unk[["image_id", "caption"]].sample(min(8, len(unk)), random_state=1), hide_index=True, width="stretch")