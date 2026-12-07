"""MedData Analytics - tableau de bord ROCOv2 (Streamlit + Plotly).

Lancer :  streamlit run app/dashboard.py
Variables optionnelles :
  IMAGE_ROOT     dossier contenant train/ valid/ test/ (images extraites)       [data/raw/images]
  IMAGE_ZIP_DIR  dossier contenant train_images.zip ... (lecture sans extraction)
"""
import html
import json
import os
import threading
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow.compute as pc
import pyarrow.parquet as pq
import streamlit as st

from data_access import DATA, REPORTS, ROOT, DataAccess

st.set_page_config(page_title="MedData Analytics", page_icon="🩻", layout="wide")

IMAGE_ROOT = Path(os.getenv("IMAGE_ROOT", ROOT / "data" / "raw" / "images"))
IMAGE_ZIP_DIR = Path(os.getenv("IMAGE_ZIP_DIR", ""))
EXTS = ("jpg", "jpeg", "png", "JPG")
_zip_lock = threading.Lock()

MOD_COLORS = {"CT": "#2563eb", "MRI": "#7c3aed", "X-ray": "#f59e0b", "Ultrasound": "#14b8a6",
              "PET": "#ef4444", "Angiography": "#ec4899", "Unknown": "#94a3b8"}
SPLIT_COLORS = {"train": "#0f766e", "valid": "#0ea5e9", "test": "#f97316"}
TEAL = "#0f766e"

st.markdown("""
<style>
.block-container {padding-top: 1.1rem; max-width: 1450px;}
.hero {background: linear-gradient(120deg,#0b3a53 0%,#0f766e 100%); color:#fff; padding:20px 28px;
       border-radius:16px; margin-bottom:14px;}
.hero h1 {margin:0; font-size:1.75rem; color:#fff;} .hero p {margin:4px 0 0; opacity:.85; font-size:.9rem;}
.kpi {background: rgba(15,118,110,.09); border-left:5px solid #0f766e; border-radius:12px; padding:12px 16px;}
.kpi .l {font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; opacity:.7;}
.kpi .v {font-size:1.75rem; font-weight:700; line-height:1.25;}
.kpi .s {font-size:.78rem; opacity:.65;}
.note {background: rgba(14,165,233,.10); border-left:5px solid #0ea5e9; border-radius:10px;
       padding:10px 16px; margin:8px 0 14px; font-size:.92rem;}
.chip {display:inline-block; padding:1px 9px; border-radius:999px; background:rgba(15,118,110,.14);
       font-size:.74rem; margin:2px 4px 2px 0;}
.badge {display:inline-block; padding:1px 10px; border-radius:6px; color:#fff; font-size:.74rem;
        font-weight:600; margin-right:6px;}
.cap {font-size:.85rem; line-height:1.35; margin:6px 0 4px;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- helpers
def fmt(n):
    return f"{int(n):,}".replace(",", " ")


def kpi(label, value, sub=""):
    return (f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{value}</div>"
            f"<div class='s'>{sub}&nbsp;</div></div>")


def safe(text):
    return html.escape(str(text)).replace("$", "&#36;")


def style(fig, h=360, title=None):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=48 if title else 16, b=8),
                      title=dict(text=title, x=0, font=dict(size=15)) if title else None,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.18))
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


# ----------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Chargement du jeu de données (une seule fois)…")
def load_core():
    """Lit le Parquet 'silver' et met à plat concepts et mots-clés (sans objets Python lourds)."""
    path = str(DATA / "curated" / "images_metadata")
    cols = ["image_id", "split", "caption", "modality", "word_count", "n_concepts", "caption_length"]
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
    labels = (cl.groupby(["cui", "name"]).size().reset_index(name="count")
              .sort_values("count", ascending=False).reset_index(drop=True))
    return base, cl, kw, labels


@st.cache_resource
def get_da():
    return DataAccess()


@lru_cache(maxsize=32)
def get_mask(sig):
    splits, mods, (wmin, wmax), sel, mode = sig
    base, cl, _, _ = load_core()
    m = (base.split.isin(splits) & base.modality.isin(mods) & base.word_count.between(wmin, wmax)).to_numpy().copy()
    if sel:
        hit = cl[cl.cui.isin(sel)].groupby("row").cui.nunique()
        ok = hit[hit >= (len(sel) if mode == "Tous" else 1)].index.to_numpy()
        sel_mask = np.zeros(len(base), dtype=bool)
        sel_mask[ok] = True
        m = m & sel_mask
    return m


@st.cache_data(show_spinner=False)
def top_words(sig, modality=None, n=25):
    base, _, kw, _ = load_core()
    m = get_mask(sig)
    if modality:
        m = m & (base.modality == modality).to_numpy()
    s = kw.word[m[kw.row.to_numpy()]]
    vc = s.value_counts().head(n)
    return pd.DataFrame({"mot": vc.index.astype(str), "n": vc.values})


@st.cache_data(show_spinner=False)
def concept_tables(sig):
    base, cl, _, _ = load_core()
    m = get_mask(sig)
    c = cl[m[cl.row.to_numpy()]].copy()
    c["modality"] = base.modality.to_numpy()[c.row.to_numpy()]
    return c


@st.cache_data(show_spinner=False)
def cooccurrence(sig, k=12):
    c = concept_tables(sig)
    top = c.groupby("name").size().sort_values(ascending=False).head(k).index.tolist()
    sub = c[c.name.isin(top)].drop_duplicates(["row", "name"])
    mat = pd.crosstab(sub.row, sub.name).reindex(columns=top, fill_value=0)
    co = mat.T.dot(mat)
    return co.where(~np.eye(len(top), dtype=bool))


# ----------------------------------------------------------------------------- guards
da = get_da()
try:
    base, cl, kw, labels = load_core()
except Exception as e:  # pipeline pas encore exécuté
    st.error("Aucun résultat trouvé : le pipeline n'a pas encore tourné avec succès.")
    st.markdown("Lance `./scripts/run_pipeline.sh local`, puis recharge cette page.")
    st.caption(f"Détail technique : {type(e).__name__}: {e}")
    st.stop()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🎛️ Filtres globaux")
    st.caption("Ils s'appliquent à **tous** les onglets.")
    all_splits = [s for s in ["train", "valid", "test"] if s in set(base.split)]
    splits = st.multiselect("Jeu de données", all_splits, default=all_splits)
    all_mods = sorted(base.modality.unique(), key=lambda m: (m == "Unknown", m))
    mods = st.multiselect("Modalité d'imagerie", all_mods, default=all_mods)
    wmin_all, wmax_all = int(base.word_count.min()), int(base.word_count.max())
    wc = st.slider("Mots par légende", wmin_all, wmax_all, (wmin_all, wmax_all))
    opts = [f"{r.name} · {r.cui}" for r in labels.head(300).itertuples()]
    sel_labels = st.multiselect("Concept(s) médical(aux)", opts, help="Les 300 concepts les plus fréquents")
    mode = "Au moins un"
    if len(sel_labels) > 1:
        mode = st.radio("Logique", ["Au moins un", "Tous"], horizontal=True)
    sel = tuple(sorted(x.rsplit(" · ", 1)[1] for x in sel_labels))

sig = (tuple(splits), tuple(mods), (int(wc[0]), int(wc[1])), sel, mode)
mask = get_mask(sig)
f = base[mask]
with st.sidebar:
    st.markdown("---")
    st.metric("Images sélectionnées", fmt(len(f)), f"{len(f) / len(base):.0%} du total", delta_color="off")
    st.caption(f"Source : Parquet curated · Recherche : {da.backend}")

st.markdown(f"""<div class='hero'><h1>🩻 MedData Analytics · ROCOv2 Explorer</h1>
<p>Images radiologiques et légendes · {fmt(len(base))} images · pipeline HDFS/disque → PySpark → MongoDB → Streamlit</p>
</div>""", unsafe_allow_html=True)

if f.empty:
    st.warning("Aucune image ne correspond à ces filtres. Élargis la sélection dans le panneau de gauche.")
    st.stop()

cf = concept_tables(sig)
known = (f.modality != "Unknown").mean()
cols = st.columns(6)
top_mod = f.modality.value_counts()
cards = [("Images", fmt(len(f)), f"sur {fmt(len(base))}"),
         ("Concepts distincts", fmt(cf.cui.nunique()), "codes UMLS (CUI)"),
         ("Mots / légende", f"{f.word_count.mean():.1f}", f"médiane {f.word_count.median():.0f}"),
         ("Concepts / image", f"{f.n_concepts.mean():.1f}", f"max {int(f.n_concepts.max())}"),
         ("Modalité identifiée", f"{known:.0%}", "déduite des légendes"),
         ("Modalité dominante", top_mod.index[0], f"{top_mod.iloc[0] / len(f):.0%} des images")]
for col, (l, v, s) in zip(cols, cards):
    col.markdown(kpi(l, v, s), unsafe_allow_html=True)

st.markdown(
    f"<div class='note'>💡 <b>À retenir</b> — Sur la sélection, la modalité la plus fréquente est <b>{top_mod.index[0]}</b> "
    f"({top_mod.iloc[0] / len(f):.0%}). Une légende compte en moyenne <b>{f.word_count.mean():.0f} mots</b> et "
    f"<b>{f.n_concepts.mean():.1f} concepts</b> médicaux. <b>{1 - known:.0%}</b> des images n'ont pas de modalité "
    f"détectable dans leur légende (classe « Unknown »).</div>", unsafe_allow_html=True)

tab_ov, tab_con, tab_txt, tab_exp, tab_dq, tab_arch = st.tabs(
    ["📊 Vue d'ensemble", "🧬 Concepts", "📝 Légendes", "🔎 Explorateur", "✅ Qualité des données",
     "🏗️ Architecture & performances"])

# ----------------------------------------------------------------------------- 1. overview
with tab_ov:
    a, b = st.columns([1, 1.5])
    mc = f.modality.value_counts().reset_index()
    mc.columns = ["modality", "n"]
    a.plotly_chart(style(px.pie(mc, names="modality", values="n", hole=.55, color="modality",
                                color_discrete_map=MOD_COLORS), 380, "Répartition par modalité"), width="stretch")
    view = b.radio("Affichage", ["Nombre d'images", "Part (%)"], horizontal=True, key="ov_view")
    cs = f.groupby(["split", "modality"]).size().reset_index(name="n")
    if view == "Part (%)":
        cs["n"] = cs.n / cs.groupby("split").n.transform("sum") * 100
    fig = px.bar(cs, x="split", y="n", color="modality", color_discrete_map=MOD_COLORS, barmode="stack",
                 labels={"n": "Part (%)" if view == "Part (%)" else "Images", "split": ""})
    b.plotly_chart(style(fig, 340, "Modalités selon le jeu de données"), width="stretch")

    a, b = st.columns(2)
    fig = px.box(f, x="modality", y="word_count", color="modality", color_discrete_map=MOD_COLORS,
                 labels={"word_count": "Mots", "modality": ""}, points=False)
    fig.update_layout(showlegend=False)
    a.plotly_chart(style(fig, 360, "Longueur des légendes par modalité"), width="stretch")
    nc = f.groupby(["n_concepts", "split"]).size().reset_index(name="n")
    fig = px.bar(nc, x="n_concepts", y="n", color="split", color_discrete_map=SPLIT_COLORS, barmode="group",
                 labels={"n_concepts": "Concepts par image", "n": "Images"})
    b.plotly_chart(style(fig, 360, "Nombre de concepts par image"), width="stretch")

    top_c = cf.groupby("name").size().sort_values(ascending=False).head(40).index
    sb = cf[cf.name.isin(top_c)].groupby(["modality", "name"]).size().reset_index(name="n")
    fig = px.sunburst(sb, path=["modality", "name"], values="n", color="modality", color_discrete_map=MOD_COLORS)
    st.plotly_chart(style(fig, 520, "Quels concepts pour quelle modalité ? (cliquer pour zoomer)"), width="stretch")

# ----------------------------------------------------------------------------- 2. concepts
with tab_con:
    n = st.slider("Nombre de concepts affichés", 5, 50, 20, key="topn")
    tc = cf.groupby(["cui", "name"]).size().reset_index(name="images").sort_values("images", ascending=False)
    top = tc.head(n).iloc[::-1]
    fig = px.bar(top, x="images", y="name", orientation="h", color="images", color_continuous_scale="Teal",
                 labels={"images": "Images", "name": ""})
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style(fig, max(380, 22 * n), f"Top {n} des concepts médicaux"), width="stretch")

    a, b = st.columns(2)
    k = a.slider("Concepts dans la carte de chaleur", 6, 20, 12, key="heat_k")
    how = a.radio("Valeurs", ["Part de la modalité (%)", "Nombre d'images"], horizontal=True, key="heat_how")
    names = tc.head(k).name.tolist()
    ct = pd.crosstab(cf[cf.name.isin(names)].name, cf[cf.name.isin(names)].modality).reindex(names)
    if how.startswith("Part"):
        tot = f.modality.value_counts()
        ct = ct.div(tot.reindex(ct.columns).values, axis=1) * 100
    fig = px.imshow(ct.round(1), text_auto=True, aspect="auto", color_continuous_scale="Teal",
                    labels=dict(x="Modalité", y="", color="%" if how.startswith("Part") else "n"))
    a.plotly_chart(style(fig, 460, "Concept × modalité"), width="stretch")

    co = cooccurrence(sig, k=min(k, 14))
    fig = px.imshow(co, text_auto=True, aspect="auto", color_continuous_scale="Purples",
                    labels=dict(color="Images"))
    b.plotly_chart(style(fig, 460, "Concepts qui apparaissent ensemble"), width="stretch")

    st.markdown("##### Catalogue des concepts")
    q = st.text_input("Filtrer par nom ou code", key="cat_q")
    cat = tc.assign(part=tc.images / len(f) * 100)
    if q:
        cat = cat[cat.name.str.contains(q, case=False, regex=False) | cat.cui.str.contains(q, case=False)]
    st.dataframe(cat.rename(columns={"cui": "CUI", "name": "Concept", "images": "Images", "part": "% des images"}),
                 hide_index=True, width="stretch", height=320,
                 column_config={"% des images": st.column_config.ProgressColumn(
                     format="%.1f%%", min_value=0, max_value=float(max(cat.part.max(), 1)) if len(cat) else 1)})

# ----------------------------------------------------------------------------- 3. captions
with tab_txt:
    a, b = st.columns(2)
    tw = top_words(sig, None, 25).iloc[::-1]
    fig = px.bar(tw, x="n", y="mot", orientation="h", color="n", color_continuous_scale="Blues",
                 labels={"n": "Occurrences", "mot": ""})
    fig.update_layout(coloraxis_showscale=False)
    a.plotly_chart(style(fig, 560, "Mots les plus fréquents (légendes nettoyées)"), width="stretch")

    mod_pick = b.selectbox("Mots les plus fréquents pour une modalité", sorted(f.modality.unique()))
    tm = top_words(sig, mod_pick, 15).iloc[::-1]
    fig = px.bar(tm, x="n", y="mot", orientation="h", labels={"n": "Occurrences", "mot": ""})
    fig.update_traces(marker_color=MOD_COLORS.get(mod_pick, TEAL))
    b.plotly_chart(style(fig, 500, f"Vocabulaire : {mod_pick}"), width="stretch")

    a, b = st.columns(2)
    fig = px.histogram(f, x="word_count", color="split", color_discrete_map=SPLIT_COLORS, nbins=40,
                       barmode="overlay", opacity=.7, labels={"word_count": "Mots par légende"})
    a.plotly_chart(style(fig, 360, "Distribution de la longueur des légendes"), width="stretch")
    h = pd.crosstab(f.n_concepts.clip(upper=10), (f.word_count // 5 * 5).clip(upper=80))
    fig = px.imshow(h.sort_index(ascending=False), aspect="auto", color_continuous_scale="Teal",
                    labels=dict(x="Mots (par tranche de 5)", y="Concepts", color="Images"))
    b.plotly_chart(style(fig, 360, "Légende longue = plus de concepts ?"), width="stretch")

# ----------------------------------------------------------------------------- 4. explorer
with tab_exp:
    c1, c2, c3 = st.columns([3, 1.3, 1.3])
    query = c1.text_input("Recherche dans les légendes", placeholder="ex : liver nodule, fracture, contrast…")
    order = c2.selectbox("Tri", ["Ordre du fichier", "Légende la plus longue", "Plus de concepts", "Aléatoire"])
    per = c3.selectbox("Par page", [9, 12, 24], index=1)

    res = f
    how_search = ""
    if query.strip():
        done = False
        if da.backend == "mongodb":
            try:  # index texte MongoDB (tri par pertinence)
                docs = list(da.db.images.find({"$text": {"$search": query}}, {"score": {"$meta": "textScore"}})
                            .sort([("score", {"$meta": "textScore"})]).limit(20000))
                rank = {d["_id"]: i for i, d in enumerate(docs)}
                res = f[f.image_id.isin(rank)].assign(_r=lambda d: d.image_id.map(rank)).sort_values("_r")
                how_search, done = "index texte MongoDB", True
            except Exception:
                done = False
        if not done:
            res = f
            for w in query.lower().split():
                res = res[res.caption.str.lower().str.contains(w, regex=False)]
            how_search = "recherche mot à mot (tous les mots)"
    elif order == "Légende la plus longue":
        res = f.sort_values("word_count", ascending=False)
    elif order == "Plus de concepts":
        res = f.sort_values("n_concepts", ascending=False)
    elif order == "Aléatoire":
        res = f.sample(frac=1, random_state=int(st.session_state.get("seed", 0)))
        if st.button("🔀 Nouveau tirage"):
            st.session_state["seed"] = int(st.session_state.get("seed", 0)) + 1
            st.rerun()

    pages = max(1, int(np.ceil(len(res) / per)))
    st.caption(f"**{fmt(len(res))}** résultat(s)" + (f" · {how_search}" if how_search else "")
               + f" · {pages} page(s)")
    page = st.number_input("Page", 1, pages, 1, key="page") if pages > 1 else 1
    chunk = res.iloc[(page - 1) * per: page * per]
    chunk_c = cl[cl.row.isin(chunk.row)]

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
                    f"<span class='chip'>{r.split}</span><span class='chip'>{r.word_count} mots</span>"
                    f"<div class='cap'>{safe(r.caption[:170] + ('…' if len(r.caption) > 170 else ''))}</div>"
                    + "".join(f"<span class='chip'>{safe(n_)}</span>" for n_ in cs_.name.head(4)),
                    unsafe_allow_html=True)
                with st.expander("Détails"):
                    st.markdown(f"**Identifiant** : `{r.image_id}`")
                    st.markdown(f"<div class='cap'>{safe(r.caption)}</div>", unsafe_allow_html=True)
                    st.dataframe(cs_[["cui", "name"]].rename(columns={"cui": "CUI", "name": "Concept"}),
                                 hide_index=True, width="stretch")

    if st.checkbox("Préparer l'export CSV des résultats"):
        agg = cl[cl.row.isin(res.row.head(50000))].groupby("row").name.agg("; ".join)
        out = res.head(50000)[["image_id", "split", "modality", "word_count", "caption", "row"]].copy()
        out["concepts"] = out.row.map(agg)
        st.download_button(f"⬇️ Télécharger ({fmt(len(out))} lignes)", out.drop(columns="row").to_csv(index=False),
                           "rocov2_selection.csv", "text/csv")

# ----------------------------------------------------------------------------- 5. data quality
with tab_dq:
    dq = da.dq()
    if dq:
        raw_n, clean_n = dq.get("rows_raw", 0), dq.get("rows_clean", 0)
        uniq = raw_n - dq.get("duplicate_ids", 0)
        a, b = st.columns(2)
        fig = go.Figure(go.Funnel(y=["Lignes brutes", "Sans doublon d'ID", "Après nettoyage"],
                                  x=[raw_n, uniq, clean_n], marker=dict(color=["#94a3b8", "#0ea5e9", TEAL]),
                                  textinfo="value+percent initial"))
        a.plotly_chart(style(fig, 330, "Du brut au propre"), width="stretch")
        issues = {"Doublons d'ID": dq.get("duplicate_ids"), "Légendes vides": dq.get("null_caption"),
                  "Légendes ≤ 5 caractères": dq.get("short_caption_le5"), "Sans concept": dq.get("null_cuis"),
                  "CUI absents du dictionnaire": dq.get("unknown_cuis_rows")}
        iss = pd.DataFrame([(k_, v) for k_, v in issues.items() if v is not None], columns=["Problème", "Lignes"])
        fig = px.bar(iss, x="Lignes", y="Problème", orientation="h", color_discrete_sequence=["#ef4444"])
        b.plotly_chart(style(fig, 330, "Problèmes détectés"), width="stretch")

    g = st.columns(2)
    for col, (lab, val) in zip(g, [("Images avec ≥ 1 concept", (base.n_concepts > 0).mean() * 100),
                                   ("Modalité identifiée", (base.modality != "Unknown").mean() * 100)]):
        fig = go.Figure(go.Indicator(mode="gauge+number", value=val, number=dict(suffix=" %", valueformat=".1f"),
                                     title=dict(text=lab), gauge=dict(axis=dict(range=[0, 100]),
                                                                    bar=dict(color=TEAL))))
        col.plotly_chart(style(fig, 240), width="stretch")
    st.markdown("##### Exemples de légendes dont la modalité n'a pas été détectée")
    unk = base[base.modality == "Unknown"]
    if len(unk):
        st.caption("Ils aident à améliorer les règles de détection (limite de la méthode à citer dans le rapport).")
        st.dataframe(unk[["image_id", "caption"]].sample(min(15, len(unk)), random_state=1),
                     hide_index=True, width="stretch")
    else:
        st.success("Toutes les images ont une modalité détectée.")

# ----------------------------------------------------------------------------- 6. architecture
with tab_arch:
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica"];
      src [label="ROCOv2\\nimages + CSV", fillcolor="#e2e8f0"];
      raw [label="Zone brute\\n(HDFS / disque)", fillcolor="#bfdbfe"];
      etl [label="PySpark\\nnettoyage + enrichissement", fillcolor="#fed7aa"];
      silver [label="Parquet curated\\n(par split)", fillcolor="#bfdbfe"];
      ana [label="PySpark\\nanalyses", fillcolor="#fed7aa"];
      gold [label="Parquet gold\\n(7 tables)", fillcolor="#bfdbfe"];
      mongo [label="MongoDB\\nrecherche indexée", fillcolor="#bbf7d0"];
      ui [label="Streamlit\\ntableau de bord", fillcolor="#fbcfe8"];
      src -> raw -> etl -> silver -> ana -> gold -> mongo -> ui; silver -> mongo; }""")
    st.markdown("##### Flux de traitement")
    st.dataframe(pd.DataFrame([
        ("1", "01_bronze_to_silver.py", "CSV bruts", "Parquet curated + rapport qualité"),
        ("2", "02_analytics.py", "Parquet curated", "7 tables gold (concepts, mots, modalités…)"),
        ("3", "03_load_mongo.py", "curated + gold", "Collections MongoDB + index"),
        ("4", "04_benchmark.py", "CSV + Parquet", "reports/benchmark.json"),
        ("5", "app/dashboard.py", "Parquet / MongoDB", "Ce tableau de bord")],
        columns=["Étape", "Script", "Entrée", "Sortie"]), hide_index=True, width="stretch")

    bf = REPORTS / "benchmark.json"
    if bf.exists():
        bm = json.loads(bf.read_text())
        rows = [("Valeurs distinctes d'ID", "CSV", bm.get("csv_count_distinct_ids_s")),
                ("Valeurs distinctes d'ID", "Parquet", bm.get("parquet_count_distinct_ids_s")),
                ("Longueur moyenne des légendes", "CSV", bm.get("csv_avg_caption_len_s")),
                ("Longueur moyenne des légendes", "Parquet", bm.get("parquet_avg_caption_len_s"))]
        bdf = pd.DataFrame([r for r in rows if r[2] is not None], columns=["Requête", "Format", "Secondes"])
        a, b = st.columns(2)
        if len(bdf):
            fig = px.bar(bdf, x="Requête", y="Secondes", color="Format", barmode="group",
                         color_discrete_map={"CSV": "#94a3b8", "Parquet": TEAL})
            a.plotly_chart(style(fig, 340, "CSV contre Parquet"), width="stretch")
        sh = [(int(k_.split("shuffle")[1].split("_")[0]), v) for k_, v in bm.items() if "shuffle" in k_]
        if sh:
            fig = px.line(pd.DataFrame(sorted(sh), columns=["Partitions", "Secondes"]), x="Partitions", y="Secondes",
                          markers=True)
            b.plotly_chart(style(fig, 340, "Effet du nombre de partitions Spark"), width="stretch")
        mg = {k_: v for k_, v in bm.items() if k_.startswith("mongo")}
        if mg:
            st.json(mg)
    else:
        st.info("Lance `python etl/04_benchmark.py` pour afficher les performances ici.")