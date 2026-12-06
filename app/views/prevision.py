"""Fiche cellule : choisir une cellule et une origine, voir le SoH prévu à chaque horizon (demande Daher)."""
import numpy as np
import pandas as pd
import streamlit as st

from bms import climate as K
from bms import config as C
from bms import data as D
from bms import diagnostics as G
from bms import models as M
from bms import report as R
from bms import security as S
from bms import ui

ctx = st.session_state["ctx"]
df, state, settings = ctx["df"], ctx["state"], ctx["settings"]
ui.hero("Fiche cellule & prévision du SoH",
        "Choisissez une cellule et une origine : historique connu, prévision à chaque horizon, intervalle à 90 % et fin de vie")
ui.demo_banner(ctx)

c1, c2 = st.columns([1.3, 1])
with c1:
    cid = ui.cell_picker(ctx, key="prev")
with c2:
    names = list(ctx["models"])
    default = [ctx["model"]] + (["mean_rate"] if "mean_rate" in names and ctx["model"] != "mean_rate" else [])
    chosen = st.multiselect("Modèles à comparer", names, default=default, format_func=M.label,
                            help="mean_rate (référence Daher) est toujours en gris.")
if not chosen:
    st.info("Choisissez au moins un modèle.")
    st.stop()

full = D.full_series(df, state, cid)
external = D.is_external(state, cid)
known = len(full) if external else state["cursor"][cid]
n = len(full)

c3, c4, c5 = st.columns([2.2, 1, 1])
with c3:
    explore = st.toggle("Mode exploration (origine libre, vérité terrain affichée)", value=not external, disabled=external,
                        help="Hors exploration, l'origine est « aujourd'hui » : la dernière ligne reçue par le BMS.")
    max_row = n - 1 if explore else known - 1
    origin = st.slider("Origine de la prévision (n° de résumé ≈ EFC)", 0, max(max_row, 1), min(known - 1, max_row),
                       key=f"origin_{cid}_{explore}")
with c4:
    horizon_max = st.number_input("Horizon affiché (EFC)", 100, C.EXTRAPOLATION_EFC, 1200, step=100)
with c5:
    show_truth = st.toggle("Vérité terrain", value=explore and not external)

fcs, errors = {}, {}
for m in chosen:
    try:
        fcs[m] = M.forecast(m, df, state, cid, origin, full, settings)
    except Exception as e:
        errors[m] = f"{type(e).__name__}: {e}"
for m, e in errors.items():
    st.error(f"Le modèle {m} a échoué sur cette cellule : {e}")
if not fcs:
    st.stop()

main = chosen[0] if chosen[0] in fcs else next(iter(fcs))
fc = fcs[main]
stt = M.status(fc, settings)
hist = full.iloc[: origin + 1]
epd = D.efc_per_day(hist)
g = fc["grid"]
proto = g[g["protocole"] & g["truth"].notna()]
mae = float(np.abs(proto["pred"] - proto["truth"]).mean()) if len(proto) else np.nan

grp = state["group"].get(cid, "")
st.markdown(f"**{D.cell_label(cid)}**{' · batterie ' + grp if grp else ''} &nbsp; {ui.badge(stt)} "
            f"<span class='small-note'>&nbsp; {M.label(main)}<span class='tech'> · empreinte {fc['version']} · "
            f"{fc['interval_source']}</span></span>",
            unsafe_allow_html=True)
if fc["in_sample"]:
    st.warning("Cette cellule a servi à entraîner le modèle final figé : l'erreur affichée ici est **optimiste** "
               "(le modèle a déjà vu cette série). Pour une erreur honnête, comparez avec mean_rate (réentraîné sans "
               "cette cellule) ou citez le score de validation croisée de l'équipe.", icon="⚠️")
k = st.columns(5)
last_cu = hist["soh_last_cu"].dropna()
ui.kpi(k[0], "SoH estimé à l'origine", f"{fc['soh_now']:.1f} %",
       f"dernier CU : {last_cu.iloc[-1]:.1f} % à {hist['EFC_last_cu'].dropna().iloc[-1]:.0f} EFC" if len(last_cu) else "aucun check-up")
ui.kpi(k[1], "Usage à l'origine", f"{fc['efc0']:.0f} EFC", f"{hist['age_days'].iloc[-1]:.0f} jours · {epd:.1f} EFC/j" if np.isfinite(epd) else "")
beyond = np.isfinite(fc["reliable_until"]) and fc["rul"] > fc["reliable_until"]
ui.kpi(k[2], "RUL centrale", ui.fmt_rul(fc["rul"]),
       f"⚠️ au-delà de la zone fiable ({fc['reliable_until']:.0f} EFC)" if beyond else
       (f"≈ {fc['rul'] / epd:.0f} jours" if np.isfinite(fc["rul"]) and epd > 0 else ""))
ui.kpi(k[3], "RUL prudente (90 %)", ui.fmt_rul(fc["rul_prudent"]),
       f"≈ {fc['rul_prudent'] / epd:.0f} jours" if np.isfinite(fc["rul_prudent"]) and epd > 0 else "borne basse de l'intervalle")
ui.kpi(k[4], "Erreur sur cette origine" + (" (vue à l'entraînement)" if fc["in_sample"] else ""),
       f"{mae:.2f} pts" if np.isfinite(mae) else "—",
       f"MAE sur {len(proto)} horizons vs vérité" if len(proto) else "vérité inconnue (futur)")

fig = ui.forecast_figure(full if (show_truth or explore) else hist, origin, fcs, names, settings["soh_eol"],
                         show_truth=show_truth, horizon_max=horizon_max)
st.plotly_chart(fig, width="stretch")

left, right = st.columns([1.4, 1])
with left:
    st.subheader("Prévisions aux horizons du protocole")
    rows = []
    for m, f in fcs.items():
        gg = f["grid"]
        gg = gg[gg["protocole"]] if gg["protocole"].any() else gg.head(40)
        gg = gg[gg["horizon"] <= horizon_max]
        rows.append(pd.DataFrame({"modèle": m, "horizon (EFC)": gg["horizon"], "EFC cible": gg["efc"],
                                  "SoH prévu (%)": gg["pred"], "borne basse": gg["low"], "borne haute": gg["high"],
                                  "vérité (%)": gg["truth"], "erreur": gg["pred"] - gg["truth"]}))
    tab = pd.concat(rows, ignore_index=True)
    st.dataframe(tab, hide_index=True, width="stretch", height=320,
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in tab.columns if c != "modèle"})
    st.download_button("⬇️ Télécharger ces prévisions (CSV)", tab.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       f"prevision_{D.cell_label(cid)}_origine{origin}.csv", "text/csv")
with right:
    st.subheader("Score officiel de la cellule")
    st.caption("Rejoue le protocole du serveur sur toute la cellule (une origine toutes les 8 lignes, cibles +8, +16…). "
               "Modèles réentraînés par pli : entraînés sans cette cellule. Modèle figé : il a vu la cellule, score optimiste.")
    if external:
        st.info("Cellule importée : pas de vérité terrain, score indisponible.")
    elif st.button("Calculer la MAE de la cellule", width="stretch"):
        res = []
        for m in fcs:
            with st.spinner(f"{m}…"):
                v, npairs = M.official_cell_mae(m, df, cid)
            res.append({"modèle": M.label(m), "MAE cellule (pts)": v, "paires": npairs,
                        "honnête": "non : cellule vue à l'entraînement" if M.in_sample(m, df, cid) else "oui"})
        st.dataframe(pd.DataFrame(res), hide_index=True, width="stretch",
                     column_config={"MAE cellule (pts)": st.column_config.NumberColumn(format="%.3f")})
    st.markdown("**Lecture pour l'expert**")
    st.markdown(
        f"- Les points bleu marine sont les **seules vraies mesures** de capacité (check-ups) ; entre deux, le SoH est estimé.\n"
        f"- La bande donne l'intervalle à **90 %** ; la RUL prudente utilise sa borne basse.\n"
        f"- Statut : {ui.status_text(stt)} — règles modifiables dans *Modèles, audit & sécurité*.")
st.subheader("Rapport de maintenance")
st.caption("Rapport HTML autonome (graphique intégré, imprimable, sans connexion) : état, prévision, causes probables, "
           "empreinte carbone, règles de décision et emplacement pour le visa. Son empreinte SHA-256 est inscrite au journal.")
rep_key = (cid, origin, main, fc["version"])
if st.button("📄 Préparer le rapport de cette cellule", disabled=not (S.can("ingest") or S.can("admin"))):
    key = f"{df['cell_id'].nunique()}-{len(df)}"
    ref = G.fleet_reference(df, key)
    ind = G.indicators(hist)
    sc = G.scores(ind, ref)
    att = G.attribution(ind, G.explain_model(ref, key))
    top = [{"cause": r["cause"], "facteur": r["facteur"], "score": sc[r["key"]], "advice": G.ADVICE[r["key"]]}
           for _, r in att.head(3).iterrows()]
    soh0 = float(hist["soh_last_cu"].dropna().iloc[0]) if hist["soh_last_cu"].notna().any() else 100.0
    clim = K.lifecycle(fc["efc0"], fc["rul"], soh0, settings["soh_eol"], K.DEFAULTS)
    corpus = df.loc[df["cell_id"] == cid, "corpus"]
    page, digest = R.build(cid=cid, corpus=corpus.iloc[0] if len(corpus) else "cellule importée",
                           group=state["group"].get(cid, ""), fc=fc, status_label=ui.status_text(stt),
                           settings=settings, hist=hist, top_causes=top, calendar=G.calendar_vs_cycling(hist),
                           climate=clim, user=S.current_user() or {}, model_label=M.label(main),
                           generated_at=D.now_iso())
    S.audit("rapport_maintenance", cell=cid, details=f"origine={origin}, modèle={main} v{fc['version']}", sha256=digest)
    st.session_state["report"] = (rep_key, page, digest)
rep = st.session_state.get("report")
if rep and rep[0] == rep_key:
    st.download_button("⬇️ Télécharger le rapport (HTML)", rep[1].encode("utf-8"),
                       f"rapport_{D.cell_label(cid)}_EFC{fc['efc0']:.0f}.html", "text/html", type="primary")
    st.caption(f"Empreinte SHA-256 : `{rep[2][:16]}…` · ouvrir dans un navigateur puis Imprimer → PDF si besoin.")

if st.session_state.get("_last_logged") != (cid, main):
    S.audit("consultation_fiche", cell=cid, details=f"modèle={main} v{fc['version']}")
    st.session_state["_last_logged"] = (cid, main)
