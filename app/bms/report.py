"""Rapport de maintenance d'une cellule : HTML autonome (graphique SVG intégré), imprimable, sans internet.

Le pied de page porte l'empreinte SHA-256 du contenu : le même rapport retrouvé plus tard peut être
comparé à celle inscrite au journal d'audit.
"""
import hashlib
import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config as C  # noqa: E402
from . import data as D  # noqa: E402

E = html.escape


def _chart_svg(hist, fc, eol: float, horizon_max: float = 1200) -> str:
    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=100)
    efc0 = fc["efc0"]
    cu = D.cu_points(hist)
    if len(cu):
        ax.step(hist["EFC"], hist["soh_last_cu"], where="post", color=C.NAVY, alpha=0.45, lw=1.2,
                label="dernier check-up connu")
        ax.scatter(cu["EFC"], cu["SoH"], color=C.NAVY, s=22, zorder=3, label="check-up (mesure)")
    g = fc["grid"]
    g = g[g["horizon"] <= horizon_max]
    x = np.r_[efc0, g["efc"].to_numpy()]
    ax.fill_between(x, np.r_[fc["soh_now"], g["low"].to_numpy()], np.r_[fc["soh_now"], g["high"].to_numpy()],
                    color=C.ACCENT, alpha=0.15, lw=0, label="intervalle 90 %")
    ax.plot(x, np.r_[fc["soh_now"], g["pred"].to_numpy()], color=C.ACCENT, lw=2, label="prévision")
    if np.isfinite(fc.get("reliable_until", np.inf)) and fc["reliable_until"] < horizon_max:
        ax.axvspan(efc0 + fc["reliable_until"], efc0 + horizon_max, color="#9c9c9c", alpha=0.12, lw=0)
        ax.text(efc0 + fc["reliable_until"], ax.get_ylim()[1], " extrapolation peu fiable", fontsize=8,
                va="top", color="#555")
    ax.axhline(eol, color="#444", ls="--", lw=1)
    ax.axvline(efc0, color=C.ACCENT, lw=1)
    ax.set_xlabel("EFC (cycles complets équivalents)")
    ax.set_ylabel("SoH (%)")
    ax.grid(color="#e6e6e6", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index("<svg"):]


def build(*, cid: str, corpus: str, group: str, fc: dict, status_label: str, settings: dict, hist,
          top_causes: list, calendar: dict | None, climate: dict | None, user: dict, model_label: str,
          generated_at: str) -> tuple[str, str]:
    """Renvoie (html, sha256 du contenu)."""
    def fmt_rul(x):
        if not np.isfinite(x):
            return "au-delà de l'horizon d'extrapolation"
        return "fin de vie atteinte" if x <= 0 else f"{x:,.0f} EFC".replace(",", " ")

    epd = D.efc_per_day(hist)
    days = (lambda x: f" (≈ {x / epd:.0f} jours au rythme actuel)" if np.isfinite(x) and x > 0 and epd and epd > 0 else "")
    try:
        from datetime import datetime
        generated_at = datetime.fromisoformat(generated_at).strftime("%d/%m/%Y à %H:%M")
    except Exception:
        pass
    warn = []
    if fc.get("in_sample"):
        warn.append("Cette cellule a servi à entraîner le modèle final figé : les écarts mesurés sur son "
                    "historique sont optimistes.")
    if not fc.get("interval_honest", True):
        warn.append(fc["interval_source"] + ".")
    if np.isfinite(fc.get("reliable_until", np.inf)):
        warn.append(f"Au-delà de {fc['reliable_until']:.0f} EFC d'horizon, la prévision remonte : extrapolation peu fiable.")
    causes = "".join(f"<li><b>{E(c['cause'])}</b> (facteur × {c['facteur']:.2f}, exposition {c['score']:.0f}/100) : "
                     f"{E(c['advice'])}</li>" for c in top_causes)
    cal = (f"<p>Perte attribuée au vieillissement calendaire : <b>{100 * calendar['part_calendaire']:.0f} %</b> "
           f"({calendar['calendaire']:.1f} pts), au cyclage : {calendar['cyclage']:.1f} pts "
           f"(ajustement sur {calendar['n_cu']} check-ups).</p>") if calendar else ""
    clim = (f"<p>Empreinte estimée : <b>{climate['g_per_kwh']:.0f} g CO₂e par kWh restitué</b> sur la vie de la cellule "
            f"(fabrication {climate['co2_fab']:.1f} kg, recharge {climate['co2_elec']:.2f} kg ; hypothèses de la page "
            f"Impact climatique).</p>") if climate else ""
    body = f"""
<header>
  <div class="brand">BMS Cellules · Data Squad × Daher</div>
  <h1>Rapport de maintenance · {E(D.cell_label(cid))}</h1>
  <div class="meta">{E(corpus)}{' · batterie ' + E(group) if group else ''} · émis le {E(generated_at)} UTC
  par {E(user.get('name', user.get('login', '?')))} ({E(C.ROLES.get(user.get('role', ''), {}).get('label', '?'))})</div>
</header>
<section class="status"><span class="badge">{E(status_label)}</span></section>
<table class="kpis"><tr>
  <td><div class="l">SoH estimé</div><div class="v">{fc['soh_now']:.1f} %</div></td>
  <td><div class="l">Usage</div><div class="v">{fc['efc0']:.0f} EFC</div><div class="s">{hist['age_days'].iloc[-1]:.0f} jours</div></td>
  <td><div class="l">RUL centrale</div><div class="v">{E(fmt_rul(fc['rul']))}</div><div class="s">{E(days(fc['rul']))}</div></td>
  <td><div class="l">RUL prudente (borne basse 90 %)</div><div class="v">{E(fmt_rul(fc['rul_prudent']))}</div><div class="s">{E(days(fc['rul_prudent']))}</div></td>
</tr></table>
<h2>Prévision du SoH</h2>
{_chart_svg(hist, fc, settings['soh_eol'])}
<p class="small">Seuil de fin de vie : {settings['soh_eol']:.0f} %. Modèle : {E(model_label)}, empreinte {E(fc['version'])}.
Incertitude : {E(fc['interval_source'])}.</p>
{''.join(f'<p class="warn">⚠ {E(w)}</p>' for w in warn)}
<h2>Causes probables de la dégradation</h2>
<ol>{causes}</ol>
{cal}
<h2>Impact climatique</h2>
{clim or '<p>Non calculé.</p>'}
<h2>Décision</h2>
<p>Règles appliquées : retrait sous {settings['soh_eol']:.0f} % ; maintenance si RUL prudente ≤ {settings['rul_maint_efc']:.0f} EFC ;
surveillance si SoH &lt; {settings['soh_watch']:.0f} % ou RUL prudente ≤ {settings['rul_watch_efc']:.0f} EFC.
Ce rapport aide la décision ; la remise en service reste signée par une personne habilitée.</p>
<table class="sign"><tr><td>Nom et visa du technicien :</td><td>Date :</td></tr></table>
"""
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    page = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<title>Rapport {E(D.cell_label(cid))}</title>
<style>
body {{ font-family: "Segoe UI", Inter, Arial, sans-serif; color: #191919; max-width: 880px; margin: 24px auto; padding: 0 20px; }}
header {{ border-bottom: 3px solid {C.NAVY}; padding-bottom: 10px; margin-bottom: 14px; }}
.brand {{ color: {C.ACCENT}; font-weight: 600; font-size: 13px; letter-spacing: .04em; text-transform: uppercase; }}
h1 {{ color: {C.NAVY}; margin: 4px 0; font-size: 24px; }} h2 {{ color: {C.NAVY}; font-size: 17px; margin-top: 22px; }}
.meta, .small {{ color: #666; font-size: 12.5px; }}
.badge {{ display: inline-block; padding: 4px 12px; border-radius: 999px; border: 1px solid #bbb; font-weight: 600; }}
table.kpis {{ width: 100%; border-collapse: separate; border-spacing: 8px; margin: 10px -8px; }}
table.kpis td {{ border: 1px solid #e3e8ef; border-radius: 10px; padding: 10px; vertical-align: top; width: 25%; }}
.l {{ color: #666; font-size: 11.5px; text-transform: uppercase; }} .v {{ font-size: 19px; font-weight: 650; }} .s {{ color: #666; font-size: 12px; }}
.warn {{ background: #fff7e0; border: 1px solid #f2d27a; border-radius: 8px; padding: 6px 10px; font-size: 13px; }}
table.sign {{ width: 100%; margin-top: 18px; }} table.sign td {{ border-top: 1px solid #999; padding-top: 34px; width: 50%; }}
footer {{ margin-top: 26px; color: #888; font-size: 11px; border-top: 1px solid #ddd; padding-top: 8px; }}
svg {{ width: 100%; height: auto; }}
@media print {{ body {{ margin: 0; }} }}
</style></head><body>{body}
<footer>Empreinte SHA-256 du contenu : {digest} · inscrite au journal d'audit du BMS.</footer>
</body></html>"""
    return page, digest
