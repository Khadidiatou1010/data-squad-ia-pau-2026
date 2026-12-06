"""Enregistre automatiquement la vidéo de secours de la démo : docs/demo_interface.webm (+ .mp4 si ffmpeg).

Usage (racine du dépôt) :
    pip install playwright            # une fois
    python -m playwright install chromium   # une fois (inutile si Chrome ou Edge est installé)
    python scripts/record_demo.py     # lance l'interface, joue le scénario de docs/demo_interface.md, filme
Options : --url http://localhost:8501 (interface déjà lancée) · --lent (pauses plus longues pour commenter)

Le scénario clique comme un utilisateur : parc de cellules, préparation de la démo, retour de vol de la
batterie BAT-DEMO, fiche cellule (curseur d'origine), diagnostic, impact climatique, journal d'audit.
"""
import argparse
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def start_app(port: int) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "app.py"),
                             "--server.port", str(port), "--server.headless", "true"],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return proc
        except OSError:
            time.sleep(0.5)
    proc.kill()
    sys.exit("L'interface n'a pas démarré.")


def launch(p):
    for kw in ({"channel": "chrome"}, {"channel": "msedge"}, {}):
        try:
            return p.chromium.launch(headless=True, **kw)
        except Exception:
            continue
    sys.exit("Aucun navigateur : lancez « python -m playwright install chromium ».")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--lent", action="store_true")
    args = ap.parse_args()
    pause = 2.5 if args.lent else 1.4
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit("Installez d'abord Playwright : pip install playwright")

    proc = None
    url = args.url
    if not url:
        port = free_port()
        proc = start_app(port)
        url = f"http://localhost:{port}"
    tmp = OUT / "_video_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        with sync_playwright() as p:
            browser = launch(p)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(tmp),
                                      record_video_size={"width": 1440, "height": 900}, locale="fr-FR")
            page = ctx.new_page()

            def idle(extra=pause, timeout=240):
                end = time.time() + timeout
                time.sleep(0.8)
                while time.time() < end:
                    busy = page.locator("[data-testid='stStatusWidget'], [data-testid='stSpinner']").count()
                    if not busy:
                        break
                    time.sleep(0.5)
                time.sleep(extra)

            def scroll(total=1600, step=200):
                for _ in range(total // step):
                    page.mouse.wheel(0, step)
                    time.sleep(0.25 if not args.lent else 0.45)
                time.sleep(pause)

            def go(title):
                page.get_by_role("link", name=title).first.click()
                idle()
                page.mouse.move(900, 400)

            def click_when_enabled(name, timeout_s):
                """Clique dès que le bouton existe ET est actif (sur les vraies données, les calculs sont plus longs)."""
                end = time.time() + timeout_s
                btn = page.get_by_role("button", name=name)
                while time.time() < end:
                    try:
                        if btn.count() and btn.first.is_enabled():
                            btn.first.click()
                            return True
                    except Exception:
                        pass
                    time.sleep(0.5)
                return False

            def step(label, fn):
                """Une étape qui échoue est signalée et sautée : la vidéo continue."""
                try:
                    fn()
                except Exception as e:
                    print(f"Avertissement : étape « {label} » sautée ({type(e).__name__}: {str(e).splitlines()[0][:120]})")

            page.goto(url)
            idle(extra=pause + 1, timeout=900)                    # premier calcul du parc : peut être long
            page.mouse.move(900, 400)

            def preparer():
                if not click_when_enabled("Préparer la démo", 600):
                    raise RuntimeError("bouton « Préparer la démo » indisponible (rôle ?)")
                # attendre la confirmation : la batterie BAT-DEMO n'existe qu'une fois le calcul fini
                page.get_by_text("BAT-DEMO prête").first.wait_for(timeout=900_000)
                idle()
            step("Préparer la démo", preparer)
            scroll(1400)
            page.mouse.wheel(0, -5000)
            idle(0.5)

            def retour_de_vol():
                go("Retour de vol : import")
                page.get_by_text("une batterie (toutes ses cellules)").first.click()
                idle(0.6)
                try:                                              # choisir explicitement BAT-DEMO
                    box = page.locator("[data-testid='stMain'] [data-testid='stSelectbox']").first
                    if "BAT-DEMO" not in box.inner_text(timeout=5000):
                        box.click()
                        page.get_by_role("option", name="BAT-DEMO").first.click(timeout=5000)
                        idle(0.6)
                except Exception:
                    pass
                aucune = page.get_by_text("Aucune batterie définie").count() > 0
                if aucune or not click_when_enabled("Intégrer les données du vol", 60):
                    print("Avertissement : pas de batterie BAT-DEMO prête, retour de vol d'une seule cellule.")
                    page.get_by_text("une cellule", exact=True).first.click()
                    idle(0.6)
                    if not click_when_enabled("Intégrer les données du vol", 60):
                        raise RuntimeError("bouton d'intégration toujours désactivé")
                idle()
                scroll(800)
            step("Retour de vol", retour_de_vol)

            def fiche():
                go("Fiche cellule & prévision")
                slider = page.get_by_role("slider").first
                slider.focus()
                for key in ["PageUp"] * 3 + ["PageDown"] * 3:        # avance puis revient sur l'origine
                    page.keyboard.press(key)
                    idle(0.6, timeout=120)
                scroll(1200)
            step("Fiche cellule", fiche)

            step("Diagnostic", lambda: (go("Diagnostic de dégradation"), scroll(2400)))
            step("Impact climatique", lambda: (go("Impact climatique"), scroll(1200)))

            def audit():
                go("Modèles, audit & sécurité")
                page.get_by_role("tab", name="Journal d'audit").first.click()
                idle(pause + 1)
            step("Journal d'audit", audit)

            video = page.video
            ctx.close()
            browser.close()
            src = Path(video.path())
    finally:
        if proc:
            proc.terminate()

    webm = OUT / "demo_interface.webm"
    shutil.move(str(src), webm)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Vidéo : {webm} ({time.time() - t0:.0f} s de scénario)")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None
    if ffmpeg:
        mp4 = OUT / "demo_interface.mp4"
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], check=False)
        if mp4.exists():
            print(f"Vidéo MP4 : {mp4}")
    else:
        print("ffmpeg absent : la vidéo reste en .webm (lisible par Chrome, Edge, VLC). "
              "Pour un .mp4 : pip install imageio-ffmpeg puis relancer.")


if __name__ == "__main__":
    main()