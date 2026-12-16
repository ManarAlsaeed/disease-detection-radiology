"""Streamlit UI only. Logic lives in inference.py (model) and db.py (database).

Run from the repository root:  streamlit run app/app.py
"""
import io
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import auth
import db
import theme
from inference import (InvalidImageError, analyze, ask_result, explain_result, load_image,
                       make_report, result_from_case)


st.set_page_config(page_title="Chest X-ray Assistant", page_icon="🩻", layout="wide")
theme.apply_theme()
auth.init_auth()

# Initialize the SQLite database used for radiology cases
db.init_db()


# Display names are for the screen only; code and database keep the exact class strings
# (docs/interfaces.md v0.2, section 1).
DISPLAY = {"COVID": "COVID-19", "Lung_Opacity": "Lung Opacity",
           "Normal": "Normal", "Viral Pneumonia": "Viral Pneumonia"}
STATUS_ICON = {"pending": "🕒 pending", "in_review": "🔍 in review", "done": "✅ done"}
SOURCE_ICON = {"web": "💻", "phone": "📱", "api": "🔌", "demo": "🧪"}
API_PORT = 8000            # the phone page is served by the FastAPI app (app/api.py)
RESULTS = Path(__file__).resolve().parent.parent / "analysis" / "evaluation" / "results"
MAX_BATCH = 30             # images per batch upload


def local_ip():
    """IP address of this laptop on the Wi-Fi (what the phone must open)."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))          # no data is sent; only picks the network card
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def qr_png(text):
    """QR code image (PNG bytes), or None if the 'qrcode' library is not installed."""
    try:
        import qrcode
    except ImportError:
        return None
    buf = io.BytesIO()
    qrcode.make(text, box_size=6, border=2).save(buf, format="PNG")
    return buf.getvalue()


def show(cls):
    return DISPLAY.get(cls, cls) if cls else ""


def short_time(iso):
    """'2026-10-21T09:22:58+03:00' -> '21 Oct 09:22' (screen only; stored value stays ISO)."""
    if not iso:
        return ""
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %H:%M")
    except ValueError:
        return iso


def minutes_between(start, end):
    try:
        return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60
    except (TypeError, ValueError):
        return None


def fmt_wait(minutes):
    """12.4 -> '12 min', 135 -> '2 h 15 min' (screen only)."""
    if minutes is None:
        return ""
    m = int(round(minutes))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def highlight_critical(row):
    """Red background for rows the AI predicts as COVID (highest severity)."""
    crit = row.get("AI prediction") == DISPLAY["COVID"]
    return ["background-color: rgba(220, 53, 69, 0.15)" if crit else ""] * len(row)


def case_table(rows, with_position=True):
    """Readable table for the screen."""
    df = pd.DataFrame([{
        "case": r["case_id"],
        "from": SOURCE_ICON.get(r.get("source"), ""),
        "⚠️": "⚠️" if r.get("warnings") else "",
        "arrived": short_time(r["uploaded_at"]),
        "waiting": fmt_wait(db.waiting_minutes(r)),
        "AI prediction": show(r["predicted_class"]),
        "confidence": r["confidence"],
        "urgency": r["urgency_score"],
        "status": STATUS_ICON.get(r["status"], r["status"]),
        "radiologist": show(r["radiologist_label"]),
    } for r in rows])
    if with_position:
        df.insert(0, "#", range(1, len(df) + 1))
    return df


EXAMPLE_QUESTIONS = ["Why this result?", "How sure is the model?", "What does the heat map show?",
                     "What are the model's limits?"]


def explanation_box(res, key):
    """AI explanation of one result + questions about it (model/explain.py)."""
    with st.container(border=True):
        st.markdown("#### 🤖 AI explanation")
        try:
            st.write(explain_result(res))
        except Exception as e:                       # never break the page
            st.error(f"Explanation not available: {e}")
            return
        st.caption("Ask about this result. The assistant explains the model output only; it does "
                   "not diagnose or advise on treatment.")
        cols = st.columns(len(EXAMPLE_QUESTIONS))
        for col, q in zip(cols, EXAMPLE_QUESTIONS):
            if col.button(q, key=f"{key}-{q}"):
                st.session_state[f"{key}-q"] = q
        q = st.text_input("Your question", key=f"{key}-q",
                          placeholder="e.g. What is the second most likely class?")
        if q:
            try:
                out = ask_result(res, q)
                if out["source"] == "refused":
                    st.warning(out["answer"])
                else:
                    st.info(out["answer"])
                st.caption(f"Answer source: {out['source']}")
            except Exception as e:
                st.error(f"Could not answer: {e}")


def report_buttons(image, heatmap, res, case, key):
    """Download the result as a printable PDF report or as a PNG image."""
    cache_key = f"report-{key}-{case['status'] if case else 'unsaved'}"
    if cache_key not in st.session_state:               # build once, not on every click
        with st.spinner("Preparing the report..."):
            st.session_state[cache_key] = {fmt: make_report(image, heatmap, res, case, fmt)
                                           for fmt in ("pdf", "png")}
    files = st.session_state[cache_key]
    name = f"case_{case['case_id']}" if case else "xray_result"
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("🖨️ Report (PDF)", files["pdf"], file_name=f"{name}_report.pdf",
                       mime="application/pdf", key=f"{cache_key}-pdf", width="stretch")
    c2.download_button("🖼️ Report (PNG)", files["png"], file_name=f"{name}_report.png",
                       mime="image/png", key=f"{cache_key}-png", width="stretch")


TABLE_CONFIG = {
    "confidence": st.column_config.NumberColumn("confidence", format="percent"),
    "urgency": st.column_config.ProgressColumn("urgency", min_value=0.0, max_value=1.0,
                                               format="%.2f"),
}

# ---------------------------------------------------------------- Accounts (online demo)
DEMO_NOTICE = ("**Public demo.** Do not upload real patient images or any personal data. "
               "Use public sample X-rays only. Data may be deleted at any time.")


def login_page():
    """Log in / sign up. Only shown when accounts are on (XRAY_AUTH=1)."""
    st.write("")
    hero, form = st.columns([1.25, 1], gap="large")
    with hero:
        theme.scan_hero(height=520)
    with form:
        st.markdown("# Chest X-ray Assistant")
        st.markdown('<p class="xr-sub">Reads chest X-rays, shows where the model looked, and '
                    "puts the most urgent cases first in the radiologist's worklist.</p>",
                    unsafe_allow_html=True)
        st.warning(DEMO_NOTICE)
        log_tab, sign_tab = st.tabs(["Log in", "Create account"])
        with log_tab, st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary", width="stretch"):
                user = auth.check_login(u, p)
                if user:
                    st.session_state["user"] = user
                    st.rerun()
                st.error("Wrong username or password.")
        with sign_tab, st.form("signup"):
            u = st.text_input("Choose a username", help="3-30 characters: letters, numbers, _ . -")
            p = st.text_input("Password (at least 8 characters)", type="password")
            p2 = st.text_input("Repeat password", type="password")
            ok = st.checkbox("I understand this is a student demo and not a medical device. "
                             "I will not upload real patient images or personal data.")
            if st.form_submit_button("Create account", type="primary", width="stretch"):
                if not ok:
                    st.error("Tick the box to confirm you will use sample images only.")
                elif p != p2:
                    st.error("The two passwords are different. Type the same password twice.")
                else:
                    try:
                        st.session_state["user"] = auth.create_user(u, p)
                        st.rerun()
                    except auth.AuthError as e:
                        st.error(str(e))
        st.caption("Istanbul Arel University, Interdisciplinary Engineering Project, Fall 2026")


if auth.AUTH_ENABLED and not st.session_state.get("user"):
    login_page()
    st.stop()
OWNER = st.session_state.get("user") if auth.AUTH_ENABLED else None   # None = laptop mode


def save_case(img, res):
    """Save a case for the current user (raises auth.AuthError at the demo limit)."""
    auth.check_quota(OWNER)
    return db.save_case(img, res, source="web", owner=OWNER)


# Streamlit Community Cloud runs only this Streamlit app (no FastAPI phone page).
# APP_ONLY=1: the phone opens this same site, logs in, and uses Upload (camera).
APP_ONLY = os.environ.get("APP_ONLY", "0") == "1"


def phone_link():
    """Link for the phone page. Online: public address + this user's token (12 h)."""
    public = os.environ.get("PUBLIC_URL") or (f"https://{os.environ['SPACE_HOST']}"
                                              if os.environ.get("SPACE_HOST") else None)
    if APP_ONLY:
        return public or "(set PUBLIC_URL)"
    if not auth.AUTH_ENABLED:
        return f"http://{local_ip()}:{API_PORT}/mobile"
    if "phone_token" not in st.session_state:
        st.session_state["phone_token"] = auth.new_token(OWNER)
    base = f"{public}/api" if public else f"http://{local_ip()}:{API_PORT}"
    return f"{base}/mobile?token={st.session_state['phone_token']}"


# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.markdown("## Chest X-ray Assistant")
    st.caption("AI triage for a radiologist worklist")
    page = st.radio("Page", ["Dashboard", "Upload & Analyze", "Worklist", "Model & Study",
                             "Export"],
                    label_visibility="collapsed")
    st.divider()
    st.caption("**Model:** EfficientNet-B0 (provisional)  \n"
               "**Classes:** COVID-19, Lung Opacity, Normal, Viral Pneumonia  \n"
               "**Explanation:** Grad-CAM (approximate)")
    with st.expander("📱 Phone capture"):
        phone_url = phone_link()
        qr = qr_png(phone_url)
        if qr:
            st.image(qr, caption="Scan with the phone camera", width=170)
        st.code(phone_url, language=None)
        if APP_ONLY:
            st.caption("Open this site on the phone and log in with the same account. "
                       "In **Upload & Analyze**, tap **Upload**: the phone offers the camera.")
        elif auth.AUTH_ENABLED:
            st.caption("This link is personal (your cases) and valid for 12 hours. "
                       "Do not share it.")
        else:
            st.caption("The phone must be on the same Wi-Fi, and the API must be running:  \n"
                       "`uvicorn app.api:app --host 0.0.0.0 --port 8000`")
    if OWNER:
        st.caption(f"👤 Signed in as **{OWNER}**")
        if st.button("Log out", width="stretch"):
            st.session_state.clear()
            st.rerun()
    st.caption("Istanbul Arel University · Interdisciplinary Engineering Project · Fall 2026")

st.warning("⚕️ This tool assists radiologists and does not replace them. It is limited by "
           "its training data and is not a medical diagnosis.")
if auth.AUTH_ENABLED:
    st.info("🌐 " + DEMO_NOTICE)

# ---------------------------------------------------------------- Dashboard
if page == "Dashboard":
    st.title("Dashboard")
    rows = db.get_worklist(include_done=True, owner=OWNER)
    if not rows:
        theme.scan_hero(height=360)
        st.info("No cases yet. Go to **Upload & Analyze** to add the first X-ray.")
    else:
        df = pd.DataFrame(rows)
        counts = df["status"].value_counts()
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total cases", len(df))
        k2.metric("🕒 Pending", int(counts.get("pending", 0)))
        k3.metric("🔍 In review", int(counts.get("in_review", 0)))
        k4.metric("✅ Done", int(counts.get("done", 0)))
        k5.metric("⚠️ Flagged", int(df["warnings"].fillna("").astype(bool).sum()))

        left, right = st.columns(2)
        with left:
            st.subheader("Cases by AI prediction")
            by_class = (df["predicted_class"].map(show).value_counts()
                        .reindex([DISPLAY[c] for c in db.CLASSES], fill_value=0))
            st.bar_chart(by_class, horizontal=True, x_label="cases", y_label="")
        with right:
            st.subheader("Next cases to read (AI priority)")
            nxt = db.get_worklist(owner=OWNER)[:5]
            if nxt:
                st.dataframe(case_table(nxt)[["#", "case", "AI prediction", "urgency", "status"]],
                             hide_index=True, column_config=TABLE_CONFIG,
                             width="stretch")
            else:
                st.success("All cases are done.")

        done = df[df["status"] == "done"].copy()
        st.subheader("Reading results")
        r1, r2, r3 = st.columns(3)
        if len(done):
            done["ttd"] = [minutes_between(u, r) for u, r in zip(done["uploaded_at"],
                                                                 done["read_at"])]
            agree = (done["radiologist_label"] == done["predicted_class"]).mean()
            r1.metric("Radiologist agreed with AI", f"{agree:.0%}",
                      help="Share of done cases where the radiologist label equals the AI prediction.")
            ttd = done["ttd"].dropna()
            r2.metric("Average time to diagnosis", f"{ttd.mean():.0f} min" if len(ttd) else "-",
                      help="read_at minus uploaded_at, for done cases.")
            crit = done[done["predicted_class"] == "COVID"]["ttd"].dropna()
            r3.metric("… for COVID-19 cases", f"{crit.mean():.0f} min" if len(crit) else "-")
            with st.expander("AI prediction vs radiologist label (done cases)"):
                tab = pd.crosstab(done["predicted_class"].map(show),
                                  done["radiologist_label"].map(show).fillna("(no label)"),
                                  rownames=["AI prediction"], colnames=["Radiologist"])
                st.dataframe(tab, width="stretch")
                st.caption("Diagonal = the radiologist agreed. Other cells = cases where the "
                           "radiologist corrected the AI.")
        else:
            r1.info("No case is done yet. Results appear after the radiologist reads cases.")
        st.caption("Live numbers from this demo database, for illustration. The waiting-time "
                   "study (FIFO vs AI) is done with the simulation model.")

# ---------------------------------------------------------------- Upload
elif page == "Upload & Analyze":
    st.title("Upload & Analyze")
    one_tab, batch_tab = st.tabs(["One image", f"Several images (up to {MAX_BATCH})"])
    with one_tab:
        file = st.file_uploader("Upload a chest X-ray (PNG or JPG, max 10 MB)",
                                type=["png", "jpg", "jpeg"])
        if file:
            key = f"{file.name}-{file.size}"
            if st.session_state.get("key") != key:          # analyze once per file
                st.session_state.update(key=key, img=None, res=None, saved=None, error=None)
                try:
                    img = load_image(file.name, file.getvalue())
                    with st.spinner("Analyzing..."):
                        res = analyze(img)
                    st.session_state.update(img=img, res=res)
                except InvalidImageError as e:
                    st.session_state["error"] = str(e)
                except Exception as e:                       # model error: no crash
                    st.session_state["error"] = f"Analysis failed: {e}"

            if st.session_state["error"]:
                st.error(st.session_state["error"])
            else:
                img, res = st.session_state["img"], st.session_state["res"]
                not_xray = not res.get("is_xray", True)
                for w in res["warnings"]:
                    st.warning(f"⚠️ Image check: {w}")

                if not_xray:
                    st.image(img, caption="Uploaded image", width=350)
                    st.error("⛔ **This does not look like a chest X-ray. No diagnosis is given.** "
                             "The model can only classify chest X-rays. Nothing was added to the worklist.")
                    if st.button("It is a chest X-ray: add anyway"):
                        try:
                            st.session_state["saved"] = save_case(img, res)
                            st.rerun()
                        except auth.AuthError as e:
                            st.error(str(e))
                    if st.session_state["saved"]:
                        st.success(f"Saved as case #{st.session_state['saved']}.")
                    st.stop()

                col1, col2 = st.columns(2)
                col1.image(img, caption="Original", width="stretch")
                col2.image(res["heatmap"], caption="Grad-CAM heatmap (approximate)", width="stretch")

                st.subheader(f"AI prediction: {show(res['class'])}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Confidence", f"{res['confidence']:.1%}")
                m2.metric("Urgency score", f"{db.urgency_score(res['probabilities']):.2f}")
                m3.metric("Model", res["model_name"])
                probs = pd.Series({show(c): p for c, p in res["probabilities"].items()})
                st.bar_chart(probs, horizontal=True, x_label="probability", y_label="")
                explanation_box(res, key=f"up-{key}")

                saved = st.session_state["saved"]
                report_buttons(img, res["heatmap"], res, db.get_case(saved) if saved else None,
                               key=f"up-{key}")
                if saved:
                    st.success(f"Saved as case #{saved}. "
                               "Open the **Worklist** to see its place in the queue.")
                elif res["warnings"]:
                    # Possibly not a chest X-ray: do not add it by default (priority is never
                    # changed automatically; the user decides whether it is a real X-ray).
                    st.error("⛔ **This may not be a chest X-ray.** The model always picks one of its "
                             "4 classes, even for an image that is not an X-ray, so this prediction is "
                             "not reliable. It was not added to the worklist.")
                    if st.button("It is a chest X-ray: add anyway"):
                        try:
                            st.session_state["saved"] = save_case(img, res)
                            st.rerun()
                        except auth.AuthError as e:
                            st.error(str(e))
                elif st.button("➕ Add to worklist", type="primary"):
                    try:
                        st.session_state["saved"] = save_case(img, res)
                        st.rerun()
                    except auth.AuthError as e:
                        st.error(str(e))

    with batch_tab:
        files = st.file_uploader("Upload several chest X-rays (PNG or JPG, max 10 MB each)",
                                 type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                                 key="batch-files")
        if files and len(files) > MAX_BATCH:
            st.error(f"Please upload at most {MAX_BATCH} images at a time.")
        elif files and st.button(f"Analyze and add {len(files)} image(s)", type="primary"):
            out, bar = [], st.progress(0.0, text="Analyzing...")
            for i, f in enumerate(files, 1):
                row = {"file": f.name, "AI prediction": "", "confidence": None,
                       "urgency": None, "result": ""}
                try:
                    img = load_image(f.name, f.getvalue())
                    res = analyze(img)
                    if not res.get("is_xray", True):
                        row["result"] = "Not a chest X-ray (held, not added)"
                    else:
                        row.update({"AI prediction": show(res["class"]),
                                    "confidence": res["confidence"],
                                    "urgency": db.urgency_score(res["probabilities"])})
                        if res["warnings"]:
                            row["result"] = "⛔ held: may not be a chest X-ray (not added)"
                        else:
                            row["result"] = f"✅ added as case #{save_case(img, res)}"
                except (InvalidImageError, auth.AuthError) as e:
                    row["result"] = f"❌ {e}"
                except Exception as e:                  # one bad file must not stop the batch
                    row["result"] = f"❌ analysis failed: {e}"
                out.append(row)
                bar.progress(i / len(files), text=f"Analyzed {i} of {len(files)}")
            bar.empty()
            st.session_state["batch-out"] = out
        if st.session_state.get("batch-out"):
            out = pd.DataFrame(st.session_state["batch-out"])
            added = int(out["result"].str.startswith("✅").sum())
            st.success(f"{added} of {len(out)} image(s) added to the worklist. "
                       "Open the **Worklist** to see the new reading order.")
            st.dataframe(out, hide_index=True, column_config=TABLE_CONFIG, width="stretch")
            st.caption("Held images can be checked one by one in the **One image** tab, "
                       "and added anyway if they are real chest X-rays.")

# ---------------------------------------------------------------- Worklist
elif page == "Worklist":
    st.title("Radiologist Worklist")
    view = st.radio("Reading order", ["AI priority", "FIFO (arrival order)", "Compare FIFO vs AI"],
                    horizontal=True)
    f1, f2, f3, f4 = st.columns([2.2, 1.6, 1.2, 1])
    pick_cls = f1.multiselect("AI prediction", db.CLASSES, default=db.CLASSES, format_func=show)
    pick_src = f2.multiselect("From", list(SOURCE_ICON), default=list(SOURCE_ICON),
                              format_func=lambda x: f"{SOURCE_ICON[x]} {x}")
    only_flag = f3.checkbox("Only ⚠️ flagged")
    show_done = f3.checkbox("Show done cases")
    live = f4.toggle("🔄 Live", help="Refresh the table every 10 seconds, so cases sent from "
                                    "the phone appear by themselves.")
    order = "fifo" if view.startswith("FIFO") else "ai"

    def keep(r):
        """Filters only hide rows from the screen; the queue order itself is not changed."""
        return (r["predicted_class"] in pick_cls and (r.get("source") or "web") in pick_src
                and (not only_flag or bool(r.get("warnings") or r.get("flag"))))

    @st.fragment(run_every=10 if live else None)
    def live_table():
        newest = max((r["case_id"] for r in db.get_worklist(include_done=True, owner=OWNER)),
                     default=0)
        seen = st.session_state.get("newest_seen")
        if seen is not None and newest > seen:
            for r in db.get_worklist(include_done=True, order="fifo", owner=OWNER):
                if r["case_id"] > seen:
                    st.toast(f"{SOURCE_ICON.get(r.get('source'), '')} New case #{r['case_id']}: "
                             f"{show(r['predicted_class'])}", icon="🩻")
        st.session_state["newest_seen"] = newest
        if newest == 0:
            st.info("No cases yet. Go to **Upload & Analyze** to add the first X-ray.")
            return

        if view == "Compare FIFO vs AI":
            st.info("Visual illustration of the reading order only. "
                    "Waiting-time results come from the simulation study.")
            cmp = pd.DataFrame([r for r in db.compare_orders(include_done=show_done, owner=OWNER)
                                if keep(r)])
            if cmp.empty:
                st.info("No cases match the filters.")
                return
            crit = cmp[cmp["predicted_class"] == "COVID"]
            if len(crit):
                a, b, c = st.columns(3)
                a.metric("COVID-19 cases: average position (FIFO)",
                         f"{crit['fifo_position'].mean():.1f}")
                b.metric("COVID-19 cases: average position (AI)",
                         f"{crit['ai_position'].mean():.1f}",
                         delta=f"{crit['ai_position'].mean() - crit['fifo_position'].mean():.1f}",
                         delta_color="inverse")
                c.metric("Places moved up (average)", f"{crit['moved_up'].mean():.1f}")
            table = pd.DataFrame({
                "case": cmp["case_id"],
                "from": cmp["source"].map(lambda x: SOURCE_ICON.get(x, "")),
                "⚠️": cmp["flag"],
                "arrived": cmp["uploaded_at"].map(short_time),
                "AI prediction": cmp["predicted_class"].map(show),
                "urgency": cmp["urgency_score"],
                "FIFO position": cmp["fifo_position"],
                "AI position": cmp["ai_position"],
                "moved up": cmp["moved_up"],
            })
            st.dataframe(table.style.apply(highlight_critical, axis=1), hide_index=True,
                         column_config=TABLE_CONFIG, width="stretch")
            st.caption("Position 1 is read first (positions are in the full queue, before "
                       "filters). 'moved up' = how many places earlier the AI order reads the "
                       "case compared with FIFO.")
        else:
            rows = [r for r in db.get_worklist(include_done=show_done, order=order, owner=OWNER)
                    if keep(r)]
            if not rows:
                st.info("No cases match the filters.")
                return
            st.dataframe(case_table(rows).style.apply(highlight_critical, axis=1),
                         hide_index=True, column_config=TABLE_CONFIG, width="stretch")
            waiting = [db.waiting_minutes(r) for r in rows if r["status"] != "done"]
            if waiting:
                st.caption(f"Not done: {len(waiting)} case(s). Longest wait: "
                           f"{fmt_wait(max(waiting))}.")
        st.caption("Red rows: AI predicts COVID-19 (most urgent class). ⚠️ = image check "
                   "warning (priority is NOT changed). From: 💻 laptop, 📱 phone, 🧪 demo. "
                   "The radiologist decides."
                   + (f"  ·  Updated {datetime.now().strftime('%H:%M:%S')}" if live else ""))

    live_table()

    if view == "Compare FIFO vs AI":
        ids = [r["case_id"] for r in db.compare_orders(include_done=show_done, owner=OWNER) if keep(r)]
    else:
        ids = [r["case_id"] for r in db.get_worklist(include_done=show_done, order=order, owner=OWNER)
               if keep(r)]
    if ids:
        st.divider()
        case_id = st.selectbox("Open case", ids, format_func=lambda i: f"Case #{i}")
        row = db.get_case(int(case_id))
        c1, c2 = st.columns(2)
        c1.image(row["image_path"], caption="Original", width="stretch")
        c2.image(row["heatmap_path"], caption="Grad-CAM heatmap (approximate)", width="stretch")
        st.write(f"**Status:** {STATUS_ICON.get(row['status'], row['status'])}  |  "
                 f"**AI prediction:** {show(row['predicted_class'])} ({row['confidence']:.1%})  |  "
                 f"**Arrived:** {short_time(row['uploaded_at'])}  |  "
                 f"**Model:** {row['model_name'] or 'unknown'}")
        for w in db.warnings_list(row):
            st.warning(f"⚠️ Image check: {w} The case keeps its priority; please check the image.")
        with st.expander("🤖 Explain this result"):
            explanation_box(result_from_case(row), key=f"case-{row['case_id']}")
        report_buttons(row["image_path"], row["heatmap_path"], result_from_case(row), row,
                       key=f"case-{row['case_id']}")
        with st.popover("🗑️ Remove this case"):
            st.write("Only for test or invalid images (for example a photo that is not an X-ray). "
                     "The case and its images are deleted.")
            if st.button("Yes, remove it", key=f"del-{row['case_id']}", type="primary"):
                db.delete_case(row["case_id"])
                st.rerun()

        try:
            if row["status"] == "pending":
                if st.button("🔍 Start review", type="primary"):
                    db.start_review(row["case_id"])
                    st.rerun()
            elif row["status"] == "in_review":
                label = st.selectbox("Radiologist label (final decision)", db.CLASSES,
                                     index=db.CLASSES.index(row["predicted_class"]),
                                     format_func=show)
                note = st.text_area("Note (optional)", max_chars=db.NOTE_MAX, height=80,
                                    placeholder="e.g. Bilateral opacities. Agree with the AI.",
                                    key=f"note-{row['case_id']}")
                b1, b2 = st.columns(2)
                if b1.button("✅ Mark as done", type="primary"):
                    db.mark_done(row["case_id"], label, note)
                    st.rerun()
                if b2.button("↩️ Back to pending"):
                    db.set_status(row["case_id"], "pending")
                    st.rerun()
            else:
                st.success(f"Read at {short_time(row['read_at'])} (waited "
                           f"{fmt_wait(db.waiting_minutes(row))}), radiologist label: "
                           f"{show(row['radiologist_label'])}")
                if row.get("note"):
                    st.info(f"📝 Note: {row['note']}")
        except ValueError as e:
            st.error(str(e))

# ---------------------------------------------------------------- Model & Study
elif page == "Model & Study":
    st.title("Model & Study results")
    st.caption("All numbers on this page are read from `analysis/evaluation/results/` "
               "(output of the evaluation and simulation scripts). Nothing is typed by hand.")

    def read_csv(name, folder=RESULTS):
        path = folder / name
        return pd.read_csv(path) if path.exists() else None

    def show_png(name, caption, col=st):
        if (RESULTS / name).exists():
            col.image(str(RESULTS / name), caption=caption, width="stretch")

    NAMES = {"efficientnet_b0": "EfficientNet-B0 (used in the app)", "resnet50": "ResNet50",
             "densenet121": "DenseNet121"}
    t1, t2, t3 = st.tabs(["🧠 Model test results", "⚖️ Cost-sensitive threshold",
                          "⏱️ Waiting-time simulation"])

    with t1:
        ms, pc = read_csv("model_summary.csv"), read_csv("per_class_metrics.csv")
        if ms is None or pc is None:
            st.info("Result files not found. Run `python analysis/evaluation/step1_model_evaluation.py`.")
        else:
            main = ms[ms["model"] == "efficientnet_b0"].iloc[0]
            eff = pc[pc["model"] == "efficientnet_b0"]
            st.markdown(f"**EfficientNet-B0 on the test set ({int(eff['support'].sum()):,} images)**")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Accuracy", f"{main['accuracy']:.1%}", help=f"95% CI {main['accuracy_ci']}")
            k2.metric("Macro F1", f"{main['macro_f1']:.3f}", help=f"95% CI {main['macro_f1_ci']}")
            k3.metric("Macro recall", f"{main['macro_recall']:.3f}")
            k4.metric("Macro ROC-AUC", f"{main['macro_roc_auc']:.4f}")

            st.subheader("Per class")
            st.dataframe(pd.DataFrame({
                "class": eff["class"].map(show), "test images": eff["support"],
                "precision": eff["precision"], "recall (sensitivity)": eff["recall"],
                "recall 95% CI": eff["recall_ci"], "F1": eff["f1"], "ROC-AUC": eff["roc_auc"],
            }), hide_index=True, width="stretch", column_config={
                k: st.column_config.NumberColumn(format="%.4f")
                for k in ("precision", "recall (sensitivity)", "F1", "ROC-AUC")})
            c1, c2 = st.columns(2)
            show_png("confusion_efficientnet_b0.png", "Confusion matrix (test set)", c1)
            show_png("roc_efficientnet_b0.png", "ROC curves (test set)", c2)

            st.subheader("Three models compared")
            st.dataframe(pd.DataFrame({
                "model": ms["model"].map(lambda m: NAMES.get(m, m)),
                "accuracy": ms["accuracy"], "accuracy 95% CI": ms["accuracy_ci"],
                "macro F1": ms["macro_f1"], "macro recall": ms["macro_recall"],
                "macro ROC-AUC": ms["macro_roc_auc"],
            }), hide_index=True, width="stretch")
            pw = read_csv("pairwise_comparison.csv")
            if pw is not None:
                with st.expander("Are the differences significant? (McNemar test)"):
                    st.dataframe(pw, hide_index=True, width="stretch")
            st.warning("These numbers are on test images from the same public dataset. On new "
                       "images from other hospitals the model is weaker (see the midterm report).")

    with t2:
        val_dir = RESULTS / "validation_tuned"
        choices = (["Tuned on the validation set", "Tuned on half of the test set"]
                   if (val_dir / "threshold_results.csv").exists()
                   else ["Tuned on half of the test set"])
        which = st.radio("Threshold version", choices, horizontal=True)
        folder = val_dir if which.startswith("Tuned on the validation") else RESULTS
        thr = read_csv("threshold_results.csv", folder)
        if thr is None:
            st.info("Run `python analysis/evaluation/step2_threshold_urgency.py`.")
        else:
            st.write("Question: when should the app call an image **abnormal**? Missing a sick "
                     "patient (false negative) costs more than a false alarm (false positive). "
                     "`cost_ratio_fn_fp` = how many times more.")
            st.dataframe(thr, hide_index=True, width="stretch", column_config={
                "sensitivity": st.column_config.NumberColumn(format="percent"),
                "specificity": st.column_config.NumberColumn(format="percent")})
            base = thr.iloc[0]
            main = thr[(thr["cost_ratio_fn_fp"] == 5) & thr["threshold"].notna()]
            if len(main):
                m = main.iloc[0]
                a, b, c = st.columns(3)
                a.metric("Missed sick patients", int(m["false_negatives"]),
                         delta=int(m["false_negatives"] - base["false_negatives"]),
                         delta_color="inverse", help="vs. the default rule (first row)")
                b.metric("False alarms", int(m["false_positives"]),
                         delta=int(m["false_positives"] - base["false_positives"]),
                         delta_color="inverse")
                c.metric("Threshold on 1 − P(Normal)", f"{m['threshold']:.2f}")
            if (folder / "cost_curve.png").exists():
                st.image(str(folder / "cost_curve.png"), caption="Cost per 100 cases vs threshold",
                         width="stretch")

    with t3:
        sim = read_csv("simulation_summary.csv")
        if sim is None:
            st.info("Run `python analysis/evaluation/step3_simulation.py`.")
        else:
            st.write("Discrete-event simulation (SimPy) of one radiologist reading a queue: "
                     "first-come-first-served (FIFO) vs. the AI priority order. "
                     "Mean of the runs, ± 95% confidence half-width, in minutes.")
            scen = st.selectbox("Scenario", list(dict.fromkeys(sim["scenario"])))
            d = sim[sim["scenario"] == scen].copy()
            d["value"] = [f"{m:.1f} ± {h:.1f}" if "count" not in met else f"{m:.0f}"
                          for m, h, met in zip(d["mean"], d["ci95_half_width"], d["metric"])]
            table = d.pivot(index="metric", columns="strategy", values="value")
            table = table.reindex(list(dict.fromkeys(d["metric"])))[["FIFO", "AI priority"]]
            st.dataframe(table, width="stretch")
            wait = d[d["metric"].str.startswith("mean wait, true")]
            if len(wait):
                chart = wait.pivot(index="metric", columns="strategy", values="mean")
                chart.index = [i.replace("mean wait, true ", "") for i in chart.index]
                st.bar_chart(chart, stack=False, x_label="", y_label="mean wait (min)")
            st.caption("AI priority makes sick patients wait less and Normal patients wait more; "
                       "under high load some Normal cases wait very long (starvation).")
            show_png("simulation_waits.png", "Waiting times (from the simulation script)")

# ---------------------------------------------------------------- Export
else:
    st.title("Export for the simulation")
    st.write("Columns: `" + ", ".join(db.EXPORT_COLUMNS) + "`. All cases, including done. "
             "Times are ISO 8601.")
    csv_text = db.export_csv(owner=OWNER)
    st.dataframe(pd.read_csv(io.StringIO(csv_text)), hide_index=True, width="stretch")
    st.download_button("⬇️ Download worklist.csv", csv_text, file_name="worklist.csv",
                       mime="text/csv", type="primary")
