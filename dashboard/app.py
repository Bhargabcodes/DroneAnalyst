"""Streamlit dashboard for Drone Security Analyst Agent (HTTP-only via API_URL)."""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def api_get(path: str, params: dict | None = None):
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{API_URL}{path}", params=params)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, json_body: dict | None = None):
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{API_URL}{path}", json=json_body)
    resp.raise_for_status()
    return resp.json()


def api_patch(path: str, json_body: dict):
    with httpx.Client(timeout=15.0) as client:
        resp = client.patch(f"{API_URL}{path}", json=json_body)
    resp.raise_for_status()
    return resp.json()


st.set_page_config(page_title="Drone Security Analyst", layout="wide")
st.title("Drone Security Analyst Agent")
st.caption(f"Connected API: `{API_URL}`")

try:
    health = api_get("/health")
    st.sidebar.success(f"API OK • Model: {health.get('model')} • Frames: {health.get('frames')}")
except Exception as exc:
    st.sidebar.error(f"Cannot reach API at {API_URL}: {exc}")
    st.stop()

try:
    summary = api_get("/summary")
    st.info(summary["summary"])
except Exception:
    st.caption("Summary temporarily unavailable.")

if st.sidebar.button("Reset Database"):
    api_post("/reset")
    st.sidebar.warning("Database reset.")
    st.rerun()

tab_video, tab_replay, tab_alerts, tab_search, tab_entities, tab_ask = st.tabs(
    ["Video Feed", "Replay", "Alerts", "Search", "Entities", "Ask"]
)

# ---- Tab 0: Video Feed ----
with tab_video:
    st.subheader("Process Video Feed → Text → Agent")
    st.caption(
        "Samples keyframes with ffmpeg, converts each frame to text + structured objects via Gemini "
        "(cached by image hash), then runs the full tracking, scoring, and alert agent."
    )
    c_start, c_int, c_max, c_wp, c_prov = st.columns(5)
    start_ts = c_start.text_input("Start timestamp (ISO)", value="2026-12-20T00:00:00")
    interval_s = c_int.number_input("Frame interval (s)", min_value=1, max_value=60, value=5)
    max_frames = c_max.number_input("Max frames", min_value=1, max_value=30, value=8)
    wp_choice = c_wp.selectbox("Waypoint", ["main_gate", "garage", "perimeter", "backyard", "cycle"])
    provider_choice = c_prov.selectbox("Vision engine", ["gemini", "auto", "yolo"])
    reset_first = st.checkbox("Reset previous run before processing", value=True)

    demo_videos = api_get("/videos")
    col_demo, col_up = st.columns(2)

    with col_demo:
        st.markdown("**Demo video clip**")
        if demo_videos:
            chosen_demo = st.selectbox("Choose clip", demo_videos)
            if st.button("Process demo video", type="primary"):
                with st.spinner(f"Sampling & analyzing {chosen_demo}..."):
                    with httpx.Client(timeout=180.0) as client:
                        resp = client.post(
                            f"{API_URL}/videos/process",
                            data={
                                "demo_name": chosen_demo,
                                "start_ts": start_ts,
                                "interval_s": str(int(interval_s)),
                                "max_frames": str(int(max_frames)),
                                "waypoint": wp_choice,
                                "provider": provider_choice,
                                "reset_first": str(reset_first).lower(),
                            },
                        )
                    if resp.status_code >= 400:
                        st.error(resp.text)
                    else:
                        data = resp.json()
                        st.success(
                            f"[{data.get('vision_provider', provider_choice).upper()}] "
                            f"Processed {data['frames_processed']} frames • "
                            f"{len(data['entities'])} entities • {len(data['alerts'])} alerts."
                        )
                        st.rerun()
        else:
            st.info("No demo videos found in data/videos/.")

    with col_up:
        st.markdown("**Upload your own clip**")
        uploaded = st.file_uploader("Video file", type=["mp4", "mov", "webm", "mkv", "avi"])
        if st.button("Process uploaded video") and uploaded is not None:
            with st.spinner(f"Sampling & analyzing {uploaded.name}..."):
                with httpx.Client(timeout=180.0) as client:
                    resp = client.post(
                        f"{API_URL}/videos/process",
                        data={
                            "start_ts": start_ts,
                            "interval_s": str(int(interval_s)),
                            "max_frames": str(int(max_frames)),
                            "waypoint": wp_choice,
                            "provider": provider_choice,
                            "reset_first": str(reset_first).lower(),
                        },
                        files={"video": (uploaded.name, uploaded.getvalue(), uploaded.type or "video/mp4")},
                    )
                if resp.status_code >= 400:
                    st.error(resp.text)
                else:
                    data = resp.json()
                    st.success(
                        f"[{data.get('vision_provider', provider_choice).upper()}] "
                        f"Processed {data['frames_processed']} frames • "
                        f"{len(data['entities'])} entities • {len(data['alerts'])} alerts."
                    )
                    st.rerun()

# ---- Tab 1: Replay ----
with tab_replay:
    st.subheader("Scenario Replay")
    scenarios = api_get("/scenarios")
    if not scenarios:
        st.info("No scenario files found.")
    else:
        selected = st.selectbox("Select scenario", scenarios)
        if st.button("Run scenario", type="primary"):
            with st.spinner(f"Running {selected}..."):
                result = api_post(f"/scenarios/{selected}/run")
            st.success(f"Processed {result['frames_processed']} frames.")
            st.rerun()

    frames = api_get("/frames", params={"limit": 200})
    if not frames:
        st.info("No frames logged yet. Run a scenario above.")
    else:
        for f in frames:
            with st.expander(f"{f['id']} • {f['ts']} • {f['waypoint']} ({f['mode']})"):
                img_path = f.get("image_path")
                if img_path and os.path.exists(img_path):
                    st.image(img_path, width=480)
                st.write(f["description"])
                detail = api_get(f"/frames/{f['id']}")
                if detail.get("detections"):
                    st.json(detail["detections"])
                else:
                    st.caption("No objects detected in this frame.")

# ---- Tab 2: Alerts ----
with tab_alerts:
    st.subheader("Alerts")
    col1, col2 = st.columns(2)
    sev_filter = col1.selectbox("Severity", ["all", "high", "medium", "review"])
    status_filter = col2.selectbox("Status", ["all", "confirmed", "possible"])
    params = {}
    if sev_filter != "all":
        params["severity"] = sev_filter
    if status_filter != "all":
        params["status"] = status_filter
    alerts = api_get("/alerts", params=params)
    if not alerts:
        st.info("No alerts matching filters.")
    else:
        for a in alerts:
            ack_label = "Acknowledged" if a["acknowledged"] else "Open"
            header = (
                f"[{a['severity'].upper()} / {a['status']}] {a['rule']} • "
                f"Entity {a['entity_id']} • {ack_label}"
            )
            with st.expander(header, expanded=not a["acknowledged"]):
                st.write(a["reason"])
                st.caption(
                    f"Evidence frames: {', '.join(a['evidence_frame_ids'])} • "
                    f"Created: {a['created_ts']} • Updated: {a['updated_ts']}"
                )
                if not a["acknowledged"]:
                    if st.button("Acknowledge", key=f"ack_{a['id']}"):
                        api_patch(f"/alerts/{a['id']}", {"acknowledged": True})
                        st.rerun()

# ---- Tab 3: Search ----
with tab_search:
    st.subheader("Search Frames")
    c1, c2, c3, c4 = st.columns(4)
    obj = c1.text_input("Object type (e.g. truck, person)")
    wp = c2.text_input("Waypoint (e.g. main_gate, garage)")
    ts_from = c3.text_input("From ISO time")
    ts_to = c4.text_input("To ISO time")
    if st.button("Search"):
        s_params = {"limit": 100}
        if obj.strip():
            s_params["object"] = obj.strip()
        if wp.strip():
            s_params["waypoint"] = wp.strip()
        if ts_from.strip():
            s_params["from"] = ts_from.strip()
        if ts_to.strip():
            s_params["to"] = ts_to.strip()
        matches = api_get("/frames", params=s_params)
        st.write(f"Found {len(matches)} frame(s).")
        if matches:
            st.dataframe(matches, use_container_width=True)

# ---- Tab 4: Entities ----
with tab_entities:
    st.subheader("Entities")
    entities = api_get("/entities")
    if not entities:
        st.info("No entities recorded yet.")
    else:
        for e in entities:
            badge = "Approved" if e["approved"] else "Unapproved"
            title = (
                f"{e['id']} • {e['colour']} {e['type']} • "
                f"{badge} • state={e['state']} • visits={e['visits']}"
            )
            with st.expander(title):
                detail = api_get(f"/entities/{e['id']}")
                st.write(
                    f"First seen: `{e['first_seen']}` • Last seen: `{e['last_seen']}` • "
                    f"Last waypoint: `{e['last_waypoint']}` • Plate: `{e.get('plate')}`"
                )
                if not e["approved"]:
                    if st.button("Approve entity", key=f"approve_{e['id']}"):
                        api_post(f"/entities/{e['id']}/approve")
                        st.rerun()
                st.caption("Detection history")
                st.json(detail.get("detections", []))

# ---- Tab 5: Ask ----
with tab_ask:
    st.subheader("Ask the Analyst")
    question = st.text_input("Ask a question about observed events (e.g. 'Who was at main_gate?')")
    if st.button("Ask"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                ans = api_post("/ask", {"question": question.strip()})
                st.write(ans["answer"])
                if ans.get("frame_ids"):
                    st.caption(f"Cited frames: {', '.join(ans['frame_ids'])}")
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    st.info("Q&A endpoint (/ask) will be enabled in Stage 4.")
                else:
                    st.error(f"API error: {exc.response.text}")
