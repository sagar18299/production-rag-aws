"""Streamlit Chat, Multi-Tenant ACL Simulator, Document Upload, and Feedback UI."""

from __future__ import annotations

import os

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import httpx
import streamlit as st

API_BASE = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")
COGNITO_APP_CLIENT_ID = os.getenv("COGNITO_APP_CLIENT_ID", "").strip()
COGNITO_REGION = os.getenv("COGNITO_REGION", os.getenv("AWS_REGION", "ap-south-1")).strip()

st.set_page_config(page_title="Production RAG Console", layout="wide")
st.title("Production-Grade RAG Console (Bedrock + LiteLLM + Qdrant + DynamoDB)")

with st.sidebar:
    st.header("Authentication & Tenant Context")
    default_mode_index = 0 if COGNITO_APP_CLIENT_ID else 1
    auth_mode = st.radio(
        "Auth Mode",
        options=["Cognito Sign-In", "API Key (Local Dev)"],
        index=default_mode_index,
    )

    auth_headers: dict[str, str] = {}
    if auth_mode == "Cognito Sign-In":
        if not COGNITO_APP_CLIENT_ID:
            st.warning("COGNITO_APP_CLIENT_ID is not configured.")
        elif "cognito_id_token" in st.session_state:
            st.success(f"Signed in as {st.session_state['cognito_user']}")
            if st.button("Sign Out"):
                st.session_state.pop("cognito_id_token", None)
                st.session_state.pop("cognito_user", None)
                st.rerun()
            auth_headers = {"Authorization": f"Bearer {st.session_state['cognito_id_token']}"}
        else:
            username = st.text_input("Email / Username", value="smoke-admin@example.com")
            password = st.text_input("Password", type="password")
            if st.button("Sign In"):
                try:
                    idp = boto3.client(
                        "cognito-idp",
                        region_name=COGNITO_REGION,
                        config=Config(signature_version=UNSIGNED),
                    )
                    resp = idp.initiate_auth(
                        ClientId=COGNITO_APP_CLIENT_ID,
                        AuthFlow="USER_PASSWORD_AUTH",
                        AuthParameters={"USERNAME": username, "PASSWORD": password},
                    )
                    st.session_state["cognito_id_token"] = resp["AuthenticationResult"]["IdToken"]
                    st.session_state["cognito_user"] = username
                    st.rerun()
                except Exception as exc:
                    st.error(f"Sign-in failed: {exc}")
    else:
        preset = st.selectbox(
            "Simulate Caller Identity",
            options=[
                ("Acme Admin (admin, engineering, hr)", "dev-admin-key"),
                ("Acme Engineer (engineering only)", "dev-eng-key"),
                ("Beta Corp User (tenant isolation test)", "dev-beta-key"),
            ],
            format_func=lambda x: x[0],
        )
        api_key = st.text_input("X-API-Key", value=preset[1], type="password")
        if api_key:
            auth_headers = {"X-API-Key": api_key}

    session_id = st.text_input("Chat Session ID", value="demo-session-1")
    use_cache = st.checkbox("Enable Tenant-Scoped Redis Cache", value=True)

    st.divider()
    st.header("Ingest Document")
    uploaded = st.file_uploader(
        "Upload PDF / MD / TXT / CSV / HTML", type=["pdf", "md", "txt", "csv", "html"]
    )
    roles_input = st.text_input("Allowed Roles (comma-separated)", value="engineering")
    if uploaded and st.button("Ingest File"):
        if not auth_headers:
            st.warning("Please sign in first.")
        else:
            with st.spinner("Extracting, chunking, and embedding document..."):
                try:
                    with httpx.Client(timeout=180.0) as client:
                        resp = client.post(
                            f"{API_BASE}/v1/ingest/file",
                            headers=auth_headers,
                            files={"file": (uploaded.name, uploaded.getvalue())},
                            data={"access_roles": roles_input},
                        )
                    if resp.status_code == 200:
                        st.success(f"Indexed: {resp.json()}")
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except httpx.HTTPError as exc:
                    st.error(f"Ingestion request failed: {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            m = msg["meta"]
            st.caption(
                f"Model: `{m['model_answer']}` | Prompt: `{m['prompt_version']}` | "
                f"Cache Hit: `{m['cache_hit']}` | Grounding: `{msg.get('grounding', 1.0):.2f}` | "
                f"Latency: `{m['latency_ms']}ms`"
            )
        if msg.get("citations"):
            with st.expander(f"Citations ({len(msg['citations'])})"):
                for c in msg["citations"]:
                    st.markdown(
                        f"**[{c['index']}] `{c['source']}`** (score: `{c['score']:.3f}`)\n> {c['excerpt']}"
                    )

question = st.chat_input("Ask a question grounded in your tenant documents...")
if question:
    if not auth_headers:
        st.warning("Please sign in first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            resp = None
            try:
                with httpx.Client(timeout=180.0) as client:
                    resp = client.post(
                        f"{API_BASE}/v1/query",
                        headers=auth_headers,
                        json={
                            "question": question,
                            "session_id": session_id or None,
                            "use_cache": use_cache,
                        },
                    )
            except httpx.HTTPError as exc:
                st.error(f"Query request failed: {exc}")
            if resp is not None and resp.status_code == 200:
                data = resp.json()
                st.markdown(data["answer"])
                m = data["metadata"]
                st.caption(
                    f"Model: `{m['model_answer']}` | Prompt: `{m['prompt_version']}` | "
                    f"Cache Hit: `{m['cache_hit']}` | Grounding: `{data['grounding_score']:.2f}` | "
                    f"Latency: `{m['latency_ms']}ms`"
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": data["answer"],
                        "meta": m,
                        "citations": data["citations"],
                        "grounding": data["grounding_score"],
                    }
                )
                col1, col2 = st.columns(2)
                if col1.button("👍 Helpful", key=f"up_{m['request_id']}"):
                    httpx.post(
                        f"{API_BASE}/v1/feedback",
                        headers=auth_headers,
                        timeout=30.0,
                        json={
                            "request_id": m["request_id"],
                            "question": question,
                            "answer": data["answer"],
                            "rating": "up",
                            "prompt_version": m["prompt_version"],
                            "model_id": m["model_answer"],
                        },
                    )
                    st.toast("Saved positive feedback to DynamoDB")
                if col2.button("👎 Needs Improvement", key=f"down_{m['request_id']}"):
                    httpx.post(
                        f"{API_BASE}/v1/feedback",
                        headers=auth_headers,
                        timeout=30.0,
                        json={
                            "request_id": m["request_id"],
                            "question": question,
                            "answer": data["answer"],
                            "rating": "down",
                            "prompt_version": m["prompt_version"],
                            "model_id": m["model_answer"],
                        },
                    )
                    st.toast("Saved negative feedback for Golden Dataset export")
            elif resp is not None:
                st.error(f"Error {resp.status_code}: {resp.text}")
