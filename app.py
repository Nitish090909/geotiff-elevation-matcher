"""Survey and road tools: start page, menu and page switching. Run: python -m streamlit run app.py"""
import importlib
import os
import sys

import streamlit as st

st.set_page_config(page_title="Survey and road tools", page_icon="🛣️", layout="wide", initial_sidebar_state="auto")


def fresh(*names):
    """Import our own modules, and reload them when a deploy changed the files (the server keeps old ones in memory)."""
    here = os.path.dirname(os.path.abspath(__file__))
    stamp = {n: os.path.getmtime(os.path.join(here, n + ".py")) for n in names}
    old = any(n in sys.modules and getattr(sys.modules[n], "_stamp", None) != stamp[n] for n in names)
    loaded = [importlib.import_module(n) for n in names]
    if old:
        loaded = [importlib.reload(sys.modules[n]) for n in names]
        st.cache_data.clear()
        st.cache_resource.clear()
    for n, m in zip(names, loaded):
        m._stamp = stamp[n]
    return loaded


view_kml, geo, ui, tools = fresh("view_kml", "geo", "ui", "tools")

count = len(tools.TOOLS)
try:
    current = int(st.query_params.get("tool", 0))
except ValueError:
    current = 0
current = current if 0 <= current <= count else 0


def open_tool(n):
    if n:
        st.query_params["tool"] = str(n)
    else:
        st.query_params.clear()
    st.rerun()


ui.style(range(1, count + 1))
with st.sidebar:
    st.html('<div class="brand">Survey and road tools</div>')
    if st.button("Home and my files", key="nav_0", width="stretch", type="primary" if current == 0 else "secondary"):
        open_tool(0)
    n = 0
    for group, items in tools.GROUPS:
        st.html(f'<div class="group">{group}</div>')
        for name, _, _ in items:
            n += 1
            if st.button(name, key=f"nav_{n}", width="stretch", type="primary" if current == n else "secondary"):
                open_tool(n)

with st.sidebar:
    ui.open_at_top(current)
if current == 0:
    tools.home(open_tool)
else:
    name, text, page = tools.TOOLS[current - 1]
    ui.title(current, name, text)
    page()
