"""Batch page: upload a measurement file and estimate the sex of every case in it with the final QCNN."""

import math
from hashlib import sha256

import pandas as pd
import streamlit as st

from craniolab import results
from craniolab.batch import NOTES, SIDES, estimate_file
from craniolab.measurements import LABELS, read_upload
from craniolab.style import TEAL, missing

LETTERS = "ABCD"
FEMALE, MALE = "#F6C89F", "#7FE0CC"
NAMED_SKIPS = 3  # skipped cases named in the result card; all of them are listed under File checks
STYLED_ROWS = 20000  # above this the table is shown without colours, which pandas draws cell by cell
# Kept with the page that uses them, so the page never shows without its styles.
CSS = """<style>
.cranio-h { font-size: 1.15rem; font-weight: 700; color: #17433F; } .cranio-h small { display: block; margin-top: .15rem; font-size: .88rem; font-weight: 400; color: #4B6B66; }
.st-key-cranio_inner_upload, .st-key-cranio_inner_cases { padding: 1.25rem 1.35rem; border-radius: 18px; }
.st-key-cranio_inner_upload [data-testid="stFileUploaderDropzone"] { min-height: 7.5rem; justify-content: center; align-items: center; border-width: 2px; transition: background .2s, border-color .2s; }
.st-key-cranio_inner_upload [data-testid="stFileUploaderDropzone"]:hover { background: #E0F3ED; border-color: #0F766E; }
.st-key-cranio_inner_upload [data-testid="stMarkdownContainer"], .st-key-cranio_inner_cases [data-testid="stMarkdownContainer"], .st-key-cranio_batch_result [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.cranio-needs { display: grid; grid-template-columns: 1fr 1fr; gap: .6rem; }
.cranio-needs div { display: grid; grid-template-columns: 30px 1fr; gap: .7rem; align-items: center; background: #F7FAF9; border: 1px solid #E3EFEB; border-radius: 12px; padding: .65rem .8rem; }
.cranio-needs b { width: 30px; height: 30px; border-radius: 9px; background: #0F766E; color: #FFFFFF; display: grid; place-items: center; font-size: .9rem; }
.cranio-needs span { font-size: .92rem; font-weight: 600; line-height: 1.3; } .cranio-needs small { display: block; font-size: .8rem; font-weight: 400; color: #4B6B66; }
.cranio-tip { font-size: .85rem; color: #4B6B66; line-height: 1.5; }
.st-key-cranio_batch_result { background: linear-gradient(135deg, #0F766E, #0B4F4A); border-radius: 18px; padding: 1.7rem 1.9rem; }
.cranio-result { color: #FFFFFF; }
.cranio-result .top { display: flex; align-items: center; justify-content: center; gap: 2.4rem; }
.cranio-result svg { width: 210px; flex: none; } .cranio-result svg text { fill: #FFFFFF; text-anchor: middle; font-family: "Plus Jakarta Sans", sans-serif; }
.cranio-result .sexes { display: grid; gap: 1.2rem; }
.cranio-result .sexes div { border-left: 5px solid; border-radius: 3px; padding-left: .9rem; }
.cranio-result .sexes b { display: block; font-size: 2.1rem; font-weight: 800; line-height: 1.1; letter-spacing: -.02em; } .cranio-result .sexes span { font-size: .95rem; }
.cranio-result .facts { display: grid; gap: .6rem; margin-top: 1.6rem; }
.cranio-result .facts div { display: grid; grid-template-columns: minmax(2.6rem, max-content) 1fr; gap: .9rem; align-items: center; background: #FFFFFF1F; border-radius: 12px; padding: .75rem 1rem; font-size: .92rem; }
.cranio-result .facts b { font-size: 1.4rem; }
.cranio-steps { display: grid; gap: .7rem; margin-top: 1.4rem; } .cranio-start { font-size: 1.7rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.2; }
.cranio-steps div { display: grid; grid-template-columns: 34px 1fr; gap: .9rem; align-items: center; background: #FFFFFF1F; border-radius: 12px; padding: .8rem 1rem; }
.cranio-steps b { width: 34px; height: 34px; border-radius: 50%; background: #FFFFFF; color: #0F766E; display: grid; place-items: center; }
@media (max-width: 1000px) { .cranio-needs { grid-template-columns: 1fr; } .cranio-result .top { gap: 1.4rem; } .cranio-result svg { width: 150px; } }
@media (max-width: 420px) { .cranio-result .top { flex-direction: column; } .cranio-result svg { width: 190px; } .cranio-result .sexes { grid-template-columns: 1fr 1fr; gap: 1.6rem; } }
@media (max-width: 480px) { .st-key-batch_view [role="radiogroup"] { flex-wrap: wrap; overflow: visible; row-gap: .4rem; } }
</style>"""


def render():
    model = results.final_model()
    if model is None:
        missing(27)
        return
    st.markdown(CSS, unsafe_allow_html=True)
    left, right = st.columns(2, gap="small")
    with left, st.container(border=True, key="cranio_inner_upload", height="stretch"):
        st.markdown('<div class="cranio-h">Upload a measurement file<small>One row for each case, in millimetres</small></div>',
                    unsafe_allow_html=True)
        file = st.file_uploader("Measurement file", type=["xls", "xlsx", "csv"], label_visibility="collapsed")
        needs = "".join(f"<div><b>{LETTERS[i]}</b><span>{label}<small>{'(right + left) ÷ 2 · ' if name in SIDES else ''}{name.split()[0]}</small></span></div>"
                        for i, (name, label) in enumerate(model.inputs.items()))
        st.markdown(f'<div class="cranio-needs">{needs}</div>', unsafe_allow_html=True)
        st.markdown('<div class="cranio-tip">For orbital width and height, fill in the average <b>or</b> the right and left values; '
                    'the app averages and checks them. If only one side was measured, that side is used and the case is marked. '
                    'Other columns are ignored.</div>', unsafe_allow_html=True)
        template = pd.DataFrame(columns=[label.replace("Overall", "Average") for label in LABELS.values()])
        st.download_button("Download CSV template", template.to_csv(index=False), icon=":material/download:",
                           file_name="cranioLab_measurements.csv", mime="text/csv")
        if file is not None:
            load(file, model)

    batch = st.session_state.get("batch")
    ready = batch is not None and st.session_state.get("cleaned_data") is not None
    with right:
        if ready and batch.missing_columns:
            st.error("The file has no column for: " + ", ".join(batch.missing_columns) + ". Name it as in the CSV template. For orbital width or height, right and left columns also work.")
        else:
            with st.container(key="cranio_batch_result", height="stretch", vertical_alignment="center"):
                if ready:
                    show_result(batch)
                else:
                    st.markdown('<div class="cranio-result"><div class="cranio-start">Estimate many cases at once</div><div class="cranio-steps">'
                                '<div><b>1</b><span>Fill in the CSV template, or use your own file</span></div>'
                                '<div><b>2</b><span>Upload it to estimate every case</span></div>'
                                '<div><b>3</b><span>Check the results and download them</span></div></div></div>', unsafe_allow_html=True)
    if ready:
        if not batch.missing_columns and len(batch.table):
            show_cases(batch, st.session_state.dataset_key)
        with st.expander("File checks"):
            show_checks(st.session_state.cleaned_data, batch)


def load(file, model):
    contents = file.getvalue()
    key = (file.name, sha256(contents).hexdigest())
    if key == st.session_state.get("dataset_key"):
        return
    try:
        table = read_upload(file.name, contents)
    except Exception as error:  # Excel readers raise their own error types for damaged files
        for old in ("batch", "cleaned_data", "dataset_key"):  # never leave another file's results beside this one
            st.session_state.pop(old, None)
        st.error(f"Could not read the file: {error}")
        return
    with st.spinner(f"Estimating {len(table):,} cases…"):
        st.session_state.batch = estimate_file(table, model, (results.settings("app_summaries") or {}).get("side_difference_mm"))
    st.session_state.cleaned_data, st.session_state.dataset_key = table, key


def show_result(batch):
    """The summary card: a ring of female and male estimates, then the cases that need care."""
    table = batch.table
    total = len(table)
    female = int((table["Estimated sex"] == "Female").sum()) if total else 0
    male = total - female
    flagged = int((table["Outside training range"] != "").sum()) if total else 0
    length = 2 * math.pi * 80
    arcs, start = "", 0
    for count, colour in ((female, FEMALE), (male, MALE)):
        if count:
            arc, gap = length * count / total, 4 if female and male else 0
            arcs += (f'<circle cx="100" cy="100" r="80" fill="none" stroke="{colour}" stroke-width="22" '
                     f'stroke-dasharray="{max(arc - gap, 1):.1f} {length:.1f}" stroke-dashoffset="{-start:.1f}" transform="rotate(-90 100 100)"/>')
            start += arc
    ring = (f'<svg viewBox="0 0 200 200" role="img" aria-label="{total:,} cases: {female:,} female, {male:,} male">'
            f'<circle cx="100" cy="100" r="80" fill="none" stroke="#FFFFFF1F" stroke-width="22"/>{arcs}'
            f'<text x="100" y="108" font-size="{44 if total < 1000 else 36}" font-weight="800">{total:,}</text>'
            '<text x="100" y="130" font-size="14">cases</text></svg>')
    share = lambda count: f" · {count / total:.0%}" if total else ""
    sexes = "".join(f'<div style="border-color:{colour}"><b>{count:,}</b><span>{name}{share(count)}</span></div>'
                    for name, count, colour in (("Female", female, FEMALE), ("Male", male, MALE)))
    facts = [(flagged, "outside the range seen in training" + (", less reliable" if flagged else ""))]
    one_side = int((table["One side only"] != "").sum()) if total else 0
    if one_side:
        facts.append((one_side, "with only one side of the orbit, slightly less reliable"))
    apart = int((table["Right and left very different"] != "").sum()) if total else 0
    if apart:
        facts.append((apart, "with very different right and left values: check for typing mistakes"))
    unequal = int((table[NOTES[2]] != "").sum()) if total else 0
    if unequal:
        facts.append((unequal, "where the average does not match right and left: the average given was used"))
    if batch.skipped:
        named = [f"case {case} ({reason})" for case, reason in
                 batch.problems[["Case", "Skipped because"]].head(NAMED_SKIPS).itertuples(index=False)]
        more = batch.skipped - len(named)
        facts.append((batch.skipped, "skipped: " + ", ".join(named) + (f" and {more:,} more, listed in File checks" if more else "")))
    rows = "".join(f"<div><b>{value:,}</b><span>{text}</span></div>" for value, text in facts)
    st.markdown(f'<div class="cranio-result"><div class="top">{ring}<div class="sexes">{sexes}</div></div>'
                f'<div class="facts">{rows}</div></div>', unsafe_allow_html=True)


def show_cases(batch, key):
    table = batch.table
    measurements = [c for c in table.columns if c not in ("Case", "Model output", "Estimated sex", "Outside training range", *NOTES)]
    with st.container(border=True, key="cranio_inner_cases"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown('<div class="cranio-h">All cases</div>', unsafe_allow_html=True, width="content")
            view = st.segmented_control("Show", ["All", "Female", "Male", "Outside training range"],
                                        default="All", key="batch_view", label_visibility="collapsed") or "All"
            st.download_button("Download estimates (CSV)", batch.download().to_csv(index=False), type="primary", icon=":material/download:",
                               file_name=f"cranioLab_estimates_{key[0].rsplit('.', 1)[0]}.csv", mime="text/csv")
        shown = table
        if view in ("Female", "Male"):
            shown = table[table["Estimated sex"] == view]
        elif view != "All":
            shown = table[table["Outside training range"] != ""]
        if shown.empty:
            st.markdown('<div class="cranio-tip">No cases in this group.</div>', unsafe_allow_html=True)
            return
        # The estimate comes first and the letters are spelled out; the downloaded file keeps its own layout.
        names = dict(zip(LETTERS, measurements))
        shown = shown[["Case", "Estimated sex", "Model output", *measurements, "Outside training range",
                       *[c for c in NOTES if (table[c] != "").any()]]].assign(
            **{"Outside training range": shown["Outside training range"].map(
                lambda letters: ", ".join(names[x] for x in letters.split(", ")) if letters else "")})
        styled = shown
        if len(shown) <= STYLED_ROWS:
            styled = shown.style.map(lambda sex: "background-color: #FCEBDA; color: #8A3F06" if sex == "Female"
                                     else "background-color: #DDF3ED; color: #0B5F58", subset=["Estimated sex"]
                             ).map(lambda text: "color: #B45309" if text else "", subset=["Outside training range"])
        st.dataframe(styled, hide_index=True, width="stretch", row_height=40, height=min(477, 37 + 40 * len(shown)), column_config={
            "Case": st.column_config.NumberColumn("Case", width=60),
            "Estimated sex": st.column_config.TextColumn("Estimated sex", width=110),
            "Model output": st.column_config.ProgressColumn("Model output", help="0 = female, 1 = male; 0.5 is the cut-off",
                                                            format="%.2f", min_value=0, max_value=1, width=150, color=TEAL),
            **{m: st.column_config.NumberColumn(f"{m} (mm)", format="%.2f") for m in measurements}})


def show_checks(data, batch):
    if batch.skipped and not batch.problems.empty:
        st.markdown("**Skipped cases**")
        st.dataframe(batch.problems[["Case", "Skipped because"]], hide_index=True, width="stretch")
    st.markdown("**Missing values per column**")
    st.dataframe(data.isna().sum().rename("Missing").rename_axis("Column").reset_index(), hide_index=True, width="stretch")
    st.metric("Duplicate rows", int(data.duplicated().sum()))
