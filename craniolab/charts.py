"""Charts and small HTML graphics used on more than one page."""

from html import escape

import altair as alt

from craniolab.style import INK, MID, PALE, TEAL


def dot_range(data, label="Label", value="Value", low="Low", high="High", note="Note",
              highlight=None, domain=(0.6, 0.9), value_format=".1%"):
    """One row per item: a pale bar for the 95% range (when given), a dot for the value,
    the value on the right, and an optional note column (for example the parameter count)."""
    data = data.copy()
    has_range = low in data and high in data and data[low].notna().all()
    has_note = note in data
    order = data[label].tolist()

    # The value and the note are drawn to the right of the plotted range, inside the same chart,
    # so the chart can stretch to the page width. Axis ticks are only shown inside the range.
    start, end = domain
    width = end - start
    value_at, note_at = end + 0.04 * width, end + (0.22 if has_note else 0.04) * width
    scale = alt.Scale(domain=[start, note_at + (0.5 if has_note else 0.1) * width], nice=False)
    ticks = [round(start + i * 0.05, 2) for i in range(int(round(width / 0.05)) + 1)]
    axis_x = alt.Axis(format=".0%", values=ticks, grid=True, gridColor="#EEF4F2", domain=False, ticks=False)
    axis_y = alt.Axis(labelFontSize=13, labelLimit=220, ticks=False, domain=False, labelPadding=10, minExtent=150)
    base = alt.Chart(data).encode(y=alt.Y(f"{label}:N", title=None, sort=order, axis=axis_y))

    tooltip = [alt.Tooltip(f"{label}:N", title=" "), alt.Tooltip(f"{value}:Q", format=value_format, title="Value")]
    if has_range:
        tooltip += [alt.Tooltip(f"{low}:Q", format=value_format, title="95% range from"),
                    alt.Tooltip(f"{high}:Q", format=value_format, title="95% range to")]
    colour = (alt.condition(f"datum['{label}'] == '{highlight}'", alt.value(TEAL), alt.value(MID))
              if highlight else alt.value(TEAL))

    layers = []
    if has_range:
        layers.append(base.mark_rule(strokeWidth=10, strokeCap="round", color=PALE).encode(
            x=alt.X(f"{low}:Q", scale=scale, axis=axis_x, title=None), x2=f"{high}:Q", tooltip=tooltip))
    layers.append(base.mark_point(filled=True, size=190, opacity=1).encode(
        x=alt.X(f"{value}:Q", scale=scale, axis=axis_x, title=None), color=colour, tooltip=tooltip))
    layers.append(base.mark_text(align="left", fontSize=13, fontWeight=600, color=INK).encode(
        x=alt.datum(value_at), text=alt.Text(f"{value}:Q", format=value_format)))
    if has_note:
        layers.append(base.mark_text(align="left", fontSize=12, color="#4B6B66").encode(
            x=alt.datum(note_at), text=f"{note}:N"))
    return (alt.layer(*layers).properties(height=44 * len(data))
            .configure_view(strokeWidth=0).configure_axis(labelColor=INK))


def lean_bar(probability_male):
    """Where the model output sits between female (0) and male (1); 0.5 is the cut-off."""
    return (f'<div class="cranio-lean"><em></em><i style="left:{100 * probability_male:.1f}%"></i></div>'
            '<div class="cranio-ends"><span>Female</span><span>0.5 cut-off</span><span>Male</span></div>')


def influence_bars(influence, labels):
    """How far each measurement moved the output, towards female (left) or male (right)."""
    largest = max([abs(v) for v in influence.values()] + [1e-9])
    rows = []
    for name, change in influence.items():
        width = 48 * abs(change) / largest
        side = f"left:50%;width:{width:.1f}%;background:{PALE}" if change >= 0 else \
               f"left:{50 - width:.1f}%;width:{width:.1f}%;background:#F0997B"
        rows.append(f'<div class="cranio-influence"><span>{escape(labels[name])}</span>'
                    f'<div class="track"><i style="{side}"></i></div><b>{change:+.2f}</b></div>')
    ends = '<div class="cranio-ends"><span>towards female</span><span>towards male</span></div>'
    return "".join(rows) + f'<div class="cranio-influence"><span></span>{ends}<b></b></div>'


def count_bars(counts, title):
    """Simple vertical bars for category counts (dataset page)."""
    frame = counts.rename_axis(title).reset_index(name="Count")
    frame["Percentage"] = (frame["Count"] / frame["Count"].sum() * 100).round(1)
    return alt.Chart(frame).mark_bar(color=TEAL, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X(f"{title}:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Count:Q", title="Records"),
        tooltip=[title, "Count", "Percentage"],
    ).properties(height=225)


SKULL = """
<svg class="cranio-skull" viewBox="0 0 260 170" role="img" aria-label="Front of a skull showing where the four measurements are taken">
<path d="M130 8 C70 8 38 45 40 92 C42 125 60 150 90 160 L170 160 C200 150 218 125 220 92 C222 45 190 8 130 8Z" fill="none" stroke="#9DB8B1" stroke-width="1.4"/>
<ellipse cx="88" cy="80" rx="30" ry="25" fill="#F0F6F4" stroke="#9DB8B1"/>
<ellipse cx="172" cy="80" rx="30" ry="25" fill="#F0F6F4" stroke="#9DB8B1"/>
<path d="M130 100 L118 135 Q130 142 142 135 Z" fill="#F0F6F4" stroke="#9DB8B1"/>
<line x1="58" y1="80" x2="118" y2="80" stroke="#0F766E" stroke-width="2"/><text x="80" y="74" font-size="12" fill="#0F766E">A</text>
<line x1="88" y1="55" x2="88" y2="105" stroke="#0F766E" stroke-width="2"/><text x="92" y="66" font-size="12" fill="#0F766E">B</text>
<line x1="117" y1="132" x2="143" y2="132" stroke="#0F766E" stroke-width="2"/><text x="147" y="136" font-size="12" fill="#0F766E">C</text>
<line x1="130" y1="78" x2="130" y2="140" stroke="#0F766E" stroke-width="2" stroke-dasharray="3 2"/><text x="134" y="96" font-size="12" fill="#0F766E">D</text>
</svg>"""
