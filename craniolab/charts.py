"""Charts drawn with Altair on the Streamlit side of the app."""

import altair as alt

from craniolab.style import TEAL


def count_bars(counts, title):
    """Simple vertical bars for category counts (dataset page)."""
    frame = counts.rename_axis(title).reset_index(name="Count")
    frame["Percentage"] = (frame["Count"] / frame["Count"].sum() * 100).round(1)
    return alt.Chart(frame).mark_bar(color=TEAL, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X(f"{title}:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Count:Q", title="Records"),
        tooltip=[title, "Count", "Percentage"],
    ).properties(height=225)
