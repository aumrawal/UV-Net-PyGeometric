"""Draw a per-face prediction on the tessellated B-rep with plotly."""
import numpy as np
import plotly.graph_objects as go
from occwl.uvgrid import ugrid

from infer import CLASS_NAMES

STOCK = len(CLASS_NAMES) - 1
# 24 distinct colours for the feature classes; stock faces stay a quiet grey so features stand out
_PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6",
    "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#469990", "#dcbeff", "#a9a9a9", "#ff7f50", "#2f4f4f",
]
CLASS_COLOURS = _PALETTE + ["#d9d9d9"]

MODES = ("Predicted feature", "Model confidence", "Labels in the file")


def _face_meshes(pred):
    """(vertices, triangles) per face, in the order of pred.faces."""
    pred.solid.triangulate_all_faces()
    meshes = []
    for face in pred.faces:
        v, t = face.get_triangles()
        meshes.append((np.asarray(v, dtype=np.float64), np.asarray(t, dtype=np.int64)))
    return meshes


def _edge_lines(solid, samples=24):
    xs, ys, zs = [], [], []
    for edge in solid.edges():
        try:
            pts = ugrid(edge, method="point", num_u=samples)
        except Exception:  # noqa: BLE001 - degenerate edges have nothing to draw
            continue
        if pts is None:
            continue
        xs += list(pts[:, 0]) + [None]
        ys += list(pts[:, 1]) + [None]
        zs += list(pts[:, 2]) + [None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#222222", width=2),
                        hoverinfo="skip", showlegend=False)


def _merge(meshes, face_ids, hover):
    xs, ys, zs, i, j, k, text = [], [], [], [], [], [], []
    offset = 0
    for f in face_ids:
        v, t = meshes[f]
        if len(t) == 0:
            continue
        xs.append(v[:, 0]); ys.append(v[:, 1]); zs.append(v[:, 2])
        i.append(t[:, 0] + offset); j.append(t[:, 1] + offset); k.append(t[:, 2] + offset)
        text += [hover[f]] * len(v)
        offset += len(v)
    if offset == 0:
        return None
    cat = np.concatenate
    return dict(x=cat(xs), y=cat(ys), z=cat(zs), i=cat(i), j=cat(j), k=cat(k), hovertext=text)


def figure(pred, mode=MODES[0]):
    meshes = _face_meshes(pred)
    hover = []
    for f in range(len(pred.faces)):
        line = f"Face {f}<br>{CLASS_NAMES[pred.pred[f]]}, {pred.confidence[f]:.0%}"
        if pred.labels[f] >= 0:
            line += f"<br>Label in file: {CLASS_NAMES[pred.labels[f]]}"
        hover.append(line)

    traces = []
    lighting = dict(ambient=0.55, diffuse=0.7, specular=0.1, roughness=0.9)
    if mode == "Model confidence":
        m = _merge(meshes, range(len(pred.faces)), hover)
        conf = np.concatenate([[pred.confidence[f]] * len(meshes[f][0]) for f in range(len(pred.faces))
                               if len(meshes[f][1])])
        traces.append(go.Mesh3d(**m, intensity=conf, cmin=0.0, cmax=1.0, colorscale="RdYlGn",
                                colorbar=dict(title="Confidence", tickformat=".0%"),
                                hoverinfo="text", flatshading=True, lighting=lighting))
    else:
        cls = pred.labels if mode == "Labels in the file" else pred.pred
        if mode == "Labels in the file" and not pred.has_labels:
            raise ValueError("This file has no MFCAD++ face labels to show.")
        for c in sorted(set(cls.tolist()), key=lambda c: (c == STOCK, c)):
            ids = [f for f in range(len(pred.faces)) if cls[f] == c]
            m = _merge(meshes, ids, hover)
            if m is None:
                continue
            traces.append(go.Mesh3d(**m, color=CLASS_COLOURS[c], name=f"{CLASS_NAMES[c]} ({len(ids)})",
                                    showlegend=True, hoverinfo="text", flatshading=True, lighting=lighting))
    traces.append(_edge_lines(pred.solid))

    fig = go.Figure(traces)
    axis = dict(visible=False)
    fig.update_layout(
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="data"),
        margin=dict(l=0, r=0, t=0, b=0), height=620,
        legend=dict(title="Faces by feature", itemsizing="constant", yanchor="top", y=0.98),
        uirevision="keep-camera",
    )
    return fig
