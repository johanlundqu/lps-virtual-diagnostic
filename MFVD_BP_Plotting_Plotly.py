import h5py
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
import kaleido

# Show interactive plot in your browser
pio.renderers.default = "browser"  # Ensures it opens in a new browser tab

norm = True
file_path = 'data/MFVD_BParams.hdf'
keys = ['1126', 'Fermi', 'SwissFEL_XBand', 'SwissFEL_CBand']

Ypredd = {}
Ytestd = {}

with h5py.File(file_path, 'r') as f:
    for fac in keys:
        Ypred = f[fac]['Ypred'][:]
        Ytest = f[fac]['Ytest'][:]
        norms = f[fac]['norm'][:]

        if norm:
            Ypred = Ypred / norms
            Ytest = Ytest / norms

        Ypredd[fac] = Ypred
        Ytestd[fac] = Ytest

        # Keep unnormalized for histograms
        YpreddH = {i: f[i]['Ypred'][:] for i in keys}
        YtestdH = {i: f[i]['Ytest'][:] for i in keys}

plotstuff = {
    '1126': ['MAX IV', '#1f77b4', '+'],
    'Fermi': ['FERMI', '#ff7f0e', '*'],
    'SwissFEL_XBand': ['SwissFEL - Athos', '#2ca02c', '.'],
    'SwissFEL_CBand': ['SwissFEL - Aramis', '#d62728', '^']
}
#%%
fig = make_subplots(rows=2, cols=2, subplot_titles=(
    "Slice Energy Spread", "Full Energy Spread",
    "Bunch Length", "Chirp"))

param_names = ['Slice Energy Spread', 'Full Energy Spread', 'Bunch Length', 'Chirp']

for fac in keys:
    for i in range(4):
        row, col = divmod(i, 2)
        row += 1
        col += 1
        fig.add_trace(
            go.Scatter(
                x=Ytestd[fac][:, i],
                y=Ypredd[fac][:, i],
                mode='markers',
                marker=dict(symbol='circle', size=5, color=plotstuff[fac][1]),
                name=plotstuff[fac][0],
                showlegend=(i == 0)
            ),
            row=row,
            col=col
        )
        if fac == '1126':
            line = np.linspace(min(Ytestd[fac][:, i]), max(Ytestd[fac][:, i]), 100)
            fig.add_trace(go.Scatter(x=line, y=line, mode='lines', line=dict(color='black', dash='dash'), showlegend=False), row=row, col=col)

fig.update_layout(
    height=800, width=900,
    title_text="Prediction vs. Truth (Normalized)" if norm else "Prediction vs. Truth",
    font=dict(family="Arial", size=14)
)
fig.update_xaxes(title_text="Truth")
fig.update_yaxes(title_text="Prediction")
fig.show()

# Save to PNG
pio.write_image(fig, "figs/MFVD_CorrPlots_Plotly.png", format='png', width=900, height=800, scale=2)
#%%
fig = make_subplots(rows=2, cols=2, subplot_titles=(
    "Slice Energy Spread Error", "Full Energy Spread Error",
    "Bunch Length Error", "Chirp Error"))

for fac in keys:
    diffs = [
        Ytestd[fac][:, 0] - Ypredd[fac][:, 0],
        Ytestd[fac][:, 1] - Ypredd[fac][:, 1],
        Ytestd[fac][:, 2] - Ypredd[fac][:, 2],
        Ytestd[fac][:, 3] - Ypredd[fac][:, 3],
    ]
    diffsH = [
        YtestdH[fac][:, 0] - YpreddH[fac][:, 0],
        YtestdH[fac][:, 1] - YpreddH[fac][:, 1],
        YtestdH[fac][:, 2] - YpreddH[fac][:, 2],
        YtestdH[fac][:, 3] - YpreddH[fac][:, 3],
    ]
    rmse = [np.sqrt(np.mean(x**2)) for x in diffsH]

    for i in range(4):
        row, col = divmod(i, 2)
        row += 1
        col += 1

        label = plotstuff[fac][0]
        fig.add_trace(
            go.Histogram(
                x=diffs[i],
                name=f"{label}",
                marker_color=plotstuff[fac][1],
                opacity=0.5,
                showlegend=(i == 0)
            ),
            row=row,
            col=col
        )

        annotation_text = f"σ = {rmse[i]:.5f}" if i != 2 else f"σ = {rmse[i]*1000:.2f} fs"
        fig.add_annotation(
            xref='x domain', yref='y domain',
            x=0.05, y=0.95,
            text=annotation_text,
            showarrow=False,
            font=dict(color=plotstuff[fac][1], size=12),
            row=row, col=col
        )

fig.update_layout(
    height=800, width=900,
    title_text="Prediction Error Histograms",
    barmode='overlay',
    font=dict(family="Arial", size=14)
)
fig.update_xaxes(title_text="Error")
fig.update_yaxes(title_text="Count")
fig.show()

# Save to PNG
pio.write_image(fig, "figs/MFVD_BPHist_Plotly.png", format='png', width=900, height=800, scale=2)
