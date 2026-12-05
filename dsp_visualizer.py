import io
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy
import scipy.signal as signal
from scipy.io import savemat, loadmat
from nicegui import events, ui

N = 512  # Signal length (number of samples / DFT bins)

# Central Reactive State
state = {
    'x': np.zeros(N),
    'zeros': np.array([], dtype=complex),
    'poles': np.array([], dtype=complex),
    'z_mode': 'pole',       # 'pole' or 'zero' on Z-plane click
    'conjugate': True,      # Enforce complex-conjugate pairs for real x[n]
    'edit_val': 1.0,        # Target amplitude/magnitude when clicking Time/Freq plots
}

signal_dir = './signals/saved_signal.mat'  # Default signal directory for load/save

# ---------------------------------------------------------------------------
# Bidirectional Math Engine
# ---------------------------------------------------------------------------


def sync_from_time():
    """Time x[n] -> Frequency X[k] and Z-Domain (FIR zeros)."""
    x = state['x']
    # Trim trailing near-zero samples so np.roots doesn't create spurious zeros at infinity
    nz = np.flatnonzero(np.abs(x) > 1e-9)
    if len(nz) > 1:
        trimmed = x[:nz[-1] + 1]
        state['zeros'] = np.roots(trimmed)
    else:
        state['zeros'] = np.array([], dtype=complex)
    # FIR signal has poles only at the origin z = 0
    state['poles'] = np.zeros(max(0, len(state['zeros'])), dtype=complex)
    refresh_plots()


def sync_from_z():
    """Z-Domain (poles & zeros) -> Time x[n] (impulse response) and Frequency X[k]."""
    zeros = state['zeros']
    poles = state['poles']
    if len(zeros) == 0 and len(poles) == 0:
        x = np.zeros(N)
        x[0] = 1.0
    else:
        b, a = signal.zpk2tf(zeros, poles, 1.0)
        # Ensure polynomials are real (handles floating-point imaginary residuals)
        b, a = np.real_if_close(b), np.real_if_close(a)
        _, y = signal.dimpulse((b, a, 1), n=N)
        x = np.real(y[0].flatten())
        # Normalize peak amplitude to 1.0 for clean visualization if unstable/large
        max_val = np.max(np.abs(x))
        if max_val > 1e-9:
            x = x / max_val
    state['x'] = x
    refresh_plots()


def sync_from_freq(X_shifted):
    """Frequency X[k] -> Time x[n] (IFFT) and Z-Domain."""
    X = np.fft.ifftshift(X_shifted)
    state['x'] = np.real(np.fft.ifft(X))
    sync_from_time()


# ---------------------------------------------------------------------------
# Plot Builders
# ---------------------------------------------------------------------------


def build_time_fig():
    n = np.arange(N)
    x = state['x']
    fig = go.Figure()
    # Stems using vertical lines + markers
    for idx, val in zip(n, x):
        fig.add_trace(go.Scatter(
            x=[idx, idx], y=[0, val],
            mode='lines', line=dict(color='#3b82f6', width=2),
            showlegend=False, hoverinfo='skip'
        ))
    fig.add_trace(go.Scatter(
        x=n, y=x,
        mode='markers', marker=dict(color='#1d4ed8', size=8),
        name='x[n]',
        hovertemplate='n=%{x}<br>x[n]=%{y:.3f}<extra></extra>'
    ))
    fig.update_layout(
        margin=dict(l=40, r=15, t=20, b=35),
        height=380,
        xaxis_title='Sample (n)',
        yaxis_title='Amplitude',
        yaxis=dict(range=[-1.2, 1.2]),
        clickmode='event',
        template='plotly_white'
    )
    return fig


def build_z_fig():
    theta = np.linspace(0, 2 * np.pi, 200)
    fig = go.Figure()

    # Unit Circle
    fig.add_trace(go.Scatter(
        x=np.cos(theta), y=np.sin(theta),
        mode='lines', line=dict(color='gray', dash='dash', width=1.5),
        name='Unit Circle', hoverinfo='skip'
    ))

    # Zeros (o)
    if len(state['zeros']) > 0:
        fig.add_trace(go.Scatter(
            x=np.real(state['zeros']), y=np.imag(state['zeros']),
            mode='markers',
            marker=dict(symbol='circle-open', size=11, color='#10b981', line=dict(width=2.5)),
            name='Zeros',
            hovertemplate='Zero: %{x:.2f} + %{y:.2f}j<extra></extra>'
        ))

    # Poles (x)
    if len(state['poles']) > 0:
        fig.add_trace(go.Scatter(
            x=np.real(state['poles']), y=np.imag(state['poles']),
            mode='markers',
            marker=dict(symbol='x', size=11, color='#ef4444', line=dict(width=2)),
            name='Poles',
            hovertemplate='Pole: %{x:.2f} + %{y:.2f}j<extra></extra>'
        ))

    # Invisible grid of points so clicking empty space on the Z-plane registers coordinates
    grid = np.linspace(-1.5, 1.5, 31)
    gx, gy = np.meshgrid(grid, grid)
    fig.add_trace(go.Scatter(
        x=gx.flatten(), y=gy.flatten(),
        mode='markers', marker=dict(size=12, opacity=0),
        showlegend=False,
        hovertemplate='Click to place at %{x:.2f} + %{y:.2f}j<extra></extra>'
    ))

    fig.update_layout(
        margin=dict(l=40, r=15, t=20, b=35),
        height=380,
        xaxis=dict(title='Real', range=[-1.6, 1.6], zeroline=True, zerolinecolor='#cbd5e1'),
        yaxis=dict(title='Imag', range=[-1.6, 1.6], scaleanchor='x', scaleratio=1, zeroline=True, zerolinecolor='#cbd5e1'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        clickmode='event',
        template='plotly_white'
    )
    return fig


def build_freq_fig():
    X_shifted = np.fft.fftshift(np.fft.fft(state['x']))
    freqs = np.linspace(-np.pi, np.pi, N, endpoint=False)
    mag = np.abs(X_shifted)
    phase = np.angle(X_shifted)
    # Mask phase noise where magnitude is near zero
    phase[mag < 1e-5] = 0.0

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12)
    fig.add_trace(go.Bar(
        x=freqs, y=mag,
        marker_color='#8b5cf6', name='|X[k]|',
        hovertemplate='ω=%{x:.2f} rad<br>|X|=%{y:.2f}<extra></extra>'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=freqs, y=phase,
        mode='markers+lines', line=dict(color='#f59e0b', width=1.5),
        marker=dict(size=6), name='∠X[k]',
        hovertemplate='ω=%{x:.2f} rad<br>Phase=%{y:.2f} rad<extra></extra>'
    ), row=2, col=1)

    fig.update_layout(
        margin=dict(l=40, r=15, t=20, b=35),
        height=380,
        showlegend=False,
        clickmode='event',
        template='plotly_white'
    )
    fig.update_yaxes(title_text='|X[k]|', row=1, col=1)
    fig.update_yaxes(title_text='Phase (rad)', range=[-3.5, 3.5], row=2, col=1)
    fig.update_xaxes(title_text='Frequency ω (rad/sample)', row=2, col=1)
    return fig


# ---------------------------------------------------------------------------
# Event Handlers
# ---------------------------------------------------------------------------


def on_time_click(e):
    points = e.args.get('points', [])
    if not points:
        return
    idx = int(round(points[0]['x']))
    if 0 <= idx < N:
        state['x'][idx] = state['edit_val']
        sync_from_time()


def on_z_click(e):
    points = e.args.get('points', [])
    if not points:
        return
    z_new = complex(points[0]['x'], points[0]['y'])
    new_items = [z_new]
    if state['conjugate'] and abs(z_new.imag) > 0.05:
        new_items.append(np.conj(z_new))

    if state['z_mode'] == 'pole':
        state['poles'] = np.append(state['poles'], new_items)
    else:
        state['zeros'] = np.append(state['zeros'], new_items)
    sync_from_z()


def on_freq_click(e):
    points = e.args.get('points', [])
    if not points:
        return
    # Map clicked frequency back to bin index in fftshifted array
    freqs = np.linspace(-np.pi, np.pi, N, endpoint=False)
    k_shifted = int(np.argmin(np.abs(freqs - points[0]['x'])))

    X_shifted = np.fft.fftshift(np.fft.fft(state['x']))
    current_phase = np.angle(X_shifted[k_shifted])
    X_shifted[k_shifted] = state['edit_val'] * np.exp(1j * current_phase)

    # Enforce Hermitian symmetry X[-k] = conj(X[k]) so x[n] remains real
    # In fftshift indexing, DC is at N//2; mirror of k_shifted is (N - k_shifted) % N
    mirror_idx = (N - k_shifted) % N
    if mirror_idx != k_shifted and k_shifted != 0:
        X_shifted[mirror_idx] = np.conj(X_shifted[k_shifted])
    elif k_shifted == 0:
        # Nyquist bin (index 0 in even-length fftshift) must be purely real
        X_shifted[0] = np.real(X_shifted[0])

    sync_from_freq(X_shifted)


def apply_preset(name: str):
    n = np.arange(N)
    if name == 'impulse':
        x = np.zeros(N)
        x[0] = 1.0
    elif name == 'cosine':
        x = np.cos(2 * np.pi * 3 * n / N)
    elif name == 'damped':
        x = (0.88 ** n) * np.cos(2 * np.pi * 4 * n / N)
    elif name == 'rect':
        x = np.zeros(N)
        x[:6] = 1.0
    state['x'] = x
    sync_from_time()


def save_signal():

    savemat(signal_dir, state)

    ui.notify('Signal saved.')


async def load_signal(e: events.UploadEventArguments):
    if not e.file.name.lower().endswith('.mat'):
        ui.notify('Please upload a valid .mat file', type='negative')
        return

    raw_bytes = await e.file.read()
    mat_data = scipy.io.loadmat(io.BytesIO(raw_bytes))

    variables = [k for k in mat_data.keys() if not k.startswith('__')]

    first_var_name = variables[0]
    raw = mat_data[first_var_name]

    # Unwrap a 1×1 MATLAB cell array
    if isinstance(raw, np.ndarray) and raw.dtype == object and raw.size == 1:
        raw = raw.item()

    data = np.asarray(raw)
    if data.ndim != 2 or data.shape[1] < 2:
        ui.notify("Expected a time column and a signal column", type="negative")
        return

    x = np.real(data[:, 1])  # discard time; keep signal values
    if x.size < N:
        ui.notify(f"Expected at least {N} signal samples, got {x.size}", type="negative")
        return

    state['x'] = x[:N]
    sync_from_time()

    ui.notify(f'Loaded {e.file.name}')


def clear_z():
    state['poles'] = np.array([], dtype=complex)
    state['zeros'] = np.array([], dtype=complex)
    sync_from_z()


# ---------------------------------------------------------------------------
# NiceGUI Layout
# ---------------------------------------------------------------------------

ui.page_title('Interactive DSP Visualizer')

with ui.header().classes('bg-slate-800 text-white items-center justify-between px-6'):
    ui.label('Interactive Discrete Signal Visualizer (Time • Z-Domain • DFT)').classes('text-lg font-bold')
    with ui.row().classes('items-center gap-2'):
        ui.button('Save Signal', on_click=lambda: save_signal()).props('dense flat color=blue')
        ui.label('Presets:').classes('text-sm text-slate-300')
        ui.button('Impulse', on_click=lambda: apply_preset('impulse')).props('dense flat color=white')
        ui.button('Cosine', on_click=lambda: apply_preset('cosine')).props('dense flat color=white')
        ui.button('Damped Sine', on_click=lambda: apply_preset('damped')).props('dense flat color=white')
        ui.button('Rect Pulse', on_click=lambda: apply_preset('rect')).props('dense flat color=white')

with ui.row().classes('w-full no-wrap gap-4 p-4'):
    # 1. Time Domain Card
    with ui.card().classes('w-1/3'):
        ui.label('1. Time Domain x[n]').classes('text-md font-semibold text-blue-700')
        ui.label('Click a sample dot to set its amplitude:').classes('text-xs text-gray-500')
        time_plot = ui.plotly(build_time_fig()).classes('w-full')
        time_plot.on('plotly_click', on_time_click)
        with ui.row().classes('w-full items-center gap-2'):
            ui.label('Click Value:').classes('text-xs')
            ui.slider(min=-1.0, max=1.0, step=0.1, value=1.0).bind_value(state, 'edit_val').classes('w-40')
            ui.label().bind_text_from(state, 'edit_val', lambda v: f'{v:.1f}').classes('text-xs font-mono')

    # 2. Z-Domain Card
    with ui.card().classes('w-1/3'):
        ui.label('2. Z-Domain (Pole-Zero)').classes('text-md font-semibold text-emerald-700')
        ui.label('Click anywhere on the plane to place a pole or zero:').classes('text-xs text-gray-500')
        z_plot = ui.plotly(build_z_fig()).classes('w-full')
        z_plot.on('plotly_click', on_z_click)
        with ui.row().classes('w-full items-center justify-between'):
            ui.toggle(['pole', 'zero'], value='pole').bind_value(state, 'z_mode').props('dense')
            ui.checkbox('Conjugate Pair', value=True).bind_value(state, 'conjugate').props('dense')
            ui.button('Clear', on_click=clear_z).props('dense outline color=red size=sm')

    # 3. Frequency Domain Card
    with ui.card().classes('w-1/3'):
        ui.label('3. Frequency Domain (DFT)').classes('text-md font-semibold text-purple-700')
        ui.label('Click a magnitude bar to set bin height (uses Click Value):').classes('text-xs text-gray-500')
        freq_plot = ui.plotly(build_freq_fig()).classes('w-full')
        freq_plot.on('plotly_click', on_freq_click)
        ui.label('Hermitian symmetry is auto-enforced to keep x[n] real.').classes('text-xs text-gray-400 italic')

ui.upload(on_upload=load_signal).props('accept=.mat').classes('max-w-full')


def refresh_plots():
    time_plot.update_figure(build_time_fig())
    z_plot.update_figure(build_z_fig())
    freq_plot.update_figure(build_freq_fig())


# Initialize with a damped cosine wave
apply_preset('impulse')

ui.run(port=8080)
