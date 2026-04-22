"""URSA Interactive Paper Explorer — a CPU-friendly dashboard for exploring
the URSA discrete-diffusion framework, its benchmarks, model variants,
and evaluation dimensions.  Requires no GPU.

Launch:
    pip install dash plotly pandas
    python app_explorer.py          # opens http://127.0.0.1:8050
"""

import json
import os
import textwrap
from pathlib import Path

import dash
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

# ── Data ────────────────────────────────────────────────────────────────────

URSA_MODELS = pd.DataFrame(
    [
        {
            "Model": "URSA-0.6B-IBQ1024",
            "Task": "Text-to-Image",
            "Params": "0.6 B",
            "Quantizer": "IBQ1024",
            "Resolution": "1024×1024",
            "Data": "30 M",
            "GenEval": 0.79,
            "DPGBench": 85.6,
            "VBench-T2V": None,
            "VBench-I2V": None,
            "HF": "https://huggingface.co/BAAI/URSA-0.6B-IBQ1024",
        },
        {
            "Model": "URSA-1.7B-IBQ1024",
            "Task": "Text-to-Image",
            "Params": "0.6 B",
            "Quantizer": "IBQ1024",
            "Resolution": "1024×1024",
            "Data": "30 M",
            "GenEval": 0.80,
            "DPGBench": 86.0,
            "VBench-T2V": None,
            "VBench-I2V": None,
            "HF": "https://huggingface.co/BAAI/URSA-1.7B-IBQ1024",
        },
        {
            "Model": "URSA-0.6B-FSQ320",
            "Task": "Text-to-Video",
            "Params": "0.6 B",
            "Quantizer": "FSQ320",
            "Resolution": "49×512×320",
            "Data": "24 M",
            "GenEval": None,
            "DPGBench": None,
            "VBench-T2V": 81.4,
            "VBench-I2V": 86.0,
            "HF": "https://huggingface.co/BAAI/URSA-0.6B-FSQ320",
        },
        {
            "Model": "URSA-1.7B-FSQ320",
            "Task": "Text-to-Video",
            "Params": "1.7 B",
            "Quantizer": "FSQ320",
            "Resolution": "49×512×320",
            "Data": "24 M",
            "GenEval": None,
            "DPGBench": None,
            "VBench-T2V": 82.4,
            "VBench-I2V": 86.2,
            "HF": "https://huggingface.co/BAAI/URSA-1.7B-FSQ320",
        },
    ]
)

# Comparative benchmark data (from URSA and UDM-GRPO papers)
GENEVAL_COMPARE = pd.DataFrame(
    [
        {"Method": "SDv1.5", "Score": 0.43, "Type": "Continuous"},
        {"Method": "SDXL", "Score": 0.55, "Type": "Continuous"},
        {"Method": "PixArt-α", "Score": 0.48, "Type": "Continuous"},
        {"Method": "DALL·E 3", "Score": 0.67, "Type": "Continuous"},
        {"Method": "SD3-Medium", "Score": 0.74, "Type": "Continuous"},
        {"Method": "FLUX.1-dev", "Score": 0.82, "Type": "Continuous"},
        {"Method": "Emu3", "Score": 0.66, "Type": "Discrete (AR)"},
        {"Method": "NOVA", "Score": 0.74, "Type": "Discrete (AR)"},
        {"Method": "URSA-0.6B", "Score": 0.79, "Type": "Discrete (UDM)"},
        {"Method": "URSA-1.7B", "Score": 0.80, "Type": "Discrete (UDM)"},
        {"Method": "UDM-GRPO", "Score": 0.96, "Type": "Discrete (UDM+RL)"},
    ]
)

DPGBENCH_COMPARE = pd.DataFrame(
    [
        {"Method": "SDv1.5", "Score": 63.2, "Type": "Continuous"},
        {"Method": "SDXL", "Score": 74.7, "Type": "Continuous"},
        {"Method": "PixArt-α", "Score": 71.7, "Type": "Continuous"},
        {"Method": "DALL·E 3", "Score": 83.5, "Type": "Continuous"},
        {"Method": "SD3-Medium", "Score": 84.1, "Type": "Continuous"},
        {"Method": "FLUX.1-dev", "Score": 87.3, "Type": "Continuous"},
        {"Method": "Emu3", "Score": 80.6, "Type": "Discrete (AR)"},
        {"Method": "NOVA", "Score": 82.4, "Type": "Discrete (AR)"},
        {"Method": "URSA-0.6B", "Score": 85.6, "Type": "Discrete (UDM)"},
        {"Method": "URSA-1.7B", "Score": 86.0, "Type": "Discrete (UDM)"},
    ]
)

VBENCH_COMPARE = pd.DataFrame(
    [
        {"Method": "ModelScopeT2V", "T2V": 73.5, "I2V": None, "Type": "Continuous"},
        {"Method": "LaVie", "T2V": 74.7, "I2V": None, "Type": "Continuous"},
        {"Method": "CogVideoX-5B", "T2V": 81.6, "I2V": None, "Type": "Continuous"},
        {"Method": "NOVA-0.6B", "T2V": 79.8, "I2V": 84.8, "Type": "Discrete (AR)"},
        {"Method": "URSA-0.6B", "T2V": 81.4, "I2V": 86.0, "Type": "Discrete (UDM)"},
        {"Method": "URSA-1.7B", "T2V": 82.4, "I2V": 86.2, "Type": "Discrete (UDM)"},
    ]
)

GRPO_IMPROVE = pd.DataFrame(
    [
        {"Metric": "GenEval", "Before (Base)": 0.69, "After (UDM-GRPO)": 0.96},
        {"Metric": "PickScore", "Before (Base)": 20.46, "After (UDM-GRPO)": 23.81},
        {"Metric": "OCR Accuracy", "Before (Base)": 0.08, "After (UDM-GRPO)": 0.57},
    ]
)

# VBench evaluation dimensions
VBENCH_DIMS = [
    ("Object Class", "Recognise correct object categories in generated videos"),
    ("Scene", "Accurate scene/environment generation"),
    ("Color", "Faithful color rendering per prompt"),
    ("Spatial Relationship", "Correct spatial arrangement of objects"),
    ("Multiple Objects", "Generate correct number/type of multiple objects"),
    ("Human Action", "Realistic human actions and poses"),
    ("Appearance Style", "Consistent artistic/visual style"),
    ("Temporal Style", "Style consistency over time"),
    ("Overall Consistency", "Global coherence of the generated video"),
    ("Subject Consistency", "Identity preservation of subjects across frames"),
    ("Temporal Flickering", "Absence of frame-to-frame flicker artifacts"),
]

# Load sample prompts
REPO = Path(__file__).parent
PROMPT_FILES = {
    "GenEval": REPO / "evaluations" / "geneval" / "prompts.json",
    "DPG-Bench": REPO / "evaluations" / "dpgbench" / "prompts.json",
}
VBENCH_PROMPT_DIR = REPO / "evaluations" / "vbench" / "prompts"


def load_prompts(name):
    if name in PROMPT_FILES and PROMPT_FILES[name].exists():
        data = json.loads(PROMPT_FILES[name].read_text())
        return [p["prompt"] for p in data[:30]]
    if name.startswith("VBench:"):
        dim = name.split(":")[1].strip().lower().replace(" ", "_")
        fp = VBENCH_PROMPT_DIR / f"{dim}.txt"
        if fp.exists():
            return fp.read_text().strip().splitlines()[:30]
    return []


# ── Color palette ───────────────────────────────────────────────────────────

BG = "#0d1117"
CARD = "#161b22"
BORDER = "#30363d"
ACCENT = "#00d4aa"
ACCENT2 = "#f78166"
ACCENT3 = "#79c0ff"
TEXT = "#e6edf3"
MUTED = "#8b949e"

TYPE_COLORS = {
    "Continuous": "#79c0ff",
    "Discrete (AR)": "#f78166",
    "Discrete (UDM)": "#00d4aa",
    "Discrete (UDM+RL)": "#d2a8ff",
}

# ── Layout helpers ──────────────────────────────────────────────────────────


def card(children, **kw):
    style = {
        "backgroundColor": CARD,
        "border": f"1px solid {BORDER}",
        "borderRadius": "12px",
        "padding": "24px",
        "marginBottom": "20px",
        **kw.pop("style", {}),
    }
    return html.Div(children, style=style, **kw)


def stat_box(label, value, accent=ACCENT):
    return html.Div(
        [
            html.Div(value, style={"fontSize": "28px", "fontWeight": "700", "color": accent}),
            html.Div(label, style={"fontSize": "13px", "color": MUTED, "marginTop": "4px"}),
        ],
        style={"textAlign": "center", "flex": "1", "padding": "12px"},
    )


# ── Plotly template ─────────────────────────────────────────────────────────

PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, system-ui, sans-serif"),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        colorway=[ACCENT, ACCENT2, ACCENT3, "#d2a8ff", "#f0e68c"],
        margin=dict(l=50, r=20, t=40, b=50),
    )
)

# ── Build figures ───────────────────────────────────────────────────────────


def fig_geneval():
    df = GENEVAL_COMPARE.sort_values("Score")
    fig = px.bar(
        df,
        x="Score",
        y="Method",
        color="Type",
        orientation="h",
        color_discrete_map=TYPE_COLORS,
        template=PLOTLY_TEMPLATE,
        title="GenEval Benchmark (higher = better)",
    )
    fig.update_layout(height=420, yaxis_title="", xaxis_title="Score", legend_title="Paradigm")
    fig.update_traces(texttemplate="%{x:.2f}", textposition="outside", textfont_size=11)
    return fig


def fig_dpgbench():
    df = DPGBENCH_COMPARE.sort_values("Score")
    fig = px.bar(
        df,
        x="Score",
        y="Method",
        color="Type",
        orientation="h",
        color_discrete_map=TYPE_COLORS,
        template=PLOTLY_TEMPLATE,
        title="DPG-Bench (higher = better)",
    )
    fig.update_layout(height=420, yaxis_title="", xaxis_title="Overall Score", legend_title="Paradigm")
    fig.update_traces(texttemplate="%{x:.1f}", textposition="outside", textfont_size=11)
    return fig


def fig_vbench():
    df = VBENCH_COMPARE.sort_values("T2V")
    fig = go.Figure(template=PLOTLY_TEMPLATE)
    fig.add_trace(
        go.Bar(
            y=df["Method"],
            x=df["T2V"],
            name="T2V",
            orientation="h",
            marker_color=ACCENT,
            text=df["T2V"].apply(lambda v: f"{v:.1f}" if pd.notna(v) else ""),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            y=df["Method"],
            x=df["I2V"],
            name="I2V",
            orientation="h",
            marker_color=ACCENT3,
            text=df["I2V"].apply(lambda v: f"{v:.1f}" if pd.notna(v) else ""),
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        height=360,
        title="VBench Scores (higher = better)",
        yaxis_title="",
        xaxis_title="VBench Score",
    )
    return fig


def fig_grpo():
    fig = go.Figure(template=PLOTLY_TEMPLATE)
    metrics = GRPO_IMPROVE["Metric"]
    fig.add_trace(
        go.Bar(
            x=metrics,
            y=GRPO_IMPROVE["Before (Base)"],
            name="Base URSA",
            marker_color=MUTED,
            text=GRPO_IMPROVE["Before (Base)"].apply(lambda v: f"{v:.2f}" if v < 1 else f"{v:.2f}"),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=metrics,
            y=GRPO_IMPROVE["After (UDM-GRPO)"],
            name="+ UDM-GRPO",
            marker_color="#d2a8ff",
            text=GRPO_IMPROVE["After (UDM-GRPO)"].apply(lambda v: f"{v:.2f}" if v < 1 else f"{v:.2f}"),
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        height=380,
        title="UDM-GRPO Reinforcement Learning Gains",
        yaxis_title="Score",
    )
    return fig


# ── Code generator snippets ─────────────────────────────────────────────────

CODE_SNIPPETS = {
    "Text → Image (T2I)": textwrap.dedent("""\
        import torch
        from diffnext.pipelines import URSAPipeline

        pipe = URSAPipeline.from_pretrained(
            "BAAI/URSA-1.7B-IBQ1024",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to("cuda")

        image = pipe(
            prompt="A lone grizzly bear walks through a misty forest at dawn.",
            negative_prompt="worst quality, low quality, blurry, distorted",
            height=1024, width=1024,
            guidance_scale=7, num_inference_steps=25,
        ).frames[0]
        image.save("output.jpg")
    """),
    "Text → Image → Video (TI2V)": textwrap.dedent("""\
        import torch, numpy
        from diffnext.pipelines import URSAPipeline
        from diffnext.utils import export_to_video

        pipe = URSAPipeline.from_pretrained(
            "BAAI/URSA-1.7B-FSQ320",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to("cuda")

        text = "A lone grizzly bear walks through a misty forest."

        # Step 1: generate anchor image
        image = pipe(prompt=text, height=320, width=512,
                     num_frames=1, num_inference_steps=25).frames[0]

        # Step 2: animate into video
        video = pipe(prompt=f"motion=9.0, {text}",
                     height=320, width=512,
                     num_frames=49, num_inference_steps=50).frames[0]
        export_to_video(video, "output.mp4", fps=12)
    """),
    "Image → Video (I2V)": textwrap.dedent("""\
        import torch
        from diffnext.pipelines import URSAPipeline
        from diffnext.utils import export_to_video

        pipe = URSAPipeline.from_pretrained(
            "BAAI/URSA-1.7B-FSQ320",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to("cuda")

        # Use your own image as the first frame
        image = pipe(prompt="motion=9.0, a bear in a forest",
                     height=320, width=512,
                     num_frames=49, num_inference_steps=50).frames[0]
        export_to_video(image, "animated.mp4", fps=12)
    """),
    "Long Video (V2V autoregressive)": textwrap.dedent("""\
        import torch, numpy
        from diffnext.pipelines import URSAPipeline
        from diffnext.utils import export_to_video

        pipe = URSAPipeline.from_pretrained(
            "BAAI/URSA-1.7B-FSQ320",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to("cuda")

        text = "motion=5.0, a bear walking through misty pines"

        # Initial 49-frame clip
        video = pipe(prompt=text, height=320, width=512,
                     num_frames=49, num_inference_steps=50).frames[0]

        # Extend autoregressively (13-frame overlap each step)
        for i in range(4):
            cond = video[-13:]
            ext = pipe(prompt=text, video=cond, height=320, width=512,
                       num_frames=49, num_inference_steps=50,
                       num_cond_frames=13, cond_noise_scale=0.1).frames[0]
            video = numpy.concatenate([video, ext[13:]])

        export_to_video(video, f"long_{video.shape[0]}f.mp4", fps=12)
    """),
}

# ── App layout ──────────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    title="URSA Explorer",
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)

TABS = ["overview", "benchmarks", "models", "evaluation", "codegen"]
TAB_LABELS = {
    "overview": "Overview",
    "benchmarks": "Benchmarks",
    "models": "Model Zoo",
    "evaluation": "Evaluation",
    "codegen": "Code Generator",
}


def make_nav(active):
    btns = []
    for t in TABS:
        is_active = t == active
        btns.append(
            html.Button(
                TAB_LABELS[t],
                id={"type": "nav-btn", "index": t},
                n_clicks=0,
                style={
                    "background": ACCENT if is_active else "transparent",
                    "color": BG if is_active else TEXT,
                    "border": f"1px solid {ACCENT if is_active else BORDER}",
                    "borderRadius": "8px",
                    "padding": "8px 20px",
                    "cursor": "pointer",
                    "fontWeight": "600" if is_active else "400",
                    "fontSize": "14px",
                    "transition": "all 0.2s",
                },
            )
        )
    return btns


# ── Tab content builders ────────────────────────────────────────────────────


def tab_overview():
    return html.Div(
        [
            card(
                [
                    html.H2(
                        "URSA: Uniform Discrete Diffusion with Metric Path",
                        style={"color": TEXT, "marginBottom": "6px"},
                    ),
                    html.P(
                        "A simple yet powerful framework that bridges the gap between discrete and "
                        "continuous diffusion approaches for video generation.",
                        style={"color": MUTED, "fontSize": "15px", "lineHeight": "1.6"},
                    ),
                    html.Div(
                        [
                            html.A(
                                "Paper",
                                href="https://arxiv.org/abs/2510.24717",
                                target="_blank",
                                style={
                                    "color": BG,
                                    "background": ACCENT,
                                    "padding": "6px 16px",
                                    "borderRadius": "6px",
                                    "textDecoration": "none",
                                    "fontWeight": "600",
                                    "marginRight": "10px",
                                },
                            ),
                            html.A(
                                "GitHub",
                                href="https://github.com/baaivision/URSA",
                                target="_blank",
                                style={
                                    "color": TEXT,
                                    "border": f"1px solid {BORDER}",
                                    "padding": "6px 16px",
                                    "borderRadius": "6px",
                                    "textDecoration": "none",
                                    "marginRight": "10px",
                                },
                            ),
                            html.A(
                                "HuggingFace",
                                href="https://huggingface.co/collections/BAAI/ursa",
                                target="_blank",
                                style={
                                    "color": TEXT,
                                    "border": f"1px solid {BORDER}",
                                    "padding": "6px 16px",
                                    "borderRadius": "6px",
                                    "textDecoration": "none",
                                    "marginRight": "10px",
                                },
                            ),
                            html.A(
                                "UDM-GRPO",
                                href="https://github.com/Yovecent/UDM-GRPO",
                                target="_blank",
                                style={
                                    "color": TEXT,
                                    "border": f"1px solid {BORDER}",
                                    "padding": "6px 16px",
                                    "borderRadius": "6px",
                                    "textDecoration": "none",
                                },
                            ),
                        ],
                        style={"marginTop": "16px", "display": "flex", "flexWrap": "wrap", "gap": "8px"},
                    ),
                ]
            ),
            # Key stats
            card(
                html.Div(
                    [
                        stat_box("GenEval (T2I)", "0.80", ACCENT),
                        stat_box("DPG-Bench (T2I)", "86.0", ACCENT3),
                        stat_box("VBench-T2V", "82.4", ACCENT2),
                        stat_box("VBench-I2V", "86.2", "#d2a8ff"),
                        stat_box("UDM-GRPO GenEval", "0.96", "#f0e68c"),
                    ],
                    style={"display": "flex", "gap": "8px", "flexWrap": "wrap"},
                ),
                style={"padding": "16px 12px"},
            ),
            # Key contributions
            html.Div(
                [
                    card(
                        [
                            html.H3(
                                "Uniform Discrete Diffusion",
                                style={"color": ACCENT, "fontSize": "16px", "marginBottom": "8px"},
                            ),
                            html.P(
                                "Formulates video generation as iterative global refinement of "
                                "discrete spatiotemporal tokens, using a metric path that enables "
                                "efficient transitions between diffusion states.",
                                style={"color": MUTED, "fontSize": "13px", "lineHeight": "1.6"},
                            ),
                        ],
                        style={"flex": "1", "minWidth": "280px"},
                    ),
                    card(
                        [
                            html.H3(
                                "Multi-Task Unified Model",
                                style={"color": ACCENT2, "fontSize": "16px", "marginBottom": "8px"},
                            ),
                            html.P(
                                "T2I, T2V, I2V, and V2V in a single model via asynchronous "
                                "timestep scheduling. One model handles all video generation tasks "
                                "without task-specific heads or fine-tuning.",
                                style={"color": MUTED, "fontSize": "13px", "lineHeight": "1.6"},
                            ),
                        ],
                        style={"flex": "1", "minWidth": "280px"},
                    ),
                    card(
                        [
                            html.H3(
                                "UDM-GRPO (RL Framework)",
                                style={"color": "#d2a8ff", "fontSize": "16px", "marginBottom": "8px"},
                            ),
                            html.P(
                                "First GRPO integration for uniform diffusion: treats the final "
                                "clean sample as the action, reconstructs trajectories via the "
                                "forward process, and adds Reduced-Step + CFG-Free strategies.",
                                style={"color": MUTED, "fontSize": "13px", "lineHeight": "1.6"},
                            ),
                        ],
                        style={"flex": "1", "minWidth": "280px"},
                    ),
                ],
                style={"display": "flex", "gap": "16px", "flexWrap": "wrap"},
            ),
            # Architecture diagram (CSS-based)
            card(
                [
                    html.H3("Pipeline Architecture", style={"color": TEXT, "marginBottom": "16px"}),
                    html.Div(
                        [
                            _arch_block("Text Encoder", "(Qwen3 / Phi)", ACCENT3),
                            _arch_arrow(),
                            _arch_block("Transformer", "(URSATransformer3D)", ACCENT),
                            _arch_arrow(),
                            _arch_block("Discrete Diffusion", "(KineticOptimal\nScheduler)", "#d2a8ff"),
                            _arch_arrow(),
                            _arch_block("VQ-VAE Decoder", "(IBQ1024 / FSQ320)", ACCENT2),
                            _arch_arrow(),
                            _arch_block("Output", "(Image / Video)", "#f0e68c"),
                        ],
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "justifyContent": "center",
                            "gap": "4px",
                            "flexWrap": "wrap",
                            "padding": "20px 0",
                        },
                    ),
                    html.P(
                        "URSA uses a 3D transformer backbone that operates on discrete tokens produced "
                        "by VQ-VAE quantizers (IBQ1024 for images, FSQ320 for video). The kinetic-optimal "
                        "discrete flow matching scheduler provides the diffusion trajectory with a metric "
                        "path that minimizes transition cost.",
                        style={"color": MUTED, "fontSize": "13px", "lineHeight": "1.6", "marginTop": "12px"},
                    ),
                ]
            ),
        ]
    )


def _arch_block(label, sublabel, color):
    return html.Div(
        [
            html.Div(label, style={"fontWeight": "700", "fontSize": "13px"}),
            html.Div(
                sublabel,
                style={"fontSize": "10px", "color": MUTED, "whiteSpace": "pre-wrap", "marginTop": "2px"},
            ),
        ],
        style={
            "border": f"2px solid {color}",
            "borderRadius": "10px",
            "padding": "12px 16px",
            "textAlign": "center",
            "color": color,
            "minWidth": "120px",
            "background": f"{color}11",
        },
    )


def _arch_arrow():
    return html.Div(
        "\u279c",
        style={"color": MUTED, "fontSize": "20px", "padding": "0 2px"},
    )


def tab_benchmarks():
    return html.Div(
        [
            html.Div(
                [
                    card(dcc.Graph(figure=fig_geneval(), config={"displayModeBar": False})),
                    card(dcc.Graph(figure=fig_dpgbench(), config={"displayModeBar": False})),
                ],
                style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"},
            ),
            html.Div(
                [
                    card(dcc.Graph(figure=fig_vbench(), config={"displayModeBar": False})),
                    card(dcc.Graph(figure=fig_grpo(), config={"displayModeBar": False})),
                ],
                style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"},
            ),
            card(
                [
                    html.H3("Key Takeaways", style={"color": TEXT, "marginBottom": "10px"}),
                    html.Ul(
                        [
                            html.Li(
                                "URSA is the first discrete diffusion model to match continuous SOTA "
                                "(FLUX.1-dev) on text-to-image benchmarks.",
                                style={"marginBottom": "6px"},
                            ),
                            html.Li(
                                "UDM-GRPO pushes GenEval from 0.69 to 0.96, surpassing all continuous "
                                "and discrete methods — the largest RL-driven gain in this space.",
                                style={"marginBottom": "6px"},
                            ),
                            html.Li(
                                "On video generation (VBench), URSA-1.7B beats CogVideoX-5B (a 3x "
                                "larger continuous model) with 82.4 vs 81.6.",
                            ),
                        ],
                        style={"color": MUTED, "fontSize": "13px", "lineHeight": "1.7", "paddingLeft": "20px"},
                    ),
                ]
            ),
        ]
    )


def tab_models():
    # Model cards
    cards = []
    for _, row in URSA_MODELS.iterrows():
        is_t2i = row["Task"] == "Text-to-Image"
        color = ACCENT if is_t2i else ACCENT2
        metrics_html = []
        if is_t2i:
            metrics_html = [
                _metric_pill("GenEval", f"{row['GenEval']:.2f}", color),
                _metric_pill("DPGBench", f"{row['DPGBench']:.1f}", color),
            ]
        else:
            metrics_html = [
                _metric_pill("VBench-T2V", f"{row['VBench-T2V']:.1f}", color),
                _metric_pill("VBench-I2V", f"{row['VBench-I2V']:.1f}", color),
            ]
        cards.append(
            card(
                [
                    html.Div(
                        [
                            html.H3(row["Model"], style={"color": color, "marginBottom": "4px", "fontSize": "17px"}),
                            html.Span(
                                row["Task"],
                                style={
                                    "fontSize": "11px",
                                    "background": f"{color}22",
                                    "color": color,
                                    "padding": "2px 8px",
                                    "borderRadius": "4px",
                                },
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            _detail("Params", row["Params"]),
                            _detail("Quantizer", row["Quantizer"]),
                            _detail("Resolution", row["Resolution"]),
                            _detail("Training Data", row["Data"]),
                        ],
                        style={"marginTop": "14px"},
                    ),
                    html.Div(metrics_html, style={"display": "flex", "gap": "10px", "marginTop": "14px"}),
                    html.A(
                        "View on HuggingFace",
                        href=row["HF"],
                        target="_blank",
                        style={
                            "display": "inline-block",
                            "marginTop": "14px",
                            "color": ACCENT3,
                            "fontSize": "13px",
                            "textDecoration": "none",
                        },
                    ),
                ],
                style={"flex": "1", "minWidth": "280px"},
            )
        )
    return html.Div(
        [
            html.Div(cards, style={"display": "grid", "gridTemplateColumns": "repeat(auto-fill, minmax(300px, 1fr))", "gap": "16px"}),
            card(
                [
                    html.H3("Training Configuration", style={"color": TEXT, "marginBottom": "12px"}),
                    html.Div(
                        [
                            _detail("Optimizer", "AdamW (lr=3e-5, betas=[0.9, 0.95])"),
                            _detail("LR Schedule", "Cosine decay (min=1e-5, warmup=500 steps)"),
                            _detail("Precision", "BF16 mixed precision"),
                            _detail("Gradient Checkpointing", "Level 2 (MLP + QKV checkpointing)"),
                            _detail("Distributed", "DeepSpeed ZeRO Stage 2 via Accelerate"),
                            _detail("T2I Steps", "120,000 (batch 512)"),
                            _detail("T2V Steps", "20,000 (batch 256)"),
                        ]
                    ),
                ]
            ),
        ]
    )


def _detail(label, value):
    return html.Div(
        [
            html.Span(f"{label}: ", style={"color": MUTED, "fontSize": "13px"}),
            html.Span(value, style={"color": TEXT, "fontSize": "13px", "fontWeight": "500"}),
        ],
        style={"marginBottom": "4px"},
    )


def _metric_pill(label, value, color):
    return html.Div(
        [
            html.Span(label, style={"fontSize": "11px", "color": MUTED}),
            html.Div(value, style={"fontSize": "20px", "fontWeight": "700", "color": color}),
        ],
        style={
            "textAlign": "center",
            "border": f"1px solid {color}33",
            "borderRadius": "8px",
            "padding": "8px 16px",
            "flex": "1",
            "background": f"{color}0a",
        },
    )


def tab_evaluation():
    bench_options = [{"label": "GenEval", "value": "GenEval"}, {"label": "DPG-Bench", "value": "DPG-Bench"}]
    for dim_name, _ in VBENCH_DIMS:
        bench_options.append({"label": f"VBench: {dim_name}", "value": f"VBench:{dim_name}"})
    return html.Div(
        [
            card(
                [
                    html.H3("Evaluation Dimensions", style={"color": TEXT, "marginBottom": "12px"}),
                    html.P(
                        "URSA is evaluated across three major benchmarks with a total of 11+ "
                        "fine-grained video quality dimensions.",
                        style={"color": MUTED, "fontSize": "13px", "marginBottom": "16px"},
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        name,
                                        style={
                                            "fontWeight": "600",
                                            "color": ACCENT,
                                            "fontSize": "14px",
                                        },
                                    ),
                                    html.Div(desc, style={"color": MUTED, "fontSize": "12px"}),
                                ],
                                style={
                                    "padding": "10px 14px",
                                    "border": f"1px solid {BORDER}",
                                    "borderRadius": "8px",
                                },
                            )
                            for name, desc in VBENCH_DIMS
                        ],
                        style={
                            "display": "grid",
                            "gridTemplateColumns": "repeat(auto-fill, minmax(280px, 1fr))",
                            "gap": "10px",
                        },
                    ),
                ]
            ),
            card(
                [
                    html.H3("Prompt Explorer", style={"color": TEXT, "marginBottom": "12px"}),
                    html.P(
                        "Browse sample evaluation prompts from each benchmark.",
                        style={"color": MUTED, "fontSize": "13px", "marginBottom": "12px"},
                    ),
                    dcc.Dropdown(
                        id="bench-dropdown",
                        options=bench_options,
                        value="GenEval",
                        style={"marginBottom": "14px"},
                        className="dark-dropdown",
                    ),
                    html.Div(id="prompt-list"),
                ]
            ),
        ]
    )


def tab_codegen():
    return html.Div(
        [
            card(
                [
                    html.H3("Quick Start Code Generator", style={"color": TEXT, "marginBottom": "8px"}),
                    html.P(
                        "Select a generation mode to get a copy-paste-ready Python snippet. "
                        "All snippets require a CUDA GPU and the diffnext package installed.",
                        style={"color": MUTED, "fontSize": "13px", "marginBottom": "16px"},
                    ),
                    dcc.Dropdown(
                        id="code-dropdown",
                        options=[{"label": k, "value": k} for k in CODE_SNIPPETS],
                        value="Text → Image (T2I)",
                        style={"marginBottom": "14px"},
                        className="dark-dropdown",
                    ),
                    html.Div(id="code-block"),
                ]
            ),
            card(
                [
                    html.H3("Installation", style={"color": TEXT, "marginBottom": "10px"}),
                    html.Pre(
                        "pip install diffusers transformers>=4.57.1 accelerate imageio "
                        "imageio-ffmpeg omegaconf wandb\n"
                        "git clone https://github.com/baaivision/URSA.git\n"
                        "cd URSA && pip install .",
                        style={
                            "background": "#0d1117",
                            "border": f"1px solid {BORDER}",
                            "borderRadius": "8px",
                            "padding": "16px",
                            "color": ACCENT,
                            "fontSize": "13px",
                            "overflowX": "auto",
                        },
                    ),
                    html.H3("Gradio Demos (GPU required)", style={"color": TEXT, "margin": "16px 0 10px"}),
                    html.Pre(
                        "# Text-to-Image\n"
                        'python scripts/app_ursa_t2i.py --model "BAAI/URSA-1.7B-IBQ1024" --device 0\n\n'
                        "# Text-to-Image-to-Video\n"
                        'python scripts/app_ursa_ti2v.py --model "BAAI/URSA-1.7B-FSQ320" --device 0',
                        style={
                            "background": "#0d1117",
                            "border": f"1px solid {BORDER}",
                            "borderRadius": "8px",
                            "padding": "16px",
                            "color": ACCENT3,
                            "fontSize": "13px",
                            "overflowX": "auto",
                        },
                    ),
                ]
            ),
        ]
    )


TAB_BUILDERS = {
    "overview": tab_overview,
    "benchmarks": tab_benchmarks,
    "models": tab_models,
    "evaluation": tab_evaluation,
    "codegen": tab_codegen,
}

# ── Main layout ─────────────────────────────────────────────────────────────

app.layout = html.Div(
    [
        dcc.Location(id="url", refresh=False),
        dcc.Store(id="active-tab", data="overview"),
        # Header
        html.Div(
            [
                html.Div(
                    [
                        html.Span(
                            "URSA",
                            style={
                                "fontSize": "24px",
                                "fontWeight": "800",
                                "color": ACCENT,
                                "letterSpacing": "-0.5px",
                            },
                        ),
                        html.Span(
                            " Explorer",
                            style={"fontSize": "24px", "fontWeight": "300", "color": TEXT},
                        ),
                    ]
                ),
                html.Div(
                    id="nav-bar",
                    style={"display": "flex", "gap": "8px", "flexWrap": "wrap"},
                ),
            ],
            style={
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "padding": "16px 32px",
                "borderBottom": f"1px solid {BORDER}",
                "flexWrap": "wrap",
                "gap": "12px",
            },
        ),
        # Content
        html.Div(
            id="tab-content",
            style={"padding": "24px 32px", "maxWidth": "1400px", "margin": "0 auto"},
        ),
        # Footer
        html.Div(
            [
                html.Span("URSA Explorer — interactive companion for ", style={"color": MUTED}),
                html.A(
                    "arXiv:2510.24717",
                    href="https://arxiv.org/abs/2510.24717",
                    target="_blank",
                    style={"color": ACCENT3},
                ),
                html.Span(" & ", style={"color": MUTED}),
                html.A(
                    "arXiv:2604.18518",
                    href="https://arxiv.org/abs/2604.18518",
                    target="_blank",
                    style={"color": ACCENT3},
                ),
            ],
            style={
                "textAlign": "center",
                "padding": "20px",
                "borderTop": f"1px solid {BORDER}",
                "fontSize": "12px",
            },
        ),
    ],
    style={
        "backgroundColor": BG,
        "color": TEXT,
        "fontFamily": "Inter, system-ui, -apple-system, sans-serif",
        "minHeight": "100vh",
    },
)

# ── Callbacks ───────────────────────────────────────────────────────────────


@callback(
    Output("active-tab", "data"),
    Output("nav-bar", "children"),
    Output("tab-content", "children"),
    Input("active-tab", "data"),
    Input("url", "search"),
    Input({"type": "nav-btn", "index": dash.ALL}, "n_clicks"),
    prevent_initial_call=False,
)
def update_tab(current_tab, search, nav_clicks):
    ctx = dash.callback_context
    if ctx.triggered_id and isinstance(ctx.triggered_id, dict):
        current_tab = ctx.triggered_id["index"]
    elif search and search.startswith("?tab="):
        tab_param = search.split("?tab=")[1].split("&")[0]
        if tab_param in TABS:
            current_tab = tab_param
    nav = make_nav(current_tab)
    content = TAB_BUILDERS.get(current_tab, tab_overview)()
    return current_tab, nav, content


@callback(
    Output("prompt-list", "children"),
    Input("bench-dropdown", "value"),
    prevent_initial_call=False,
)
def update_prompts(bench):
    prompts = load_prompts(bench or "GenEval")
    if not prompts:
        return html.P("No prompts found for this dimension.", style={"color": MUTED})
    return html.Div(
        [
            html.Div(
                [
                    html.Span(f"{i + 1}.", style={"color": ACCENT, "marginRight": "8px", "fontWeight": "600"}),
                    html.Span(p, style={"color": TEXT}),
                ],
                style={
                    "padding": "8px 12px",
                    "borderBottom": f"1px solid {BORDER}",
                    "fontSize": "13px",
                },
            )
            for i, p in enumerate(prompts)
        ]
    )


@callback(
    Output("code-block", "children"),
    Input("code-dropdown", "value"),
    prevent_initial_call=False,
)
def update_code(mode):
    snippet = CODE_SNIPPETS.get(mode, "")
    return html.Pre(
        snippet,
        style={
            "background": "#0d1117",
            "border": f"1px solid {BORDER}",
            "borderRadius": "8px",
            "padding": "16px",
            "color": "#e6edf3",
            "fontSize": "13px",
            "lineHeight": "1.6",
            "overflowX": "auto",
            "whiteSpace": "pre-wrap",
        },
    )


# ── Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
