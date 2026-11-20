"""Narrated Manim scene for the 1994 ALOPEX paper.

The scene is intentionally driven by ``generated/narration_manifest.json``.
Run ``python build.py --quality preview`` instead of invoking this file before
the narration assets have been generated.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from manim import *

from alopex_sim import illustrative_objective, illustrative_trace


ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "generated" / "narration_manifest.json"

BG = "#0B1020"
PANEL = "#151D32"
PANEL_2 = "#202A44"
TEXT = "#F1F5F9"
MUTED = "#A8B3CF"
CYAN = "#42D6E8"
BLUE = "#5B8FF9"
ORANGE = "#FFB454"
RED = "#FF6B6B"
GREEN = "#55D187"
PURPLE = "#B794F6"
YELLOW = "#F4D35E"
PAPER = "#D8DEE9"


def load_manifest() -> list[dict[str, object]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            "Narration manifest missing. Run `uv run python build.py --assets-only` first."
        )
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("narration manifest is empty")
    return manifest


def compact_text(text: str, *, size: int = 28, color: str = TEXT, width: float = 11.8) -> Text:
    mob = Text(text, font="DejaVu Sans", font_size=size, color=color, line_spacing=0.85)
    if mob.width > width:
        mob.scale_to_fit_width(width)
    return mob


def pill(text: str, color: str, *, font_size: int = 20) -> VGroup:
    label = Text(text, font="DejaVu Sans", font_size=font_size, color=color, weight=BOLD)
    box = RoundedRectangle(
        corner_radius=0.14,
        width=label.width + 0.36,
        height=label.height + 0.24,
        stroke_color=color,
        stroke_width=1.4,
        fill_color=color,
        fill_opacity=0.10,
    )
    return VGroup(box, label)


def panel(width: float, height: float, *, stroke: str = PANEL_2) -> RoundedRectangle:
    return RoundedRectangle(
        corner_radius=0.20,
        width=width,
        height=height,
        stroke_color=stroke,
        stroke_width=1.5,
        fill_color=PANEL,
        fill_opacity=0.96,
    )


def network_graph(
    layer_sizes: Sequence[int],
    *,
    width: float = 7.8,
    height: float = 4.0,
    recurrent: bool = False,
    node_color: str = CYAN,
) -> VGroup:
    layers: list[VGroup] = []
    x_positions = np.linspace(-width / 2, width / 2, len(layer_sizes))
    for x_pos, size in zip(x_positions, layer_sizes):
        ys = np.linspace(-height / 2, height / 2, size) if size > 1 else np.array([0.0])
        nodes = VGroup(
            *[
                Circle(
                    radius=0.20,
                    stroke_color=node_color,
                    stroke_width=2,
                    fill_color=PANEL_2,
                    fill_opacity=1,
                ).move_to([x_pos, y_pos, 0])
                for y_pos in ys
            ]
        )
        layers.append(nodes)

    connections = VGroup()
    for left, right in zip(layers[:-1], layers[1:]):
        for source in left:
            for target in right:
                connections.add(
                    Line(
                        source.get_right(),
                        target.get_left(),
                        color=BLUE,
                        stroke_width=1.5,
                        stroke_opacity=0.65,
                    )
                )

    loops = VGroup()
    if recurrent and len(layers) >= 3:
        hidden = layers[1]
        for source in hidden:
            loops.add(
                ArcBetweenPoints(
                    source.get_top() + 0.03 * UP,
                    source.get_right() + 0.03 * RIGHT,
                    angle=-1.5 * PI,
                    color=PURPLE,
                    stroke_width=1.6,
                ).add_tip(tip_length=0.10)
            )
        for source in hidden:
            for target in hidden:
                if source is not target:
                    loops.add(
                        CurvedArrow(
                            source.get_center(),
                            target.get_center(),
                            angle=0.25,
                            color=PURPLE,
                            stroke_width=1.1,
                            tip_length=0.09,
                        )
                    )

    return VGroup(connections, loops, *layers)


class AlopexPaperTour(Scene):
    """Complete narrated paper tour."""

    def setup(self) -> None:
        self.camera.background_color = BG
        self.manifest = load_manifest()
        self.beats = {str(item["id"]): item for item in self.manifest}
        self.used_beats: list[str] = []

    @contextmanager
    def voice_beat(self, beat_id: str) -> Iterator[float]:
        if beat_id not in self.beats:
            raise KeyError(f"unknown narration beat: {beat_id}")
        beat = self.beats[beat_id]
        start = float(self.time)
        duration = float(beat["duration"])
        self.add_sound(str(ROOT / str(beat["audio"])))
        self.used_beats.append(beat_id)
        yield duration
        elapsed = float(self.time) - start
        remaining = duration - elapsed
        if remaining > 1 / max(config.frame_rate, 1):
            self.wait(remaining)
        elif remaining < -0.12:
            raise RuntimeError(
                f"animations for {beat_id} overran narration by {-remaining:.2f} seconds"
            )

    def construct(self) -> None:
        self.opening()
        self.correlation_mechanism()
        self.temperature_and_annealing()
        self.why_unusual()
        self.paper_evidence()
        self.conclusion()
        expected = [str(item["id"]) for item in self.manifest]
        if self.used_beats != expected:
            raise RuntimeError("scene beat order differs from narration manifest")

    def clear_all(self, run_time: float = 0.8) -> None:
        # Section cuts are instantaneous so the audio timeline remains exactly
        # equal to the cumulative durations in narration_manifest.json.
        self.clear()

    def heading(self, title: str, section: str | None = None) -> VGroup:
        title_mob = Text(title, font="DejaVu Sans", font_size=34, color=TEXT, weight=BOLD)
        title_mob.to_edge(UP, buff=0.28).to_edge(LEFT, buff=0.45)
        tag = None
        if section:
            tag = pill(section, CYAN, font_size=15).to_edge(UP, buff=0.27).to_edge(RIGHT, buff=0.4)
            # Reserve the upper-right corner for the section marker.  Several
            # research-oriented headings are deliberately descriptive, so
            # size them against the actual marker width instead of relying on
            # a brittle character-count heuristic.
            available_width = tag.get_left()[0] - title_mob.get_left()[0] - 0.28
            if title_mob.width > available_width:
                title_mob.scale_to_fit_width(available_width)
                title_mob.to_edge(LEFT, buff=0.45)
        underline = Line(
            title_mob.get_corner(DL) + 0.08 * DOWN,
            [6.55, title_mob.get_bottom()[1] - 0.08, 0],
            color=PANEL_2,
            stroke_width=2,
        )
        group = VGroup(title_mob, underline)
        if tag is not None:
            group.add(tag)
        return group

    def paper_tag(self) -> VGroup:
        return pill("PAPER-REPORTED RESULT", ORANGE, font_size=16).to_corner(UR, buff=0.38).shift(0.53 * DOWN)

    def illustrative_tag(self) -> VGroup:
        return pill("SEEDED ILLUSTRATION", PURPLE, font_size=16).to_corner(UR, buff=0.38).shift(0.53 * DOWN)

    def opening(self) -> None:
        self.next_section("Opening and motivation")
        title = compact_text(
            "ALOPEX", size=76, color=CYAN, width=10.0
        ).shift(0.7 * UP)
        subtitle = compact_text(
            "A Correlation-Based Learning Algorithm\nfor Feed-Forward and Recurrent Neural Networks",
            size=33,
            color=TEXT,
            width=11.3,
        ).next_to(title, DOWN, buff=0.35)
        authors = compact_text(
            "K. P. Unnikrishnan  •  K. P. Venugopal  •  Neural Computation, 1994",
            size=23,
            color=MUTED,
        ).next_to(subtitle, DOWN, buff=0.42)
        question = compact_text(
            "Can a network learn from one global error change—without explicit derivatives?",
            size=26,
            color=YELLOW,
        ).to_edge(DOWN, buff=0.78).shift(1.25 * UP)
        with self.voice_beat("opening_title") as duration:
            self.play(Write(title), run_time=duration * 0.22)
            self.play(FadeIn(subtitle, shift=0.15 * UP), run_time=duration * 0.28)
            self.play(FadeIn(authors), run_time=duration * 0.18)
            self.play(FadeIn(question, shift=0.12 * UP), run_time=duration * 0.20)

        self.remove(title, subtitle, authors, question)
        header = self.heading("Learning as optimization", "ORIGINAL 1994 PAPER")
        weights = pill("weights  w", CYAN, font_size=24).move_to(4.6 * LEFT + 0.5 * UP)
        net = network_graph([2, 3, 1], width=4.0, height=2.3).move_to(0.3 * LEFT + 0.4 * UP)
        error = pill("error  E", RED, font_size=24).move_to(4.7 * RIGHT + 0.5 * UP)
        arrows = VGroup(
            Arrow(weights.get_right(), net.get_left(), buff=0.16, color=MUTED),
            Arrow(net.get_right(), error.get_left(), buff=0.16, color=MUTED),
        )
        search = compact_text(
            "search weight space for a lower objective",
            size=25,
            color=GREEN,
        ).move_to(0.4 * DOWN)
        desiderata = VGroup(
            pill("feed-forward", BLUE),
            pill("recurrent", PURPLE),
            pill("arbitrary transfer functions", CYAN),
            pill("multiple error measures", ORANGE),
        ).arrange(RIGHT, buff=0.18).scale(0.78).to_edge(DOWN, buff=0.85).shift(1.25 * UP)
        with self.voice_beat("opening_context") as duration:
            self.play(FadeIn(header), run_time=duration * 0.10)
            self.play(FadeIn(weights), Create(net), FadeIn(error), Create(arrows[0]), Create(arrows[1]), run_time=duration * 0.43)
            self.play(FadeIn(search), run_time=duration * 0.15)
            self.play(LaggedStart(*[FadeIn(item, shift=0.1 * UP) for item in desiderata], lag_ratio=0.15), run_time=duration * 0.22)

        self.clear_all(0.6)
        header = self.heading("Two routes to credit assignment", "MOTIVATION")
        divider = Line(ORIGIN + 2.55 * UP, ORIGIN + 2.25 * DOWN, color=PANEL_2)
        bp_title = compact_text("BACKPROPAGATION", size=25, color=BLUE).move_to(3.45 * LEFT + 2.1 * UP)
        al_title = compact_text("ALOPEX", size=25, color=CYAN).move_to(3.45 * RIGHT + 2.1 * UP)
        bp_net = network_graph([2, 3, 1], width=4.4, height=2.4, node_color=BLUE).move_to(3.45 * LEFT + 0.25 * UP)
        al_net = network_graph([2, 3, 1], width=4.4, height=2.4, node_color=CYAN).move_to(3.45 * RIGHT + 0.25 * UP)
        chain = compact_text("chain rule through layers", size=22, color=MUTED).move_to(3.45 * LEFT + 1.55 * DOWN)
        memory = compact_text("local Δw  ×  global ΔE", size=24, color=YELLOW).move_to(3.45 * RIGHT + 1.55 * DOWN)
        bp_arrow = CurvedArrow(bp_net.get_right(), bp_net.get_left(), angle=PI / 2, color=BLUE)
        broadcast = Arrow(5.6 * RIGHT + 2.15 * DOWN, 1.2 * RIGHT + 2.15 * DOWN, color=RED)
        with self.voice_beat("backprop_contrast") as duration:
            self.play(FadeIn(header, divider, bp_title, al_title), run_time=duration * 0.15)
            self.play(Create(bp_net), Create(al_net), run_time=duration * 0.32)
            self.play(Create(bp_arrow), FadeIn(chain), run_time=duration * 0.20)
            self.play(Create(broadcast), FadeIn(memory), run_time=duration * 0.22)

        local_box = panel(5.2, 1.15, stroke=CYAN).move_to(3.25 * LEFT + 2.0 * DOWN)
        local_label = compact_text("LOCAL  •  connection remembers Δwᵢⱼ", size=22, color=CYAN).move_to(local_box)
        global_box = panel(5.2, 1.15, stroke=RED).move_to(3.25 * RIGHT + 2.0 * DOWN)
        global_label = compact_text("GLOBAL  •  network broadcasts ΔE", size=22, color=RED).move_to(global_box)
        product = MathTex(r"C_{ij}=\Delta w_{ij}\,\Delta E", font_size=54, color=YELLOW).move_to(ORIGIN + 0.2 * UP)
        with self.voice_beat("information_flow") as duration:
            self.play(FadeOut(bp_arrow, broadcast, chain, memory, bp_net, al_net, bp_title, al_title, divider), run_time=duration * 0.20)
            self.play(FadeIn(local_box, local_label, global_box, global_label), run_time=duration * 0.30)
            self.play(TransformFromCopy(VGroup(local_label, global_label), product), run_time=duration * 0.30)
            self.play(Indicate(product, color=YELLOW), run_time=duration * 0.10)
        self.clear_all(0.7)

    def correlation_mechanism(self) -> None:
        self.next_section("The correlation mechanism")
        header = self.heading("The correlation mechanism", "EQUATIONS 1–9")
        net = network_graph([2, 3, 1], width=6.3, height=3.2).shift(2.9 * LEFT + 0.25 * DOWN)
        eq1 = MathTex(
            r"w_{ij}(n)=w_{ij}(n-1)+\delta_{ij}(n)",
            font_size=43,
            color=TEXT,
        ).move_to(3.4 * RIGHT + 1.25 * UP)
        simultaneous = compact_text("all weights update simultaneously", size=23, color=CYAN).next_to(eq1, DOWN, buff=0.4)
        step = VGroup(
            pill("fixed magnitude  δ", ORANGE, font_size=21),
            pill("signed step", PURPLE, font_size=21),
        ).arrange(DOWN, buff=0.25).move_to(3.6 * RIGHT + 0.8 * DOWN)
        with self.voice_beat("weight_update") as duration:
            self.play(FadeIn(header), Create(net), run_time=duration * 0.34)
            self.play(Write(eq1), run_time=duration * 0.30)
            self.play(FadeIn(simultaneous), LaggedStart(*[FadeIn(item) for item in step], lag_ratio=0.2), run_time=duration * 0.23)
            edges = net[0]
            self.play(LaggedStart(*[Flash(edge.get_center(), color=CYAN, flash_radius=0.18) for edge in edges], lag_ratio=0.04), run_time=duration * 0.10)

        eq2 = MathTex(
            r"\delta_{ij}(n)=\begin{cases}-\delta&\text{with probability }p_{ij}(n)\\+\delta&\text{with probability }1-p_{ij}(n)\end{cases}",
            font_size=39,
            color=TEXT,
        ).move_to(3.4 * RIGHT + 0.7 * UP)
        coin = Circle(radius=0.58, color=YELLOW, fill_color=YELLOW, fill_opacity=0.12).move_to(3.4 * RIGHT + 1.55 * DOWN)
        signs = VGroup(
            MathTex(r"-\delta", color=RED, font_size=31).move_to(coin).shift(0.27 * LEFT),
            MathTex(r"+\delta", color=GREEN, font_size=31).move_to(coin).shift(0.27 * RIGHT),
        )
        with self.voice_beat("negative_probability") as duration:
            self.play(ReplacementTransform(eq1, eq2), FadeOut(simultaneous, step), run_time=duration * 0.36)
            self.play(Create(coin), FadeIn(signs), run_time=duration * 0.22)
            self.play(Rotate(coin, 2 * PI), Wiggle(signs), run_time=duration * 0.28)

        eq3 = MathTex(
            r"p_{ij}(n)=\frac{1}{1+e^{-C_{ij}(n)/T(n)}}",
            font_size=47,
            color=TEXT,
        ).move_to(3.4 * RIGHT + 0.9 * UP)
        labels = VGroup(
            pill("correlation  Cᵢⱼ", CYAN),
            pill("temperature  T", ORANGE),
        ).arrange(DOWN, buff=0.28).move_to(3.4 * RIGHT + 1.0 * DOWN)
        with self.voice_beat("boltzmann_rule") as duration:
            self.play(FadeOut(coin, signs), TransformMatchingTex(eq2, eq3), run_time=duration * 0.38)
            self.play(LaggedStart(*[FadeIn(item) for item in labels], lag_ratio=0.25), run_time=duration * 0.24)
            self.play(Circumscribe(eq3, color=YELLOW), run_time=duration * 0.22)

        eq4 = MathTex(r"C_{ij}(n)=\Delta w_{ij}(n)\,\Delta E(n)", font_size=52, color=YELLOW).move_to(3.35 * RIGHT + 0.85 * UP)
        local = pill("local", CYAN).move_to(2.2 * RIGHT + 0.35 * DOWN)
        global_signal = pill("global", RED).move_to(4.5 * RIGHT + 0.35 * DOWN)
        local_arrow = Arrow(local.get_top(), eq4.get_bottom() + 1.1 * LEFT, color=CYAN, buff=0.08)
        global_arrow = Arrow(global_signal.get_top(), eq4.get_bottom() + 1.15 * RIGHT, color=RED, buff=0.08)
        with self.voice_beat("correlation_definition") as duration:
            self.play(TransformMatchingTex(eq3, eq4), FadeOut(labels), run_time=duration * 0.34)
            self.play(FadeIn(local, global_signal), Create(local_arrow), Create(global_arrow), run_time=duration * 0.30)
            self.play(Indicate(net[0][0], color=CYAN), Indicate(eq4, color=YELLOW), run_time=duration * 0.22)

        self.clear_all(0.55)
        header = self.heading("Delayed evidence over two states", "EQUATIONS 5a–5b")
        timeline = NumberLine(x_range=[0, 2, 1], length=9, include_numbers=False, color=MUTED).shift(0.7 * DOWN)
        labels = VGroup(
            *[
                MathTex(label, font_size=35, color=TEXT).next_to(timeline.n2p(index), UP, buff=0.30)
                for index, label in enumerate([r"n-2", r"n-1", r"n"])
            ]
        )
        state_dots = VGroup(*[Dot(timeline.n2p(index), color=CYAN, radius=0.11) for index in range(3)])
        dw = MathTex(r"\Delta w_{ij}(n)=w_{ij}(n-1)-w_{ij}(n-2)", font_size=40, color=CYAN).shift(1.75 * UP)
        de = MathTex(r"\Delta E(n)=E(n-1)-E(n-2)", font_size=40, color=RED).next_to(dw, DOWN, buff=0.34)
        perturb = compact_text("perturb", size=24, color=ORANGE).next_to(timeline.n2p(0.5), DOWN, buff=0.35)
        observe = compact_text("observe", size=24, color=RED).next_to(timeline.n2p(1.5), DOWN, buff=0.35)
        bias = compact_text("bias next step", size=24, color=GREEN).next_to(timeline.n2p(2), DOWN, buff=0.95)
        with self.voice_beat("two_step_memory") as duration:
            self.play(FadeIn(header), Write(dw), Write(de), run_time=duration * 0.34)
            self.play(Create(timeline), FadeIn(labels, state_dots), run_time=duration * 0.24)
            self.play(FadeIn(perturb), FadeIn(observe), FadeIn(bias), run_time=duration * 0.28)

        eq7 = MathTex(r"w_{ij}(n)=w_{ij}(n-1)+\delta\,x_{ij}(n-1)", font_size=44, color=TEXT).shift(1.65 * UP)
        eq8 = MathTex(
            r"x_{ij}(n-1)=\begin{cases}x_{ij}(n-2)&\text{keep}\\-x_{ij}(n-2)&\text{flip}\end{cases}",
            font_size=40,
            color=TEXT,
        ).shift(0.15 * UP)
        binary = VGroup(
            pill("xᵢⱼ = +1", GREEN, font_size=25),
            pill("xᵢⱼ = −1", RED, font_size=25),
        ).arrange(RIGHT, buff=0.5).shift(1.65 * DOWN)
        with self.voice_beat("direction_form") as duration:
            self.play(FadeOut(timeline, labels, state_dots, perturb, observe, bias, dw, de), run_time=duration * 0.18)
            self.play(Write(eq7), run_time=duration * 0.26)
            self.play(Write(eq8), run_time=duration * 0.29)
            self.play(FadeIn(binary, shift=0.12 * UP), run_time=duration * 0.17)

        keep = panel(5.3, 2.05, stroke=GREEN).move_to(3.05 * LEFT + 0.15 * DOWN)
        keep_content = VGroup(
            MathTex(r"\Delta E<0", font_size=43, color=GREEN),
            compact_text("error improved", size=22, color=MUTED),
            MathTex(r"p_{\mathrm{keep}}>0.5", font_size=37, color=TEXT),
        ).arrange(DOWN, buff=0.17).move_to(keep)
        flip = panel(5.3, 2.05, stroke=RED).move_to(3.05 * RIGHT + 0.15 * DOWN)
        flip_content = VGroup(
            MathTex(r"\Delta E>0", font_size=43, color=RED),
            compact_text("error worsened", size=22, color=MUTED),
            MathTex(r"p_{\mathrm{keep}}<0.5", font_size=37, color=TEXT),
        ).arrange(DOWN, buff=0.17).move_to(flip)
        eq9 = MathTex(r"p_{\mathrm{keep}}=\frac{1}{1+e^{\delta\Delta E/T}}", font_size=45, color=YELLOW).shift(2.05 * UP)
        with self.voice_beat("keep_when_better") as duration:
            self.play(FadeOut(eq7, eq8, binary), Write(eq9), run_time=duration * 0.25)
            self.play(FadeIn(keep, keep_content, shift=0.15 * RIGHT), run_time=duration * 0.27)
            self.play(FadeIn(flip, flip_content, shift=0.15 * LEFT), run_time=duration * 0.27)
            self.play(Indicate(keep_content[-1], color=GREEN), Indicate(flip_content[-1], color=RED), run_time=duration * 0.12)

        self.clear_all(0.55)
        header = self.heading("One global signal, independent local draws", "STOCHASTIC PARALLELISM")
        net = network_graph([3, 4, 2], width=8.0, height=3.3).shift(0.2 * DOWN)
        global_e = pill("broadcast  ΔE", RED, font_size=24).to_edge(DOWN, buff=0.84).shift(1.25 * UP)
        rays = VGroup(
            *[
                Line(global_e.get_top(), edge.get_center(), color=RED, stroke_width=1, stroke_opacity=0.28)
                for edge in net[0]
            ]
        )
        choices = [GREEN, RED, GREEN, GREEN, RED, GREEN, RED, GREEN]
        with self.voice_beat("independent_flips") as duration:
            self.play(FadeIn(header), Create(net), FadeIn(global_e), Create(rays), run_time=duration * 0.35)
            selected = list(net[0])[: len(choices)]
            self.play(
                *[edge.animate.set_color(color).set_stroke(width=3.2, opacity=1) for edge, color in zip(selected, choices)],
                run_time=duration * 0.31,
            )
            decisions = VGroup(
                *[
                    compact_text("KEEP" if color == GREEN else "FLIP", size=15, color=color).next_to(edge.get_center(), UP, buff=0.05)
                    for edge, color in zip(selected, choices)
                ]
            )
            self.play(LaggedStart(*[FadeIn(item) for item in decisions], lag_ratio=0.10), run_time=duration * 0.22)
        self.clear_all(0.7)

    def temperature_and_annealing(self) -> None:
        self.next_section("Temperature and annealing")
        header = self.heading("Temperature controls stochasticity", "ANNEALING")
        axes = Axes(
            x_range=[-5, 5, 2],
            y_range=[0, 1.01, 0.25],
            x_length=8.8,
            y_length=4.2,
            axis_config={"color": MUTED, "font_size": 22},
            tips=False,
        ).shift(0.25 * DOWN)
        x_label = axes.get_x_axis_label(MathTex(r"\Delta E", color=TEXT, font_size=31))
        y_label = axes.get_y_axis_label(MathTex(r"p_{\mathrm{keep}}", color=TEXT, font_size=31))
        curves = VGroup(
            axes.plot(lambda x: 1 / (1 + np.exp(x / 5.0)), x_range=[-5, 5], color=BLUE),
            axes.plot(lambda x: 1 / (1 + np.exp(x / 1.4)), x_range=[-5, 5], color=ORANGE),
            axes.plot(lambda x: 1 / (1 + np.exp(x / 0.45)), x_range=[-5, 5], color=RED),
        )
        legend = VGroup(
            pill("high T", BLUE),
            pill("medium T", ORANGE),
            pill("low T", RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).scale(0.82).to_corner(UR, buff=0.65).shift(0.45 * DOWN)
        with self.voice_beat("temperature_sigmoid") as duration:
            self.play(FadeIn(header), Create(axes), FadeIn(x_label, y_label), run_time=duration * 0.32)
            self.play(LaggedStart(*[Create(curve) for curve in curves], lag_ratio=0.20), run_time=duration * 0.39)
            self.play(LaggedStart(*[FadeIn(item) for item in legend], lag_ratio=0.15), run_time=duration * 0.18)

        self.clear_all(0.5)
        header = self.heading("The temperature tradeoff", "EXPLORATION ↔ EXPLOITATION")
        cards = VGroup()
        card_specs = [
            ("TOO HIGH", "almost random\nmay not settle", BLUE),
            ("ADAPTIVE", "explore, then\nsharpen", GREEN),
            ("TOO LOW", "decisive early\nlocal-minimum risk", RED),
        ]
        for title, body, color in card_specs:
            box = panel(3.65, 3.3, stroke=color)
            title_mob = compact_text(title, size=28, color=color).move_to(box).shift(0.95 * UP)
            walker = VGroup(*[Dot(radius=0.07, color=color).shift(0.22 * index * RIGHT) for index in range(8)]).arrange(RIGHT, buff=0.12).move_to(box)
            body_mob = compact_text(body, size=23, color=MUTED, width=3.0).move_to(box).shift(0.95 * DOWN)
            cards.add(VGroup(box, title_mob, walker, body_mob))
        cards.arrange(RIGHT, buff=0.35).shift(0.25 * DOWN)
        with self.voice_beat("temperature_tradeoff") as duration:
            self.play(FadeIn(header), LaggedStart(*[FadeIn(card, shift=0.18 * UP) for card in cards], lag_ratio=0.16), run_time=duration * 0.48)
            self.play(Wiggle(cards[0][2]), Indicate(cards[1][2], color=GREEN), Wiggle(cards[2][2]), run_time=duration * 0.35)

        eq6 = MathTex(
            r"T(n)=\frac{\delta}{N}\sum_{n'=n-N}^{n-1}|\Delta E(n')|",
            font_size=52,
            color=YELLOW,
        ).shift(1.45 * UP)
        window = VGroup(
            *[
                Rectangle(width=0.55, height=0.35 + 0.12 * value, fill_color=ORANGE, fill_opacity=0.72, stroke_width=0)
                for value in [2, 6, 3, 8, 4, 2, 5, 3, 2, 1]
            ]
        ).arrange(RIGHT, buff=0.08).shift(0.45 * DOWN)
        brace = Brace(window, DOWN, color=MUTED)
        n_label = compact_text("recent window of N absolute error changes", size=22, color=MUTED).next_to(brace, DOWN, buff=0.15)
        cool = pill("small changes → cool", BLUE, font_size=20).move_to(3.6 * LEFT + 2.15 * DOWN)
        heat = pill("large changes → reheat", RED, font_size=20).move_to(3.6 * RIGHT + 2.15 * DOWN)
        with self.voice_beat("annealing_equation") as duration:
            self.play(FadeOut(cards), Write(eq6), run_time=duration * 0.30)
            self.play(LaggedStart(*[GrowFromEdge(bar, DOWN) for bar in window], lag_ratio=0.05), FadeIn(brace, n_label), run_time=duration * 0.34)
            self.play(FadeIn(cool), FadeIn(heat), run_time=duration * 0.22)

        self.clear_all(0.55)
        header = self.heading("A biased random walk across a multimodal surface", "ILLUSTRATIVE RECONSTRUCTION")
        tag = self.illustrative_tag()
        axes = Axes(
            x_range=[-4, 4, 1],
            y_range=[-3.2, 3.2, 1],
            x_length=9.0,
            y_length=5.1,
            axis_config={"color": MUTED, "font_size": 18, "include_ticks": False},
            tips=False,
        ).shift(0.3 * DOWN)
        grid = VGroup()
        x_values = np.linspace(-4, 4, 42)
        y_values = np.linspace(-3.2, 3.2, 32)
        sampled = np.array([illustrative_objective(np.array([x, y])) for y in y_values for x in x_values])
        low, high = float(sampled.min()), float(sampled.max())
        for y_value in y_values:
            for x_value in x_values:
                value = illustrative_objective(np.array([x_value, y_value]))
                alpha = np.clip((value - low) / (high - low), 0, 1)
                cell = Rectangle(
                    width=axes.x_length / (len(x_values) - 1) * 1.05,
                    height=axes.y_length / (len(y_values) - 1) * 1.05,
                    stroke_width=0,
                    fill_color=interpolate_color(BLUE_E, ManimColor(ORANGE), alpha),
                    fill_opacity=0.75,
                ).move_to(axes.c2p(x_value, y_value))
                grid.add(cell)
        trace = illustrative_trace()
        points = [axes.c2p(*coords) for coords in trace.weights]
        path = VMobject(color=TEXT, stroke_width=3.2).set_points_as_corners(points)
        moving_dot = Dot(points[0], color=YELLOW, radius=0.12)
        start_label = pill("start", YELLOW, font_size=15).next_to(points[0], UP, buff=0.12)
        end_label = pill("low basin", GREEN, font_size=15).next_to(points[-1], DOWN, buff=0.12)
        with self.voice_beat("illustrative_walk") as duration:
            self.play(FadeIn(header, tag), FadeIn(grid), Create(axes), run_time=duration * 0.32)
            self.add(moving_dot, start_label)
            self.play(MoveAlongPath(moving_dot, path), Create(path), run_time=duration * 0.50, rate_func=linear)
            self.play(FadeIn(end_label), Indicate(moving_dot, color=GREEN), run_time=duration * 0.10)

        note_box = panel(11.3, 2.3, stroke=ORANGE).to_edge(DOWN, buff=0.62).shift(1.25 * UP)
        note_title = compact_text("Figure 4 in the paper: an XOR path projected onto w₃ and w₆", size=26, color=ORANGE).move_to(note_box).shift(0.48 * UP)
        note_body = compact_text(
            "Other weights changed during training; the displayed surface holds them at final values.",
            size=22,
            color=MUTED,
            width=10.4,
        ).move_to(note_box).shift(0.42 * DOWN)
        paper_tag = self.paper_tag()
        with self.voice_beat("paper_path_note") as duration:
            self.play(FadeOut(tag, start_label, end_label), FadeIn(paper_tag), run_time=duration * 0.18)
            self.play(grid.animate.set_opacity(0.22), path.animate.set_color(ORANGE), run_time=duration * 0.24)
            self.play(FadeIn(note_box, note_title, note_body, shift=0.15 * UP), run_time=duration * 0.42)
            self.play(Circumscribe(note_body, color=ORANGE), run_time=duration * 0.10)
        self.clear_all(0.7)

    def why_unusual(self) -> None:
        self.next_section("Why the algorithm was unusual")
        header = self.heading("One learning module, different architectures", "ARCHITECTURE-AGNOSTIC")
        feed = network_graph([2, 3, 1], width=4.8, height=2.8, node_color=CYAN).move_to(3.3 * LEFT + 0.2 * UP)
        recurrent = network_graph([1, 3, 1], width=4.8, height=2.8, recurrent=True, node_color=PURPLE).move_to(3.3 * RIGHT + 0.2 * UP)
        feed_label = pill("feed-forward", CYAN).next_to(feed, DOWN, buff=0.35).shift(0.32 * UP)
        recurrent_label = pill("recurrent", PURPLE).next_to(recurrent, DOWN, buff=0.35).shift(0.32 * UP)
        module = pill("same ALOPEX update", YELLOW, font_size=24).to_edge(DOWN, buff=0.62).shift(1.25 * UP)
        module_arrows = VGroup(
            Arrow(module.get_top(), feed.get_bottom(), color=YELLOW, buff=0.12),
            Arrow(module.get_top(), recurrent.get_bottom(), color=YELLOW, buff=0.12),
        )
        with self.voice_beat("architecture_swap") as duration:
            self.play(FadeIn(header), Create(feed), FadeIn(feed_label), run_time=duration * 0.28)
            self.play(TransformFromCopy(feed, recurrent), FadeIn(recurrent_label), run_time=duration * 0.27)
            self.play(FadeIn(module), Create(module_arrows[0]), Create(module_arrows[1]), run_time=duration * 0.28)

        self.clear_all(0.5)
        header = self.heading("Not simulated annealing", "THREE DISTINCTIONS")
        distinctions = VGroup()
        items = [
            ("1", "CORRELATION", "uses  ΔE · Δw\nnot ΔE alone", CYAN),
            ("2", "ACCEPTANCE", "every weight change\nis accepted", ORANGE),
            ("3", "PARALLELISM", "all weights update\nsimultaneously", GREEN),
        ]
        for number, title, body, color in items:
            box = panel(3.65, 3.45, stroke=color)
            numeral = Text(number, font="DejaVu Sans", font_size=58, color=color, weight=BOLD).move_to(box).shift(0.92 * UP)
            title_mob = compact_text(title, size=24, color=TEXT).move_to(box).shift(0.12 * UP)
            body_mob = compact_text(body, size=22, color=MUTED, width=3.0).move_to(box).shift(0.85 * DOWN)
            distinctions.add(VGroup(box, numeral, title_mob, body_mob))
        distinctions.arrange(RIGHT, buff=0.35).shift(0.2 * DOWN)
        with self.voice_beat("annealing_comparison") as duration:
            self.play(FadeIn(header), LaggedStart(*[FadeIn(item, shift=0.2 * UP) for item in distinctions], lag_ratio=0.17), run_time=duration * 0.55)
            self.play(*[Indicate(item[1], color=item[0].get_stroke_color()) for item in distinctions], run_time=duration * 0.28)

        self.clear_all(0.5)
        header = self.heading("“Universality” in the paper's sense", "SCOPE OF THE CLAIM")
        center = pill("ALOPEX", YELLOW, font_size=29).move_to(0.2 * DOWN)
        claims = VGroup(
            pill("network structure", CYAN, font_size=22).move_to(4.0 * LEFT + 1.45 * UP),
            pill("transfer functions", PURPLE, font_size=22).move_to(4.0 * RIGHT + 1.45 * UP),
            pill("error measures", ORANGE, font_size=22).move_to(0.0 * RIGHT + 2.0 * DOWN),
        )
        connectors = VGroup(*[Line(center.get_center(), claim.get_center(), color=MUTED, stroke_opacity=0.65) for claim in claims])
        qualifier = compact_text(
            "Derivative independence ≠ every optimization problem is easy",
            size=26,
            color=RED,
        ).to_edge(DOWN, buff=0.52).shift(1.25 * UP)
        with self.voice_beat("universality_claim") as duration:
            self.play(FadeIn(header, center), Create(connectors), run_time=duration * 0.25)
            self.play(LaggedStart(*[FadeIn(claim) for claim in claims], lag_ratio=0.18), run_time=duration * 0.30)
            self.play(FadeIn(qualifier, shift=0.12 * UP), run_time=duration * 0.22)
            self.play(Circumscribe(qualifier, color=RED), run_time=duration * 0.12)
        self.clear_all(0.7)

    def paper_evidence(self) -> None:
        self.next_section("Evidence reported in the paper")
        header = self.heading("Evidence reported in 1994", "SOURCE BOUNDARY")
        tag = self.paper_tag()
        boundary = panel(10.8, 3.8, stroke=ORANGE).shift(0.2 * DOWN)
        icon = Text("1994", font="DejaVu Sans", font_size=68, color=ORANGE, weight=BOLD).move_to(boundary).shift(1.0 * UP)
        message = compact_text(
            "Historical stopping criteria and baselines\n—not a modern benchmark comparison—",
            size=27,
            color=TEXT,
            width=9.6,
        ).move_to(boundary).shift(0.55 * DOWN)
        with self.voice_beat("results_boundary") as duration:
            self.play(FadeIn(header, tag), DrawBorderThenFill(boundary), run_time=duration * 0.30)
            self.play(FadeIn(icon, scale=0.8), run_time=duration * 0.22)
            self.play(FadeIn(message, shift=0.12 * UP), run_time=duration * 0.28)
            self.play(Circumscribe(message, color=ORANGE), run_time=duration * 0.10)

        self.clear_all(0.45)
        header = self.heading("XOR convergence", "SCHEMATIC REDRAW OF FIGURE 1")
        tag = self.paper_tag()
        axes = Axes(
            x_range=[0, 160, 20],
            y_range=[0, 0.35, 0.05],
            x_length=9.3,
            y_length=4.8,
            axis_config={"color": MUTED, "font_size": 18},
            tips=False,
        ).shift(0.4 * DOWN)
        x_label = axes.get_x_axis_label(compact_text("iterations", size=19, color=TEXT))
        y_label = axes.get_y_axis_label(compact_text("mean square error", size=19, color=TEXT)).rotate(PI / 2)
        series = [
            ("Back-prop", BLUE, [0, 20, 40, 60, 80, 100, 120, 140], [0.25, 0.12, 0.105, 0.095, 0.08, 0.074, 0.05, 0.04]),
            ("Wt-pert", MUTED, [0, 20, 40, 60, 80, 100, 120, 140], [0.27, 0.14, 0.112, 0.105, 0.101, 0.098, 0.094, 0.075]),
            ("Alpx small δ", ORANGE, [0, 20, 40, 60, 80, 100, 120, 140, 160], [0.26, 0.22, 0.18, 0.14, 0.10, 0.076, 0.067, 0.055, 0.015]),
            ("Alpx large δ", GREEN, [0, 10, 20, 30, 40, 50, 60, 70, 78], [0.25, 0.31, 0.19, 0.24, 0.15, 0.17, 0.035, 0.045, 0.016]),
        ]
        graphs = VGroup()
        legend = VGroup()
        for name, color, xs, ys in series:
            graph = VMobject(color=color, stroke_width=3).set_points_as_corners([axes.c2p(x, y) for x, y in zip(xs, ys)])
            graphs.add(graph)
            legend.add(pill(name, color, font_size=15))
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.10).to_corner(UR, buff=0.55).shift(0.45 * DOWN).scale(0.85)
        with self.voice_beat("xor_curve") as duration:
            self.play(FadeIn(header, tag), Create(axes), FadeIn(x_label, y_label), run_time=duration * 0.28)
            self.play(LaggedStart(*[Create(graph) for graph in graphs], lag_ratio=0.12), run_time=duration * 0.45)
            self.play(LaggedStart(*[FadeIn(item) for item in legend], lag_ratio=0.10), run_time=duration * 0.16)

        self.clear_all(0.45)
        header = self.heading("Average iterations over 100 trials", "TABLE 1")
        tag = self.paper_tag()
        table = Table(
            [
                ["XOR  (2–2–1)", "1,175", "478"],
                ["Parity  (4–4–1)", "595", "353"],
                ["Encoder  (4–2–4)", "2,676", "3,092"],
            ],
            col_labels=[
                compact_text("Problem", size=23, color=TEXT),
                compact_text("Backprop", size=23, color=BLUE),
                compact_text("ALOPEX", size=23, color=CYAN),
            ],
            include_outer_lines=True,
            line_config={"color": PANEL_2, "stroke_width": 1.5},
            element_to_mobject_config={"font_size": 27, "color": TEXT},
        ).scale(0.82).shift(0.25 * DOWN)
        note = compact_text("Lower is better • paper-specific stopping criteria", size=20, color=MUTED).to_edge(DOWN, buff=0.65).shift(1.25 * UP)
        with self.voice_beat("table_one") as duration:
            self.play(FadeIn(header, tag), Create(table.get_horizontal_lines()), Create(table.get_vertical_lines()), run_time=duration * 0.22)
            self.play(LaggedStart(*[FadeIn(entry) for entry in table.get_entries()], lag_ratio=0.04), run_time=duration * 0.48)
            self.play(FadeIn(note), Indicate(table.get_entries((2, 3)), color=GREEN), run_time=duration * 0.16)

        self.clear_all(0.45)
        header = self.heading("Changing the objective changes the landscape", "FIGURES 3b–3e")
        tag = self.paper_tag()
        left_box = panel(5.45, 4.55, stroke=RED).move_to(3.0 * LEFT + 0.2 * DOWN)
        right_box = panel(5.45, 4.55, stroke=GREEN).move_to(3.0 * RIGHT + 0.2 * DOWN)
        left_title = compact_text("SQUARED ERROR", size=24, color=RED).next_to(left_box.get_top(), DOWN, buff=0.32)
        right_title = compact_text("LOG ERROR", size=24, color=GREEN).next_to(right_box.get_top(), DOWN, buff=0.32)
        left_axes = Axes(x_range=[-3, 3, 1], y_range=[0, 2.8, 1], x_length=4.3, y_length=2.7, tips=False, axis_config={"color": MUTED, "include_ticks": False}).move_to(left_box).shift(0.35 * DOWN)
        right_axes = Axes(x_range=[-3, 3, 1], y_range=[0, 2.8, 1], x_length=4.3, y_length=2.7, tips=False, axis_config={"color": MUTED, "include_ticks": False}).move_to(right_box).shift(0.35 * DOWN)
        rugged = left_axes.plot(lambda x: 0.18 * (x - 0.8) ** 2 + 0.42 * np.sin(2.5 * x) ** 2 + 0.15, x_range=[-3, 3], color=RED)
        smooth = right_axes.plot(lambda x: 0.22 * (x - 0.5) ** 2 + 0.10, x_range=[-3, 3], color=GREEN)
        with self.voice_beat("error_landscapes") as duration:
            self.play(FadeIn(header, tag, left_box, right_box, left_title, right_title), run_time=duration * 0.25)
            self.play(Create(left_axes), Create(right_axes), Create(rugged), Create(smooth), run_time=duration * 0.45)
            self.play(Indicate(rugged, color=RED), Indicate(smooth, color=GREEN), run_time=duration * 0.18)

        stuck = VGroup(
            self.metric_card("ALOPEX · LOG", "4%", "stuck", GREEN),
            self.metric_card("ALOPEX · SQUARE", "19%", "stuck", RED),
            self.metric_card("BACKPROP · SQUARE", "15%", "stuck", ORANGE),
        ).arrange(RIGHT, buff=0.35).shift(0.25 * DOWN)
        criterion = compact_text("not converged after 20,000 iterations", size=21, color=MUTED).to_edge(DOWN, buff=0.62).shift(1.25 * UP)
        with self.voice_beat("stuck_rates") as duration:
            self.play(FadeOut(left_box, right_box, left_title, right_title, left_axes, right_axes, rugged, smooth), run_time=duration * 0.16)
            self.play(LaggedStart(*[FadeIn(card, shift=0.16 * UP) for card in stuck], lag_ratio=0.18), run_time=duration * 0.46)
            self.play(FadeIn(criterion), Indicate(stuck[0][2], color=GREEN), run_time=duration * 0.20)

        self.clear_all(0.45)
        header = self.heading("Encoder scaling", "TABLE 7")
        tag = self.paper_tag()
        sizes = ["4 bit", "8 bit", "16 bit", "32 bit"]
        square_values = [1734, 6771, None, None]
        log_values = [1775, 13077, 20280, 75586]
        baseline_y = -2.0
        rows = VGroup()
        for idx, (label, square, log) in enumerate(zip(sizes, square_values, log_values)):
            x_pos = -4.7 + idx * 3.15
            size_label = compact_text(label, size=21, color=TEXT).move_to([x_pos, baseline_y - 0.38, 0])
            max_height = 3.7
            log_height = max(0.18, max_height * np.log10(log + 1) / np.log10(75587))
            log_bar = Rectangle(width=0.65, height=log_height, fill_color=GREEN, fill_opacity=0.82, stroke_width=0).move_to([x_pos + 0.42, baseline_y + log_height / 2, 0])
            if square is None:
                square_bar = Cross(Square(0.58), stroke_color=RED, stroke_width=5).move_to([x_pos - 0.42, baseline_y + 0.34, 0])
                square_label = compact_text("no convergence", size=13, color=RED).next_to(square_bar, UP, buff=0.12)
            else:
                square_height = max(0.18, max_height * np.log10(square + 1) / np.log10(75587))
                square_bar = Rectangle(width=0.65, height=square_height, fill_color=RED, fill_opacity=0.82, stroke_width=0).move_to([x_pos - 0.42, baseline_y + square_height / 2, 0])
                square_label = compact_text(f"{square:,}", size=14, color=RED).next_to(square_bar, UP, buff=0.10)
            log_label = compact_text(f"{log:,}", size=14, color=GREEN).next_to(log_bar, UP, buff=0.10)
            rows.add(VGroup(size_label, square_bar, log_bar, square_label, log_label))
        legend = VGroup(pill("square error", RED), pill("log error", GREEN)).arrange(RIGHT, buff=0.25).to_corner(UL, buff=0.55).shift(0.55 * DOWN)
        with self.voice_beat("encoder_scaling") as duration:
            self.play(FadeIn(header, tag, legend), run_time=duration * 0.18)
            self.play(LaggedStart(*[FadeIn(row, shift=0.12 * UP) for row in rows], lag_ratio=0.14), run_time=duration * 0.54)
            self.play(Indicate(rows[-1][2], color=GREEN), run_time=duration * 0.16)

        self.clear_all(0.45)
        header = self.heading("MONK's classification problems", "TABLE 4")
        tag = self.paper_tag()
        monks = VGroup(
            self.metric_card("PROBLEM 1", "100%", "ALOPEX test accuracy", CYAN),
            self.metric_card("PROBLEM 2", "100%", "ALOPEX test accuracy", CYAN),
            self.metric_card("PROBLEM 3", "100%", "ALOPEX test accuracy", GREEN),
        ).arrange(RIGHT, buff=0.35).shift(0.2 * UP)
        comparison = compact_text(
            "Listed baselines on Problem 3: BP 93.1%  •  BP + decay 97.2%  •  cascade correlation 97.2%",
            size=20,
            color=MUTED,
            width=11.8,
        ).to_edge(DOWN, buff=0.72).shift(1.25 * UP)
        with self.voice_beat("monks_results") as duration:
            self.play(FadeIn(header, tag), LaggedStart(*[FadeIn(card, shift=0.18 * UP) for card in monks], lag_ratio=0.18), run_time=duration * 0.55)
            self.play(FadeIn(comparison), run_time=duration * 0.25)
            self.play(Indicate(monks[-1][2], color=GREEN), run_time=duration * 0.10)

        header2 = self.heading("4×4 mirror symmetry generalization", "TABLE 5")
        symmetry = VGroup(
            self.metric_card("P(on)=0.5", "74.0%", "log-error ALOPEX", GREEN),
            self.metric_card("P(on)=0.4", "79.3%", "log-error ALOPEX", GREEN),
            self.metric_card("P(on)=0.6", "79.8%", "log-error ALOPEX", GREEN),
        ).arrange(RIGHT, buff=0.35).shift(0.2 * UP)
        square_note = compact_text("Square-error ALOPEX: 73.3%  •  73.7%  •  76.1%", size=22, color=RED).to_edge(DOWN, buff=0.70).shift(1.25 * UP)
        with self.voice_beat("symmetry_results") as duration:
            self.play(ReplacementTransform(header, header2), FadeOut(monks, comparison), run_time=duration * 0.18)
            self.play(LaggedStart(*[FadeIn(card, shift=0.15 * UP) for card in symmetry], lag_ratio=0.16), run_time=duration * 0.48)
            self.play(FadeIn(square_note), run_time=duration * 0.22)

        self.clear_all(0.45)
        header = self.heading("Recurrent temporal XOR", "FIGURES 6–7")
        tag = self.paper_tag()
        recurrent = network_graph([1, 6, 1], width=7.0, height=3.5, recurrent=True, node_color=PURPLE).shift(1.75 * LEFT + 0.2 * DOWN).scale(0.82)
        task = MathTex(r"y_t=x_{t-\tau}\oplus x_{t-(\tau+1)}", font_size=43, color=YELLOW).move_to(3.85 * RIGHT + 1.55 * UP)
        runs = VGroup(
            pill("τ=0  •  1–2–1  •  6,000", CYAN, font_size=18),
            pill("τ=1  •  1–4–1  •  4,668", CYAN, font_size=18),
            pill("τ=2  •  1–6–1  •  27,000", PURPLE, font_size=18),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to(3.9 * RIGHT + 0.15 * DOWN)
        with self.voice_beat("temporal_xor") as duration:
            self.play(FadeIn(header, tag), Create(recurrent), run_time=duration * 0.34)
            self.play(Write(task), run_time=duration * 0.22)
            self.play(LaggedStart(*[FadeIn(item) for item in runs], lag_ratio=0.15), run_time=duration * 0.30)

        self.clear_all(0.45)
        header = self.heading("Delay-two network: target and output", "SCHEMATIC REDRAW OF FIGURE 6b")
        tag = self.paper_tag()
        axes = Axes(
            x_range=[0, 25, 5],
            y_range=[-0.1, 1.1, 0.5],
            x_length=10.5,
            y_length=4.5,
            axis_config={"color": MUTED, "font_size": 18},
            tips=False,
        ).shift(0.35 * DOWN)
        target_values = np.array([0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1], dtype=float)
        actual_values = np.clip(target_values + np.array([0.02, -0.03, 0.01, -0.02, 0.03] * 5), 0, 1)
        target_path = VMobject(color=ORANGE, stroke_width=3.5).set_points_as_corners([axes.c2p(i, value) for i, value in enumerate(target_values)])
        actual_path = VMobject(color=CYAN, stroke_width=2.5).set_points_as_corners([axes.c2p(i, value) for i, value in enumerate(actual_values)])
        legend = VGroup(pill("target", ORANGE), pill("network output", CYAN)).arrange(RIGHT, buff=0.25).to_corner(UR, buff=0.55).shift(0.45 * DOWN).scale(0.85)
        with self.voice_beat("temporal_output") as duration:
            self.play(FadeIn(header, tag), Create(axes), run_time=duration * 0.25)
            self.play(Create(target_path), run_time=duration * 0.28)
            self.play(Create(actual_path), run_time=duration * 0.28)
            self.play(FadeIn(legend), Indicate(actual_path, color=CYAN), run_time=duration * 0.12)
        self.clear_all(0.7)

    def metric_card(self, title: str, value: str, description: str, color: str) -> VGroup:
        box = panel(3.65, 3.0, stroke=color)
        title_mob = compact_text(title, size=20, color=MUTED, width=3.1).move_to(box).shift(0.92 * UP)
        value_mob = Text(value, font="DejaVu Sans", font_size=53, color=color, weight=BOLD).move_to(box).shift(0.05 * UP)
        description_mob = compact_text(description, size=19, color=TEXT, width=3.0).move_to(box).shift(0.85 * DOWN)
        return VGroup(box, title_mob, value_mob, description_mob)

    def conclusion(self) -> None:
        self.next_section("Caveat and conclusion")
        header = self.heading("The paper's own scaling caveat", "DISCUSSION")
        scalar = Circle(radius=1.0, color=RED, fill_color=RED, fill_opacity=0.12).shift(3.9 * LEFT)
        scalar_text = MathTex(r"\Delta E", font_size=55, color=RED).move_to(scalar)
        many_weights = VGroup(*[Square(0.32, color=CYAN, fill_color=CYAN, fill_opacity=0.12) for _ in range(60)]).arrange_in_grid(rows=6, cols=10, buff=0.12).shift(2.2 * RIGHT)
        broadcast = Arrow(scalar.get_right(), many_weights.get_left(), color=RED, buff=0.25, stroke_width=4)
        warning = compact_text(
            "One scalar updates every weight\n→ may need subdivision for many outputs or hidden layers",
            size=27,
            color=YELLOW,
            width=10.8,
        ).to_edge(DOWN, buff=0.68).shift(1.25 * UP)
        with self.voice_beat("paper_caveat") as duration:
            self.play(FadeIn(header), Create(scalar), FadeIn(scalar_text), run_time=duration * 0.22)
            self.play(Create(broadcast), LaggedStart(*[FadeIn(weight) for weight in many_weights], lag_ratio=0.015), run_time=duration * 0.42)
            self.play(FadeIn(warning, shift=0.12 * UP), run_time=duration * 0.23)

        self.clear_all(0.5)
        header = self.heading("The enduring idea", "HISTORICAL CONTRIBUTION")
        steps = VGroup(
            pill("PERTURB LOCALLY", CYAN, font_size=21),
            pill("MEASURE GLOBAL ΔE", RED, font_size=21),
            pill("CORRELATE", YELLOW, font_size=21),
            pill("KEEP OR FLIP", GREEN, font_size=21),
            pill("ADAPT T", ORANGE, font_size=21),
        ).arrange(RIGHT, buff=0.25).scale(0.82).shift(0.2 * UP)
        arrows = VGroup(
            *[
                Arrow(steps[index].get_right(), steps[index + 1].get_left(), buff=0.07, color=MUTED, tip_length=0.12)
                for index in range(len(steps) - 1)
            ]
        )
        summary = compact_text(
            "global objective  +  local memory  +  stochastic exploration  +  parallel updates",
            size=27,
            color=TEXT,
        ).shift(1.35 * DOWN)
        with self.voice_beat("historical_contribution") as duration:
            self.play(FadeIn(header), LaggedStart(*[FadeIn(step) for step in steps], lag_ratio=0.12), run_time=duration * 0.38)
            self.play(LaggedStart(*[Create(arrow) for arrow in arrows], lag_ratio=0.12), run_time=duration * 0.24)
            self.play(FadeIn(summary, shift=0.15 * UP), run_time=duration * 0.24)

        self.clear_all(0.6)
        title = compact_text("ALOPEX", size=72, color=CYAN).shift(2.3 * UP)
        citation = compact_text(
            "K. P. Unnikrishnan & K. P. Venugopal (1994)\nNeural Computation 6(3), 469–490",
            size=28,
            color=TEXT,
            width=10.5,
        ).shift(0.75 * UP)
        credits = VGroup(
            compact_text("Native vector animation: Manim Community", size=21, color=MUTED),
            compact_text("Narration: synthetic en-US-AriaNeural voice", size=21, color=MUTED),
            compact_text("Illustrative trajectory: independently generated and labelled", size=21, color=MUTED),
            compact_text("Scientific source: the supplied 1994 paper", size=21, color=MUTED),
        ).arrange(DOWN, buff=0.18).shift(1.35 * DOWN)
        with self.voice_beat("closing_credits") as duration:
            self.play(Write(title), run_time=duration * 0.23)
            self.play(FadeIn(citation, shift=0.12 * UP), run_time=duration * 0.27)
            self.play(LaggedStart(*[FadeIn(line) for line in credits], lag_ratio=0.12), run_time=duration * 0.34)
            self.play(Circumscribe(citation, color=CYAN), run_time=duration * 0.10)
