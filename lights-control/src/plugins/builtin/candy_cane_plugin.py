# lights-control/src/plugins/builtin/candy_cane_plugin.py
from __future__ import annotations

import numpy as np

from src.plugins.base import (
    AnimationPlugin,
    BoolParam,
    ColorParam,
    FloatParam,
    HeightRangeParams,
    IntParam,
    OpacityParam,
    PluginContext,
)
from src.plugins.registry import register_plugin
from src.plugins import toolkit as tk


MAX_FLAKES = 48


@register_plugin
class CandyCanePlugin(AnimationPlugin):
    plugin_id = "candy_cane"
    display_name = "Candy Cane"
    description = "Helical candy cane stripes with optional pinstripe accent and falling snow."

    params = [
        ColorParam("color_a", "Primary Color", default=[200, 10, 10]),
        ColorParam("color_b", "Secondary Color", default=[220, 220, 220]),
        ColorParam("accent_color", "Accent Pinstripe", default=[0, 180, 30]),
        FloatParam("accent_width", "Accent Width", default=0.0, min=0.0, max=0.25, step=0.01),
        IntParam("stripes", "Stripe Pairs", default=2, min=1, max=6, step=1),
        FloatParam("twist", "Spiral Twist", default=1.5, min=-3.0, max=3.0, step=0.1),
        FloatParam("balance", "Color Balance", default=0.5, min=0.1, max=0.9, step=0.02),
        FloatParam("softness", "Edge Softness", default=0.04, min=0.0, max=0.25, step=0.01),
        FloatParam("speed", "Scroll Speed", default=0.4, min=-3.0, max=3.0, step=0.05),
        FloatParam("snow_amount", "Snow Amount", default=0.35, min=0.0, max=1.0, step=0.05),
        FloatParam("snow_speed", "Snow Speed", default=0.5, min=0.1, max=2.0, step=0.05),
        BoolParam("snow_sparkle", "Snow Sparkle", default=True),
        OpacityParam(default=1.0),
        *HeightRangeParams(0.0, 1.0),
    ]

    def on_init(self) -> None:
        self._phase = 0.0
        rng = np.random.default_rng(1225)
        self._flake_theta = rng.uniform(0.0, 1.0, size=MAX_FLAKES)
        self._flake_y = rng.uniform(0.0, 1.0, size=MAX_FLAKES)
        self._flake_speed = rng.uniform(0.65, 1.35, size=MAX_FLAKES)
        self._flake_drift = rng.uniform(-0.06, 0.06, size=MAX_FLAKES)
        self._flake_phase = rng.uniform(0.0, 2.0 * np.pi, size=MAX_FLAKES)

    def render(self, ctx: PluginContext):
        dt = ctx.clock.dt
        t = ctx.clock.t

        stripes = max(1, int(self.values["stripes"]))
        twist = float(self.values["twist"])
        balance = float(self.values["balance"])
        softness = float(self.values["softness"])
        speed = float(self.values["speed"])
        accent_w = float(self.values["accent_width"])

        self._phase = (self._phase + dt * speed) % 1.0

        # Helical phase in [0, 1) across each stripe pair.
        u = (ctx.leds.theta * stripes + ctx.leds.y * twist - self._phase) % 1.0

        # Smooth transition between color_a (0..balance) and color_b (balance..1),
        # symmetric across both the `balance` boundary and the 0/1 wrap boundary.
        if softness <= 1e-4:
            in_b = (u >= balance).astype(float)
        else:
            rise = tk.smoothstep(balance - softness, balance + softness, u)
            fall_hi = tk.smoothstep(1.0 - softness, 1.0 + softness, u)
            fall_lo = 1.0 - tk.smoothstep(-softness, softness, u)
            in_b = np.clip(rise - fall_hi + fall_lo, 0.0, 1.0)

        col_a = np.asarray(self.values["color_a"], dtype=float)
        col_b = np.asarray(self.values["color_b"], dtype=float)
        colors = col_a[np.newaxis, :] * (1.0 - in_b[:, np.newaxis]) + col_b[np.newaxis, :] * in_b[:, np.newaxis]

        # Optional pinstripe accent centered on the boundaries between color_a and color_b.
        if accent_w > 1e-4:
            dist_b1 = tk.wrap_dist(u, balance)
            dist_b0 = tk.wrap_dist(u, 0.0)
            dist_edge = np.minimum(dist_b1, dist_b0)
            half_w = accent_w * 0.5
            aa = max(softness * 0.5, 0.01)
            accent_mask = 1.0 - tk.smoothstep(half_w - aa, half_w + aa, dist_edge)
            col_acc = np.asarray(self.values["accent_color"], dtype=float)
            colors = colors * (1.0 - accent_mask[:, np.newaxis]) + col_acc[np.newaxis, :] * accent_mask[:, np.newaxis]

        # Optional falling snow overlay (vectorized over active flakes).
        snow_amount = float(self.values["snow_amount"])
        if snow_amount > 1e-3:
            snow_speed = float(self.values["snow_speed"])
            self._flake_y = (self._flake_y - dt * snow_speed * 0.35 * self._flake_speed) % 1.0
            self._flake_theta = (self._flake_theta + dt * self._flake_drift) % 1.0

            active = max(1, int(round(snow_amount * MAX_FLAKES)))
            fy = self._flake_y[:active]
            ft = self._flake_theta[:active]

            dtheta = tk.wrap_dist(ctx.leds.theta[:, np.newaxis], ft[np.newaxis, :])
            dy = (ctx.leds.y[:, np.newaxis] - fy[np.newaxis, :]) * ctx.leds.aspect_ratio
            dist_sq = dtheta * dtheta + dy * dy

            sigma = 0.032
            flakes = np.exp(-dist_sq / (2.0 * sigma * sigma))

            if self.values["snow_sparkle"]:
                twinkle = 0.65 + 0.35 * np.sin(t * 5.0 + self._flake_phase[:active])
                flakes *= twinkle[np.newaxis, :]

            snow_intensity = np.clip(np.max(flakes, axis=1), 0.0, 1.0)
            snow_color = np.array([255.0, 255.0, 255.0])
            colors = colors * (1.0 - snow_intensity[:, np.newaxis]) + snow_color[np.newaxis, :] * snow_intensity[:, np.newaxis]

        return colors
