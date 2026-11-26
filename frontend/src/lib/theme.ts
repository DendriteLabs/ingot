// Canvases (uPlot, the ingot, the compression figure) need the theme's colours as values: read from the CSS tokens.

export function colors() {
  const css = getComputedStyle(document.documentElement);
  const v = (name: string) => css.getPropertyValue(name).trim();
  return {
    fg: v("--fg"),
    fg2: v("--fg-2"),
    muted: v("--muted"),
    grid: v("--grid"),
    line: v("--line"),
    lineStrong: v("--line-strong"),
    dot: v("--dot"),
    accent: v("--accent"),
    accentSoft: v("--accent-soft"),
    accentFade: v("--accent-fade"),
    beam: v("--beam"),
    bg: v("--bg"),
    ink: v("--ink"),
  };
}

export const isDark = () => document.documentElement.dataset.theme === "dark";
