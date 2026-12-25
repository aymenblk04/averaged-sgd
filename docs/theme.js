/* The colours of the page, read from style.css, for everything drawn by JavaScript. */
const css = getComputedStyle(document.documentElement), get = k => css.getPropertyValue(k).trim();
export const C = { bg: get("--bg"), ink: get("--ink"), mute: get("--mute"), grid: get("--line"), dust: get("--truth"), avg: get("--ice"), last: get("--ember") };
