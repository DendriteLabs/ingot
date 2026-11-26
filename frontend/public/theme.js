// The theme before paint: a saved choice, else the system's.
try {
  var t = localStorage.getItem("ingot-theme");
  if (!t) t = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  document.documentElement.dataset.theme = t;
} catch {
  document.documentElement.dataset.theme = "light";
}
