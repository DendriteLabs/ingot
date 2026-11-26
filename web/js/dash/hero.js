// The dashboard's head: the round tabs and the round's best model.

import { el, mount, link } from "../dom.js";
import { $ } from "../page.js";
import { ROUNDS, hubUrl, isOpen, kingGains, store, teacherRepo } from "./store.js";

// the dashboard's head: the round tabs, and the round's best model: its reigning king, the closest to the
// teacher, with how much closer than genesis it is. Not the benchmark feed's, so a reload or a tab click
// shows the same thing. `onRound` redraws the page after a tab click.
export function renderHero(onRound) {
  document.querySelectorAll(".stamp-tab").forEach((tab) => {
    tab.setAttribute("aria-selected", String(tab.dataset.tab === store.round));
    const status = tab.querySelector("small");
    status.textContent = isOpen(tab.dataset.tab) ? "open" : "closed";
    status.classList.toggle("open", isOpen(tab.dataset.tab));
    tab.onclick = () => {
      store.round = tab.dataset.tab;
      history.replaceState(null, "", `#${store.round}`);
      onRound();
    };
  });
  const { genesis } = ROUNDS[store.round];
  const open = isOpen();
  const king = kingGains()
    .filter((k) => k.submission_id)
    .at(-1);
  const teacher = teacherRepo().split("/").pop();
  const [name, repo] = king ? [king.name, king.hf_repo] : [genesis.name, genesis.repo];
  const url = repo ? hubUrl(repo) : null;
  $("hero-label").textContent = `${open ? "Open round" : "Closed round"} · best model`;
  mount($("hero-king"), url ? link(url, name) : name);
  mount(
    $("hero-line"),
    ...(king
      ? [
          el("b", {}, `${king.gain.toFixed(1)}%`),
          "closer to ",
          link(hubUrl(teacherRepo()), teacher),
          " than ",
          link(hubUrl(genesis.repo), genesis.versus),
          " on eval's samples",
        ]
      : []),
  );
}
