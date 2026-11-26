// An open page takes a newer push of the site (scripts/push_site.py writes the version into this page's
// site-version meta and into /version.json): at once when the page is in the background, else the next time it is
// hidden, with a reload button meanwhile. A file of its own, apart from the app, so a page whose app failed still
// reloads into the push that fixes it; once per version, so a page served the old files again cannot loop.
(function () {
  var mine = document.querySelector('meta[name="site-version"]');
  mine = mine && mine.content;
  if (!mine) return;
  var KEY = "ingot-reloaded";
  var found = null;
  var reloadedFor = function () {
    try {
      return sessionStorage.getItem(KEY);
    } catch {
      return null;
    }
  };
  var reload = function () {
    try {
      sessionStorage.setItem(KEY, found);
    } catch {
      // private mode: no loop guard needed
    }
    location.reload();
  };
  setInterval(function () {
    if (found) return;
    fetch("/version.json", { cache: "no-store" })
      .then(function (r) {
        return r.json();
      })
      .then(function (doc) {
        if (!doc.version || doc.version === mine) return;
        found = doc.version;
        if (document.hidden && reloadedFor() !== found) return reload();
        var note = document.createElement("button");
        note.type = "button";
        note.className = "update-note";
        note.textContent = "This page was updated · reload";
        note.onclick = reload;
        document.body.append(note);
      })
      .catch(function () {
        // offline, or no version yet: next minute
      });
  }, 60000);
  document.addEventListener("visibilitychange", function () {
    if (found && document.hidden && reloadedFor() !== found) reload();
  });
})();
