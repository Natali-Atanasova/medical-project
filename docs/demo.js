/* Статичен GitHub Pages demo: навигация, примерен документ, търсене. */
(function () {
  const titles = {
    dashboard: "Документи",
    capture: "Снимай",
    document: "Документ #2",
    search: "Търсене по ЕГН",
    audit: "Одит"
  };
  const views = ["dashboard", "capture", "document", "search", "audit"];

  function show(name, pushHash) {
    if (!views.includes(name)) name = "dashboard";
    views.forEach((v) => {
      const el = document.getElementById("view-" + v);
      if (el) el.hidden = v !== name;
    });
    document.querySelectorAll("[data-view]").forEach((a) => {
      a.classList.toggle("active", a.getAttribute("data-view") === name);
    });
    const title = document.getElementById("pageTitle");
    if (title) title.textContent = titles[name];
    const sidebar = document.getElementById("sidebar");
    if (sidebar) sidebar.classList.remove("open");
    if (pushHash !== false && location.hash !== "#" + name) {
      history.replaceState(null, "", "#" + name);
    }
    window.dispatchEvent(new CustomEvent("demo-view", { detail: name }));
    window.scrollTo(0, 0);
  }

  document.querySelectorAll("[data-view]").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      show(a.getAttribute("data-view"));
    });
  });
  document.querySelectorAll("[data-doc]").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      show("document");
    });
  });
  window.addEventListener("hashchange", () => show((location.hash || "#dashboard").slice(1), false));

  const menuBtn = document.getElementById("menuBtn");
  const sidebar = document.getElementById("sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
    document.addEventListener("click", (e) => {
      if (window.innerWidth <= 860 && sidebar.classList.contains("open") &&
          !sidebar.contains(e.target) && !menuBtn.contains(e.target)) {
        sidebar.classList.remove("open");
      }
    });
  }

  const form = document.getElementById("demoSearchForm");
  if (form) {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const raw = document.getElementById("demoEgn").value || "";
      const digits = raw.replace(/\D/g, "");
      const out = document.getElementById("searchResult");
      if (digits === "9203164090" || digits === "9110063623") {
        const name = digits === "9203164090" ? "Катя Радославова Бонева" : "Демо пациент";
        const docs = digits === "9203164090"
          ? "<tr><td><a href='#document' data-doc='2'>#2</a></td><td>Катя Радославова Бонева</td><td>Ендокринология</td><td><span class='badge warn'>за проверка</span></td></tr>"
          : "<tr><td colspan='4' class='muted'>Няма документи.</td></tr>";
        out.innerHTML = "<div class='card'><div class='patient-head'><div class='avatar'>" +
          name.split(" ").map((x) => x[0]).slice(0, 2).join("") +
          "</div><div><h2 style='margin:0'>" + name + "</h2><div class='muted small'>ЕГН: ******" +
          digits.slice(-4) + "</div></div></div><h2 style='margin-top:18px'>Документи</h2>" +
          "<div class='table-wrap'><table><thead><tr><th>№</th><th>Пациент</th><th>Специалност</th><th>Статус</th></tr></thead><tbody>" +
          docs + "</tbody></table></div></div>";
        out.querySelectorAll("[data-doc]").forEach((a) => {
          a.addEventListener("click", (ev) => { ev.preventDefault(); show("document"); });
        });
      } else {
        out.innerHTML = "<div class='card'><p>Няма пациент с това ЕГН. Демо ЕГН: <code>9203164090</code>.</p></div>";
      }
    });
  }

  const initial = (location.hash || "#dashboard").slice(1);
  show(initial, false);
})();
